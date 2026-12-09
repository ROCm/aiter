// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "mla_decode_shape.h"
#include "mla_metadata.h"
#include "v1_comm.cuh"

template <int32_t kPackedQoLenPerWg_,
          bool kQoSplits_,
          int32_t kUniSeqlenQo_,
          bool kLdsBatchInfo_,
          bool kIsSparse_ = false>
struct MlaMetadataV12Traits
{
    static constexpr int32_t kPackedQoLenPerWg      = kPackedQoLenPerWg_;
    static constexpr int32_t kPackedQoLenPerWg_log2 = __builtin_ctz(kPackedQoLenPerWg);
    static constexpr bool kQoSplits                 = kQoSplits_;
    // <= -1: read from seqlens_qo_indptr
    // ==  0: read from MlaMetadataV1KernelParameter::uni_seqlen_qo
    // >=  1: read from MlaMetadataV12Traits::kUniSeqlenQo
    static constexpr int32_t kUniSeqlenQo  = kUniSeqlenQo_;
    static constexpr int32_t kIsSparse     = kIsSparse_;
    static constexpr int32_t kLdsBatchInfo = kLdsBatchInfo_;
};

static constexpr int32_t MLA_V12_FILL_WARPS = 8;
// Batches per phase-1/phase-2 pass in the parallel planner. The five prefix
// arrays hold 20 bytes per batch, so 4096 costs 80 KiB of gfx950's 160 KiB and
// leaves room for the qo/kv arrays. Sizing those arrays by num_batches instead
// capped the planner at 8191 batches, and a prefill chunk carries one batch per
// query token -- so every full 16384-token chunk took the single-wavefront
// serial fallback at ~5.6 ms. Across six traces that fallback was 83.8% of all
// metadata time while being 4% of the calls.
#ifndef MLA_V12_PARALLEL_BATCH_CHUNK
#define MLA_V12_PARALLEL_BATCH_CHUNK 4096
#endif

// Below this the three barriers bracketing each pass cost more than the pass
// saves, so the dispatch prefers the serial planner. See the measurement in the
// commit message: 4096 -> 1024 costs 3.7%, and it degrades from there.
#ifndef MLA_V12_PARALLEL_BATCH_CHUNK_MIN
#define MLA_V12_PARALLEL_BATCH_CHUNK_MIN 256
#endif

// Scratch layout: three scalars and the five-slot scan carry, then the five
// per-batch prefix arrays.
static constexpr int32_t kMlaV12ScratchScalarBytes   = sizeof(int32_t) * (3 + 5);
static constexpr int32_t kMlaV12ScratchBytesPerBatch = sizeof(int32_t) * 5;

// Scales the sqrt(workload) split-K law; absorbs the arch reduction/compute
// cost ratio. 1.2 tuned on gfx950; retune per arch if needed.
static constexpr float MLA_V12_SPLIT_COEF = 1.2f;

// Workload-adaptive KV-split count for "auto" mode (max_split_per_batch < 0).
// The legacy cap of 16 under-splits long ctx, so the count is derived from the
// workload instead. Both terms of the cost are spread over the machine: stage1
// wall ~ a*W/e (e workgroups run concurrently, W = sum_blocks total) and the
// reduction wall ~ b*e/num_clusters (e partials over the same clusters), so the
// optimum is e* = sqrt((a/b) * W * num_clusters) -- it scales with the WIDTH of
// the machine, not just the work. In auto mode num_splits is num_clusters, so it
// doubles as that width here. eff is clamped to [1, num_splits]; eff <=
// num_splits keeps the reduce-buffer worst-case reservation valid (CUDA-graph
// safe). coef is MLA_V12_SPLIT_COEF.
//
// A per-unit sum(sqrt(w_i)) instead of sqrt(W * num_clusters) is only equivalent
// when the unit count already equals num_clusters; with n units it is off by
// sqrt(num_clusters / n), i.e. 16x low for a single unit on a 256-CU part, which
// starves exactly the low-concurrency decode it is meant to serve.
//
// Explicit (>= 0) requests keep the exact count asked for.
__device__ __forceinline__ int32_t
mla_v12_effective_splits(const MlaMetadataV1KernelParameter& params, const int32_t sum_blocks)
{
    if(!params.auto_split)
    {
        return params.num_splits;
    }
    const float work =
        static_cast<float>(max(1, sum_blocks)) * static_cast<float>(max(1, params.num_splits));
    int32_t eff = static_cast<int32_t>(lrintf(MLA_V12_SPLIT_COEF * sqrtf(work)));
    return max(1, min(eff, params.num_splits));
}

template <typename Traits>
__device__ __forceinline__ int32_t mla_v12_num_qo_tiles(const MlaMetadataV1KernelParameter& params,
                                                        const int32_t seqlen_qo)
{
    if constexpr(Traits::kQoSplits)
    {
        // An empty request (graph padding) still needs one tile; zero tiles never advance the
        // planner past it.
        if(params.num_heads * 2 > Traits::kPackedQoLenPerWg)
        {
            return max(seqlen_qo, 1);
        }
        const int32_t packed_qo_len = seqlen_qo * params.num_heads;
        return max(integer_divide_ceil_power2(
                       packed_qo_len, Traits::kPackedQoLenPerWg, Traits::kPackedQoLenPerWg_log2),
                   1);
    }
    else
    {
        return 1;
    }
}

template <typename Traits>
__device__ __forceinline__ int32_t
mla_v12_compute_sum_blocks(const MlaMetadataV1KernelParameter& params,
                           QoState<Traits>& qo_state,
                           int32_t* p_lds_seqlens_qo,
                           int32_t* p_lds_seqlens_kv,
                           const int32_t ori_seqlen_qo,
                           const int32_t num_batches,
                           const int32_t lane_idx)
{
    int32_t sum_blocks = 0;
    for(int32_t bid = lane_idx; bid < num_batches; bid += opus::get_warp_size())
    {
        const int32_t bid_ori = Traits::kIsSparse ? (bid / ori_seqlen_qo / params.qk_batch_ratio)
                                                  : (bid / params.qk_batch_ratio);
        const int32_t kv_end  = params.p_seqlens_kv_indptr[bid_ori + 1];
        const int32_t seqlen_kv =
            Traits::kIsSparse ? min(kv_end - params.p_seqlens_kv_indptr[bid_ori], params.topk)
                              : (kv_end - params.p_seqlens_kv_indptr[bid_ori]);

        if constexpr(Traits::kLdsBatchInfo)
        {
            p_lds_seqlens_kv[bid] = seqlen_kv;
        }
        // Stored before mla_v12_num_qo_tiles, which reads it back through qo_state.
        if constexpr(QoState<Traits>::is_unique() == false)
        {
            p_lds_seqlens_qo[bid] =
                params.p_seqlens_qo_indptr[bid_ori + 1] - params.p_seqlens_qo_indptr[bid_ori];
        }

        int32_t seqlen_qo;
        if constexpr(QoState<Traits>::is_unique())
        {
            seqlen_qo = qo_state.get_seqlen(bid);
        }
        else
        {
            seqlen_qo =
                params.p_seqlens_qo_indptr[bid_ori + 1] - params.p_seqlens_qo_indptr[bid_ori];
            p_lds_seqlens_qo[bid] = seqlen_qo;
        }

        const int32_t num_blocks = integer_divide_ceil_power2(
            seqlen_kv, params.kv_granularity, params.kv_granularity_log2);
        const int32_t num_qo_tiles = mla_v12_num_qo_tiles<Traits>(params, seqlen_qo);
        const int32_t unit_blocks  = num_blocks + params.fixed_over_head_num_blocks;
        sum_blocks += unit_blocks * num_qo_tiles;
    }

    return aiter::warpReduce<aiter::AddFunctor, decltype(sum_blocks), opus::get_warp_size()>(
        sum_blocks);
}

// Rows per thread that the whole-row pass loads before it reads any of them.
static constexpr int32_t MLA_V12_WHOLE_ROW_UNROLL = 8;

// Whole-row fast path of the parallel planner. When every batch is one KV block
// (1 <= seqlen_kv <= kv_granularity), every batch costs the same 1 + overhead blocks,
// so the scan below gives batch b one whole work (work b) and deals the works out
// in runs of k = payload / (1 + overhead) per CU. No work splits, and the runs end
// within eff_splits <= num_cu CUs because k >= ceil(num_batches / eff_splits).
// This writes that same plan, byte for byte, with every thread of the workgroup
// instead of the scan's lane-per-batch passes. Returns false, with nothing written,
// for any other input. The dispatch runs the parallel planner only for page size 1,
// one query row a batch and unfolded heads, so kv_offset is 0 and the qo range is
// QoState's.
// p_lds_flag: a word of the kernel's dynamic LDS that the scan never uses. A
// __syncthreads_or would add static LDS on top of a launch that asks for all of it.
template <typename Traits>
__device__ bool mla_v12_plan_whole_rows(const MlaMetadataV1KernelParameter& params,
                                        QoState<Traits>& qo_state,
                                        int32_t* p_lds_flag)
{
    if constexpr(Traits::kQoSplits || Traits::kIsSparse)
    {
        return false;
    }
    constexpr int32_t kUnroll = MLA_V12_WHOLE_ROW_UNROLL;
    const int32_t num_batches = params.num_batches;
    const int32_t* p_kv       = params.p_seqlens_kv_indptr;
    const int32_t tid         = threadIdx.x;
    const int32_t stride      = blockDim.x;

    // Any thread that finds a batch that is not one KV block raises the flag, and
    // every thread stops at its next pass once it sees it.
    volatile int32_t* p_flag = p_lds_flag;
    if(tid == 0)
    {
        *p_flag = (num_batches < 1) ? 1 : 0;
    }
    __syncthreads();
    // Indices past the last batch load the last batch again, so every load of a pass
    // is unconditional and in flight at once.
    for(int32_t base = tid; (base < num_batches) && (*p_flag == 0); base += stride * kUnroll)
    {
        int32_t lo[kUnroll], hi[kUnroll];
#pragma unroll
        for(int32_t u = 0; u < kUnroll; ++u)
        {
            const int32_t bid = opus::min(base + u * stride, num_batches - 1);
            lo[u]             = p_kv[bid];
            hi[u]             = p_kv[bid + 1];
        }
        bool not_whole = false;
#pragma unroll
        for(int32_t u = 0; u < kUnroll; ++u)
        {
            const int32_t seqlen_kv = hi[u] - lo[u];
            not_whole |= (seqlen_kv < 1) || (seqlen_kv > params.kv_granularity);
        }
        if(not_whole)
        {
            *p_flag = 1;
        }
    }
    __syncthreads();
    if(*p_flag != 0)
    {
        return false;
    }

    const int32_t unit_blocks = 1 + params.fixed_over_head_num_blocks;
    const int32_t sum_blocks  = num_batches * unit_blocks;
    const int32_t eff_splits  = mla_v12_effective_splits(params, sum_blocks);
    if(eff_splits < 1)
    {
        return false;
    }
    const int32_t payload =
        integer_divide_ceil(sum_blocks, eff_splits) + params.fixed_over_head_num_blocks;
    const int64_t works_per_cu = payload / unit_blocks;

    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);
    const int32_t kv_indptr0     = p_kv[0];
    for(int32_t base = tid; base < num_batches; base += stride * kUnroll)
    {
        int32_t lo[kUnroll], hi[kUnroll], qo_lo[kUnroll], qo_hi[kUnroll];
#pragma unroll
        for(int32_t u = 0; u < kUnroll; ++u)
        {
            const int32_t bid = opus::min(base + u * stride, num_batches - 1);
            lo[u]             = p_kv[bid];
            hi[u]             = p_kv[bid + 1];
            qo_lo[u]          = qo_state.get_begin(bid);
            qo_hi[u]          = qo_state.get_end(bid);
        }
#pragma unroll
        for(int32_t u = 0; u < kUnroll; ++u)
        {
            const int32_t bid = base + u * stride;
            if(bid < num_batches)
            {
                MlaWorkInfo work_info{};
                work_info.batch_idx      = bid;
                work_info.partial_qo_loc = -1;
                work_info.qo_start       = qo_lo[u];
                work_info.qo_end         = qo_hi[u];
                work_info.kv_start       = lo[u] - kv_indptr0;
                work_info.kv_end         = hi[u] - kv_indptr0;
                p_work_info_set[bid]     = work_info;
            }
        }
    }

    for(int32_t cid = tid; cid <= params.num_cu; cid += stride)
    {
        const int64_t works_before = cid * works_per_cu;
        params.p_work_indptr[cid] =
            (works_before < num_batches) ? static_cast<int32_t>(works_before) : num_batches;
    }
    // The scan writes reduce_indptr[0, num_batches] and then fills up to its size with
    // the number of partials, which is 0 here.
    const int32_t reduce_end = opus::max(num_batches + 1, params.reduce_indptr_size);
    for(int32_t i = tid; i < reduce_end; i += stride)
    {
        params.p_reduce_indptr[i] = 0;
    }
    if(tid == 0)
    {
        params.p_work_metadata_ptrs[0] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
        params.p_work_metadata_ptrs[1] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p_work_info_set));
    }
    return true;
}

// Parallel planner: Phase 1 (warp 0) runs an O(num_batches) scan
// recording each batch's start CU / remainder / prefix counts;
// phase 2 fills every batch's fragments in parallel (one warp per batch).
// kStaticChunk pins the chunk at compile time; 0 takes it from params instead.
// Both are correct, but folding it is worth ~19% -- the offsets and the loop
// bounds stop being values the compiler has to carry. The card that fits the
// full chunk therefore gets the pinned instantiation, and anything else falls
// back to the runtime one rather than to the serial planner.
template <typename Traits, int32_t kStaticChunk = 0>
__launch_bounds__(opus::get_warp_size() * MLA_V12_FILL_WARPS, 1) __global__
    void kn_get_mla_metadata_v1_2_parallel(MlaMetadataV1KernelParameter params)
{
    using QoState = QoState<Traits>;

    const int32_t num_batches   = params.num_batches;
    const int32_t ori_seqlen_qo = params.ori_seqlen_qo;

    extern __shared__ uint8_t p_smem[];
    int32_t* p_lds_seqlens_qo = reinterpret_cast<int32_t*>(p_smem);
    int32_t* p_lds_seqlens_kv = p_lds_seqlens_qo + (QoState::is_unique() ? 0 : num_batches);
    int32_t* p_lds_after      = p_lds_seqlens_kv + (Traits::kLdsBatchInfo ? num_batches : 0);

    // Scalars [payload, num_works, last_reduce_indptr] followed by five per-batch
    // prefix arrays produced by the phase-1 scan.
    // Set by the dispatch to the most batches whose scratch fits this card's
    // LDS, which is what lets one build serve gfx942's 64 KiB and gfx950's 160.
    const int32_t kBatchChunk = (kStaticChunk > 0) ? kStaticChunk : params.batch_chunk;

    int32_t* p_lds_scalars        = p_lds_after;
    // Five slots for the scan state carried between chunks. They must sit
    // inside the reserved scalar block: writing past index 2 would land on
    // p_lds_start_cu and silently corrupt the chunk's own prefix.
    int32_t* p_lds_carry          = p_lds_scalars + 3;
    int32_t* p_lds_start_cu       = p_lds_carry + 5;
    int32_t* p_lds_remain_payload = p_lds_start_cu + kBatchChunk;
    int32_t* p_lds_works_before   = p_lds_remain_payload + kBatchChunk;
    int32_t* p_lds_reduce_before  = p_lds_works_before + kBatchChunk;
    int32_t* p_lds_partial_before = p_lds_reduce_before + kBatchChunk;

    QoState qo_state(
        params.uni_seqlen_qo,
        ori_seqlen_qo,
        params.qk_batch_ratio,
        p_lds_seqlens_qo,
        params.p_seqlens_qo_indptr);

    // p_lds_scalars[1] and [2] are spare: the scan uses [0] and the carry after them.
    if(params.whole_rows && mla_v12_plan_whole_rows<Traits>(params, qo_state, p_lds_scalars + 1))
    {
        return;
    }

    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);

    const int32_t tid       = threadIdx.x;
    const int32_t lane_idx  = opus::lane_id();
    const int32_t warp_id   = tid / opus::get_warp_size();
    const int32_t num_warps = blockDim.x / opus::get_warp_size();
    const int32_t overhead  = params.fixed_over_head_num_blocks;
    const int32_t kv_gran   = params.kv_granularity;

    // Phase 1 (warp 0): closed-form scan, no stores
    if(warp_id == 0)
    {
        const int32_t sum_blocks = mla_v12_compute_sum_blocks<Traits>(params,
                                                                      qo_state,
                                                                      p_lds_seqlens_qo,
                                                                      p_lds_seqlens_kv,
                                                                      ori_seqlen_qo,
                                                                      num_batches,
                                                                      lane_idx);

        const int32_t eff_splits    = mla_v12_effective_splits(params, sum_blocks);
        const int32_t payload       = integer_divide_ceil(sum_blocks, eff_splits) + overhead;
        const int32_t blocks_per_cu = payload - overhead;

        if(lane_idx == 0)
        {
            params.p_reduce_indptr[0] = 0;
            params.p_work_indptr[0]   = 0;
            params.p_work_metadata_ptrs[0] =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
            params.p_work_metadata_ptrs[1] =
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p_work_info_set));
            p_lds_scalars[0] = payload;

        }
    }

    __syncthreads();

    const int32_t payload       = p_lds_scalars[0];
    const int32_t blocks_per_cu = payload - overhead;
    const int32_t num_cu        = params.num_cu;

    // Phase 2a: mark every CU as "nothing assigned". The totals are only known
    // once the last chunk has been scanned, so the entries phase 2 never writes
    // get patched to total_works after the loop instead. Deriving them from the
    // carry is what lets the separate totals-only pre-pass go: that pre-pass was
    // one thread walking every batch, and it cost 245 us at 4096 batches.
    constexpr int32_t kNoWork = -1;
    for(int32_t cid = tid + 1; cid <= num_cu; cid += blockDim.x)
    {
        params.p_work_indptr[cid] = kNoWork;
    }

    __syncthreads();

    // Chunked phase 1 + phase 2. The scan state below is carried ACROSS chunks:
    // stopping at a batch boundary and resuming is exactly what phase 1 does
    // between batches anyway.
    int32_t scan_curr_cu        = 0;
    int32_t scan_remain_payload = p_lds_scalars[0];
    int32_t scan_num_works      = 0;
    int32_t scan_reduce_indptr  = 0;
    int32_t scan_partial_idx    = 0;

    for(int32_t chunk_lo = 0; chunk_lo < num_batches; chunk_lo += kBatchChunk)
    {
        const int32_t chunk_hi = opus::min(chunk_lo + kBatchChunk, num_batches);

        // Phase 1 for this chunk (warp 0, lane 0): record the per-batch prefix.
        if(warp_id == 0 && lane_idx == 0)
        {
            int32_t curr_cu             = scan_curr_cu;
            int32_t remain_payload      = scan_remain_payload;
            int32_t num_works           = scan_num_works;
            int32_t last_reduce_indptr  = scan_reduce_indptr;
            int32_t partial_idx         = scan_partial_idx;
            for(int32_t bid = chunk_lo; bid < chunk_hi; ++bid)
            {
                p_lds_start_cu[bid - chunk_lo]       = curr_cu;
                p_lds_remain_payload[bid - chunk_lo] = remain_payload;
                p_lds_works_before[bid - chunk_lo]   = num_works;
                p_lds_reduce_before[bid - chunk_lo]  = last_reduce_indptr;
                p_lds_partial_before[bid - chunk_lo] = partial_idx;

                const int32_t seqlen_kv =
                    Traits::kLdsBatchInfo
                        ? p_lds_seqlens_kv[bid]
                        : (params.p_seqlens_kv_indptr[bid + 1] - params.p_seqlens_kv_indptr[bid]);
                const int32_t num_kv_blocks =
                    integer_divide_ceil_power2(seqlen_kv, kv_gran, params.kv_granularity_log2);
                const int32_t qo_tile_size = qo_state.get_seqlen(bid);

                if(num_kv_blocks + overhead <= remain_payload)
                {
                    num_works += 1;
                    remain_payload -= (num_kv_blocks + overhead);
                }
                else
                {
                    int32_t num_fresh_frags, num_frags;
                    if(remain_payload > overhead)
                    {
                        const int32_t remain_blocks = num_kv_blocks - (remain_payload - overhead);
                        num_fresh_frags = integer_divide_ceil(remain_blocks, blocks_per_cu);
                        num_frags       = num_fresh_frags + 1;
                        curr_cu += num_fresh_frags;
                        remain_payload =
                            payload -
                            ((remain_blocks - (num_fresh_frags - 1) * blocks_per_cu) + overhead);
                    }
                    else
                    {
                        num_fresh_frags = integer_divide_ceil(num_kv_blocks, blocks_per_cu);
                        num_frags       = num_fresh_frags;
                        curr_cu += num_fresh_frags;
                        remain_payload =
                            payload -
                            ((num_kv_blocks - (num_fresh_frags - 1) * blocks_per_cu) + overhead);
                    }
                    num_works += num_frags;
                    if(num_frags > 1)
                    {
                        last_reduce_indptr += num_frags;
                        partial_idx += num_frags * qo_tile_size;
                    }
                }
            }
            p_lds_carry[0] = curr_cu;
            p_lds_carry[1] = remain_payload;
            p_lds_carry[2] = num_works;
            p_lds_carry[3] = last_reduce_indptr;
            p_lds_carry[4] = partial_idx;
        }

        __syncthreads();

        // Phase 2 for this chunk: one warp per batch, as before.
        for(int32_t bid = chunk_lo + warp_id; bid < chunk_hi; bid += num_warps)
        {
            const int32_t start_cu           = p_lds_start_cu[bid - chunk_lo];
            const int32_t remain_payload     = p_lds_remain_payload[bid - chunk_lo];
            const int32_t num_works_before   = p_lds_works_before[bid - chunk_lo];
            const int32_t reduce_before      = p_lds_reduce_before[bid - chunk_lo];
            const int32_t partial_idx_before = p_lds_partial_before[bid - chunk_lo];

            const int32_t kv_indptr0 = params.p_seqlens_kv_indptr[0];
            const int32_t kv_begin   = params.p_seqlens_kv_indptr[bid] - kv_indptr0;
            const int32_t kv_end     = params.p_seqlens_kv_indptr[bid + 1] - kv_indptr0;
            const int32_t seqlen_kv =
                Traits::kLdsBatchInfo ? p_lds_seqlens_kv[bid] : (kv_end - kv_begin);
            const int32_t num_kv_blocks =
                integer_divide_ceil_power2(seqlen_kv, kv_gran, params.kv_granularity_log2);
            const int32_t qo_tile_size = qo_state.get_seqlen(bid);
            const int32_t qo_start     = qo_state.get_begin(bid);
            const int32_t qo_end       = qo_state.get_end(bid);

            const bool fits_current_cu = (num_kv_blocks + overhead <= remain_payload);
            int32_t num_fresh_frags, num_frags;
            bool waste_start_cu;
            if(fits_current_cu)
            {
                num_fresh_frags = 1;
                num_frags       = 1;
                waste_start_cu  = false;
            }
            else if(remain_payload > overhead)
            {
                const int32_t remain_blocks = num_kv_blocks - (remain_payload - overhead);
                num_fresh_frags             = integer_divide_ceil(remain_blocks, blocks_per_cu);
                num_frags                   = num_fresh_frags + 1;
                waste_start_cu              = false;
            }
            else
            {
                num_fresh_frags = integer_divide_ceil(num_kv_blocks, blocks_per_cu);
                num_frags       = num_fresh_frags;
                waste_start_cu  = true;
            }
            const bool is_split             = (num_frags > 1);
            const int32_t first_frag_blocks = remain_payload - overhead;

            // Per-batch reduce bookkeeping + the wasted-CU close (lane 0).
            if(lane_idx == 0)
            {
                if(is_split)
                {
                    params.p_reduce_indptr[bid + 1]        = reduce_before + num_frags;
                    params.p_reduce_final_map[bid * 2]     = qo_start;
                    params.p_reduce_final_map[bid * 2 + 1] = qo_end;
                }
                else
                {
                    params.p_reduce_indptr[bid + 1] = reduce_before;
                }
                if(waste_start_cu && (start_cu + 1 <= num_cu))
                {
                    params.p_work_indptr[start_cu + 1] = num_works_before;
                }
            }

            // Each fragment -> one work covering kv blocks [block_begin, block_end)
            // of this batch, landing in CU frag_cu.
            for(int32_t frag_idx = lane_idx; frag_idx < num_frags; frag_idx += opus::get_warp_size())
            {
                int32_t block_begin, block_end, frag_cu;
                if(fits_current_cu)
                {
                    block_begin = 0;
                    block_end   = num_kv_blocks;
                    frag_cu     = start_cu;
                }
                else if(!waste_start_cu)
                {
                    block_begin =
                        (frag_idx == 0) ? 0 : (first_frag_blocks + (frag_idx - 1) * blocks_per_cu);
                    block_end = (frag_idx < num_fresh_frags)
                                    ? (first_frag_blocks + frag_idx * blocks_per_cu)
                                    : num_kv_blocks;
                    frag_cu   = start_cu + frag_idx;
                }
                else
                {
                    block_begin = frag_idx * blocks_per_cu;
                    block_end   = (frag_idx < num_fresh_frags - 1) ? ((frag_idx + 1) * blocks_per_cu)
                                                                   : num_kv_blocks;
                    frag_cu     = start_cu + 1 + frag_idx;
                }

                const int32_t frag_kv_start = kv_begin + block_begin * kv_gran;
                const int32_t frag_kv_end   = opus::min(kv_begin + block_end * kv_gran, kv_end);
                const int32_t work_idx      = num_works_before + frag_idx;
                const int32_t partial_qo_loc =
                    is_split ? (partial_idx_before + frag_idx * qo_tile_size) : -1;

                MlaWorkInfo work_info{};
                work_info.batch_idx       = bid;
                work_info.qo_start        = qo_start;
                work_info.qo_end          = qo_end;
                work_info.kv_start        = frag_kv_start;
                work_info.kv_end          = frag_kv_end;
                work_info.kv_offset       = kv_end - frag_kv_end;
                work_info.partial_qo_loc  = partial_qo_loc;
                p_work_info_set[work_idx] = work_info;

                if(is_split)
                {
                    params.p_reduce_partial_map[reduce_before + frag_idx] =
                        partial_idx_before + frag_idx * qo_tile_size;
                }

                // Non-final fragments fully fill (close) their CU with one work.
                const bool is_last_frag = (frag_idx == num_frags - 1);
                if(!is_last_frag && (frag_cu + 1 <= num_cu))
                {
                    params.p_work_indptr[frag_cu + 1] = work_idx + 1;
                }
            }
        }

        __syncthreads();

        // Every thread takes a private copy of where the scan stopped, so the
        // next chunk's phase 1 resumes from it and the totals are in hand after
        // the loop. The second barrier is what keeps that next phase 1 from
        // overwriting p_lds_carry while a straggler is still reading it.
        scan_curr_cu        = p_lds_carry[0];
        scan_remain_payload = p_lds_carry[1];
        scan_num_works      = p_lds_carry[2];
        scan_reduce_indptr  = p_lds_carry[3];
        scan_partial_idx    = p_lds_carry[4];

        __syncthreads();
    }

    // The carry holds exactly what the pre-pass used to produce.
    const int32_t total_works = scan_num_works;

    for(int32_t cid = tid + 1; cid <= num_cu; cid += blockDim.x)
    {
        if(params.p_work_indptr[cid] == kNoWork)
        {
            params.p_work_indptr[cid] = total_works;
        }
    }

    // Phase 3: fill the reduce_indptr tail
    const int32_t total_reduce = scan_reduce_indptr;
    for(int32_t i = num_batches + tid; i < params.reduce_indptr_size; i += blockDim.x)
    {
        params.p_reduce_indptr[i] = total_reduce;
    }
}

template <typename Traits>
__launch_bounds__(opus::get_warp_size(), 1) __global__
    void kn_get_mla_metadata_v1_2(MlaMetadataV1KernelParameter params)
{
    using QoState = QoState<Traits>;

    const int32_t ori_seqlen_qo = [&]() {
        if constexpr(Traits::kIsSparse)
        {
            return params.p_seqlens_qo_indptr[1] - params.p_seqlens_qo_indptr[0];
        }
        else
        {
            return params.ori_seqlen_qo;
        }
    }();

    const int32_t num_batches = [&]() {
        if constexpr(Traits::kIsSparse)
        {
            return params.num_batches * ori_seqlen_qo;
        }
        else
        {
            return params.num_batches;
        }
    }();

    extern __shared__ uint8_t p_smem[];
    int32_t* p_lds_seqlens_qo = reinterpret_cast<int32_t*>(p_smem);
    int32_t* p_lds_seqlens_kv = p_lds_seqlens_qo + (QoState::is_unique() ? 0 : num_batches);

    QoState qo_state(
        params.uni_seqlen_qo,
        ori_seqlen_qo,
        params.qk_batch_ratio,
        p_lds_seqlens_qo,
        params.p_seqlens_qo_indptr);

    const int32_t lane_idx = opus::lane_id();

    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);

    const int32_t sum_blocks = mla_v12_compute_sum_blocks<Traits>(
        params, qo_state, p_lds_seqlens_qo, p_lds_seqlens_kv, ori_seqlen_qo, num_batches, lane_idx);

    if(lane_idx == 0)
    {
        params.p_reduce_indptr[0] = 0;
        params.p_work_indptr[0]   = 0;
        params.p_work_metadata_ptrs[0] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
        params.p_work_metadata_ptrs[1] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p_work_info_set));
    }

    // same eff_splits as the phase-1 count so fill and count agree
    const int32_t eff_splits = mla_v12_effective_splits(params, sum_blocks);
    const int32_t payload =
        integer_divide_ceil(sum_blocks, eff_splits) + params.fixed_over_head_num_blocks;
    const int32_t page_size   = params.page_size;
    int32_t curr_batch        = 0; // batch ID of the batch which is under review
    int32_t curr_kv_block     = 0; // #blocks handled by previous cu part(s)
    int32_t curr_n_split_idx  = 0; // #cu parts used to handle current batch
    int32_t curr_qo_tile_idx  = 0;
    int32_t curr_sub_head_idx = 0;

    int32_t curr_kv_begin = 0;
    // The size of 1st element equals to the end loc of the 1st element.
    int32_t curr_kv_end    = Traits::kLdsBatchInfo ? p_lds_seqlens_kv[0]
                             : Traits::kIsSparse   ? min(params.p_seqlens_kv_indptr[1], params.topk)
                                                   : params.p_seqlens_kv_indptr[1];
    int32_t curr_kv_seqlen = curr_kv_end - curr_kv_begin;

    int32_t num_works          = 0;
    int32_t partial_idx        = 0;
    int32_t tot_qo_tiles       = 0;
    int32_t last_reduce_indptr = 0;
    bool cur_tail_done         = false;

    for(int32_t cid = 0; cid < params.num_cu; ++cid)
    {
        int32_t remain_payload = payload;
        while(curr_batch < num_batches)
        {
            const int32_t seqlen_qo     = qo_state.get_seqlen(curr_batch);
            const int32_t num_qo_tiles  = mla_v12_num_qo_tiles<Traits>(params, seqlen_qo);
            const int32_t qo_tile_size  = integer_divide_ceil(seqlen_qo, num_qo_tiles);
            const int32_t num_kv_blocks = integer_divide_ceil_power2(
                curr_kv_seqlen, params.kv_granularity, params.kv_granularity_log2);
            const int32_t remain_kv_blocks = num_kv_blocks - curr_kv_block;

            // If current cu part is able to handle this batch of seqences
            if(remain_payload >= (remain_kv_blocks + params.fixed_over_head_num_blocks) ||
               cur_tail_done)
            {
                const int32_t num_splits = curr_n_split_idx + 1;

                auto fill_work_info = [&](const int32_t split_idx) {
                    const int32_t global_qo_tile_idx = tot_qo_tiles;
                    const int32_t curr_batch_kv =
                        Traits::kIsSparse ? (curr_batch / ori_seqlen_qo / params.qk_batch_ratio)
                                          : curr_batch;

                    MlaWorkInfo work_info{};
                    work_info.batch_idx = curr_batch_kv;
                    work_info.qo_start =
                        qo_state.get_begin(curr_batch) + curr_qo_tile_idx * qo_tile_size;
                    work_info.qo_end =
                        opus::min(work_info.qo_start + qo_tile_size, qo_state.get_end(curr_batch));
                    work_info.kv_start = curr_kv_begin + (curr_kv_block * params.kv_granularity);
                    if(page_size == 1)
                    {
                        // round-robin CP: no local-causal trim (full local kv per
                        // work); kernel masks on global positions.
                        int32_t batch_tail =
                            params.is_cp_round_robin ? 0 : (num_qo_tiles - 1 - curr_qo_tile_idx);
                        if constexpr(!Traits::kIsSparse)
                        {
                            if(params.qk_batch_ratio != 1)
                            {
                                batch_tail =
                                    num_qo_tiles -
                                    (work_info.qo_start / params.qk_batch_ratio) % ori_seqlen_qo -
                                    1;
                            }
                        }
                        batch_tail       = params.is_causal ? opus::max(batch_tail, 0) : 0;
                        work_info.kv_end = opus::min(work_info.kv_start +
                                                         (remain_kv_blocks * params.kv_granularity),
                                                     curr_kv_end - batch_tail);
                        if((curr_kv_end - work_info.kv_end < params.tail_done_threshold &&
                            curr_kv_end - work_info.kv_end > 0) ||
                           cur_tail_done)
                        {
                            work_info.kv_end = opus::min(curr_kv_end - batch_tail, curr_kv_end);
                        }
                        work_info.kv_offset = curr_kv_end - work_info.kv_end;
                        if(Traits::kIsSparse && params.qk_batch_ratio == 1)
                        {
                            work_info.batch_idx = curr_batch / ori_seqlen_qo;
                            work_info.kv_offset += ori_seqlen_qo - 1 - (curr_batch % ori_seqlen_qo);
                        }
                    }
                    else
                    {
                        work_info.kv_end = opus::min(work_info.kv_start +
                                                         (remain_kv_blocks * params.kv_granularity),
                                                     curr_kv_end);
                        work_info.kv_offset =
                            (curr_kv_end - work_info.kv_end == 0)
                                ? 0
                                : ((curr_kv_end - work_info.kv_end - 1) * page_size +
                                   params.p_kv_last_page_lens[curr_batch_kv]);
                    }
                    // split related info
                    if(curr_n_split_idx > 0)
                    {
                        // set work info
                        work_info.partial_qo_loc = partial_idx;

                        // set reduce info
                        params.p_reduce_indptr[global_qo_tile_idx + 1] =
                            last_reduce_indptr + num_splits;
                        params.p_reduce_final_map[global_qo_tile_idx * 2]     = work_info.qo_start;
                        params.p_reduce_final_map[global_qo_tile_idx * 2 + 1] = work_info.qo_end;
                        params.p_reduce_partial_map[last_reduce_indptr + split_idx] =
                            partial_idx - (curr_n_split_idx - split_idx) * qo_tile_size;
                    }
                    else
                    {
                        work_info.partial_qo_loc                       = -1;
                        params.p_reduce_indptr[global_qo_tile_idx + 1] = last_reduce_indptr;
                    }

                    p_work_info_set[num_works] = work_info;
                };

                // record a work in work_info_set
                if(curr_n_split_idx > 0)
                {
                    for(int32_t idx = lane_idx; idx < num_splits; idx += opus::get_warp_size())
                    {
                        fill_work_info(idx);
                    }

                    partial_idx += qo_tile_size;
                    last_reduce_indptr += num_splits;
                }
                else
                {
                    fill_work_info(0);
                }

                tot_qo_tiles += 1;
                num_works += 1;

                remain_payload -= (remain_kv_blocks + params.fixed_over_head_num_blocks);

                // update state
                curr_qo_tile_idx =
                    (curr_qo_tile_idx == (num_qo_tiles - 1)) ? 0 : (curr_qo_tile_idx + 1);
                if((Traits::kQoSplits == false) || (curr_qo_tile_idx == 0))
                {
                    ++curr_batch;
                    // same as curr_sub_head_idx = (curr_sub_head_idx + 1) % params.qk_batch_ratio;
                    curr_sub_head_idx = (curr_sub_head_idx == (params.qk_batch_ratio - 1))
                                            ? 0
                                            : (curr_sub_head_idx + 1);
                    if(curr_batch < num_batches)
                    {
                        if(curr_sub_head_idx == 0)
                        {
                            if constexpr(Traits::kLdsBatchInfo)
                            {
                                curr_kv_seqlen = p_lds_seqlens_kv[curr_batch];
                            }
                            else
                            {
                                const int32_t bid_ori =
                                    Traits::kIsSparse
                                        ? (curr_batch / ori_seqlen_qo / params.qk_batch_ratio)
                                        : (curr_batch / params.qk_batch_ratio);
                                curr_kv_seqlen = params.p_seqlens_kv_indptr[bid_ori + 1] -
                                                 params.p_seqlens_kv_indptr[bid_ori];
                                curr_kv_seqlen = Traits::kIsSparse
                                                     ? min(curr_kv_seqlen, params.topk)
                                                     : curr_kv_seqlen;
                            }
                            curr_kv_begin =
                                Traits::kIsSparse ? (curr_kv_begin + params.topk) : curr_kv_end;
                            curr_kv_end = curr_kv_begin + curr_kv_seqlen;
                        }
                        curr_kv_block    = 0;
                        curr_n_split_idx = 0;
                        cur_tail_done    = false;
                    }
                }
                else
                {
                    curr_kv_block    = 0;
                    curr_n_split_idx = 0;
                    cur_tail_done    = false;
                }
            }
            else
            {
                if(remain_payload > params.fixed_over_head_num_blocks)
                {
                    const int32_t consuming_blks =
                        remain_payload - params.fixed_over_head_num_blocks;

                    auto fill_work_info = [&]() {
                        const int32_t curr_batch_kv =
                            Traits::kIsSparse ? (curr_batch / ori_seqlen_qo / params.qk_batch_ratio)
                                              : curr_batch;
                        MlaWorkInfo work_info{};
                        work_info.batch_idx = curr_batch_kv;
                        work_info.qo_start =
                            qo_state.get_begin(curr_batch) + curr_qo_tile_idx * qo_tile_size;
                        work_info.qo_end = opus::min(work_info.qo_start + qo_tile_size,
                                                     qo_state.get_end(curr_batch));
                        work_info.kv_start =
                            curr_kv_begin + (curr_kv_block * params.kv_granularity);
                        if(page_size == 1)
                        {
                            // round-robin CP: no local-causal trim (see note above).
                            int32_t batch_tail = params.is_cp_round_robin
                                                     ? 0
                                                     : (num_qo_tiles - 1 - curr_qo_tile_idx);
                            if constexpr(!Traits::kIsSparse)
                            {
                                if(params.qk_batch_ratio != 1)
                                {
                                    batch_tail = num_qo_tiles -
                                                 (work_info.qo_start / params.qk_batch_ratio) %
                                                     ori_seqlen_qo -
                                                 1;
                                }
                            }
                            batch_tail       = params.is_causal ? opus::max(batch_tail, 0) : 0;
                            work_info.kv_end = opus::min(
                                work_info.kv_start + (consuming_blks * params.kv_granularity),
                                curr_kv_end - batch_tail);
                            if(curr_kv_end - work_info.kv_end < params.tail_done_threshold)
                            {
                                cur_tail_done    = true;
                                work_info.kv_end = opus::min(curr_kv_end, curr_kv_end - batch_tail);
                            }
                            work_info.kv_offset = curr_kv_end - work_info.kv_end;
                            if(Traits::kIsSparse && params.qk_batch_ratio == 1)
                            {
                                work_info.batch_idx = curr_batch / ori_seqlen_qo;
                                work_info.kv_offset +=
                                    ori_seqlen_qo - 1 - (curr_batch % ori_seqlen_qo);
                            }
                        }
                        else
                        {
                            work_info.kv_end = opus::min(
                                work_info.kv_start + (consuming_blks * params.kv_granularity),
                                curr_kv_end);
                            work_info.kv_offset =
                                (curr_kv_end - work_info.kv_end == 0)
                                    ? 0
                                    : ((curr_kv_end - work_info.kv_end - 1) * page_size +
                                       params.p_kv_last_page_lens[curr_batch_kv]);
                        }
                        work_info.partial_qo_loc = partial_idx;
                        if(!cur_tail_done)
                        {
                            p_work_info_set[num_works] = work_info;
                        }
                    };

                    // record a work in work_info_set
                    fill_work_info();
                    if(!cur_tail_done)
                    {
                        partial_idx += qo_tile_size;
                        num_works += 1;

                        // update state
                        curr_kv_block += consuming_blks;
                        ++curr_n_split_idx;
                    }
                }
                if(!cur_tail_done)
                {
                    break;
                }
            }
        }

        params.p_work_indptr[cid + 1] = num_works;
    }

    for(int32_t i = tot_qo_tiles + lane_idx; i < params.reduce_indptr_size;
        i += opus::get_warp_size())
    {
        params.p_reduce_indptr[i] = last_reduce_indptr;
    }
}

/////////////////////////////////////////////////////////////////////////////////////////////
// XCD-lane planner.
//
// The GPU hands workgroup i to XCD (i % num_xcd) and work_indptr forces workgroup order to equal
// work-slot order, so the workgroups form num_xcd lanes of C = num_cu/num_xcd rows each, one lane
// per XCD hence per L2, and the work slots walk that grid row by row, lane-fast.
//
// The qo tiles of one (batch, kv-fragment) read byte-identical KV, so they have to share a lane
// for the second and later ones to hit L2. kn_get_mla_metadata_v1_2 emits them on consecutive
// work slots, i.e. on num_xcd different XCDs. Reordering its greedy emission cannot fix that
// reliably: the distance between a batch's tiles comes out of the payload packing, i.e. out of
// the kv lengths, so it only lands on a multiple of num_xcd by luck. Here the placement is
// constructed instead: split each batch into F(b) fragments, enumerate the (batch, fragment)
// groups, deal them round-robin to lanes, and give each lane's groups their tiles. Affinity then
// holds for any batch count and any kv length.
//
// Balance: a lane gets every num_xcd-th group so lanes differ by at most one group, and the
// fragment counts are nudged up until the group total is a multiple of num_xcd, which makes the
// deal exact. Splitting finer is payload-neutral (it only adds reduce partials).
//
// The placement is closed form, which is what keeps this cheap: group g belongs to lane
// g % num_xcd as that lane's (g / num_xcd)-th group, a lane spreads its w_r works evenly over the
// rows so row k starts at j0(r, k) = ceil(k * w_r / rows), and the work slot of lane-local work j
// is then (works emitted by workgroups before num_xcd*k + r) + j - j0(r, k) with
// k = j * rows / w_r. So the plan is built warp-parallel into small LDS tables and every output
// array is filled warp-parallel from them, rather than by a serial cursor walk over the works.
//
// Only correct for the configuration the host gates on: uniform qo seqlen (so T and qo_tile_size
// are the same for every batch), dense, qk_batch_ratio == 1.
/////////////////////////////////////////////////////////////////////////////////////////////

// Exclusive prefix sum of val(0), ..., val(n-1) into p_out[0, n), one warp; n need not be a
// multiple of the warp size. Returns the total, uniform across the warp.
template <typename F>
__device__ __forceinline__ int32_t mla_v12_warp_exclusive_scan(int32_t* p_out,
                                                               const int32_t n,
                                                               F val)
{
    const int32_t lane_idx = opus::lane_id();
    int32_t base           = 0;
    for(int32_t off = 0; off < n; off += opus::get_warp_size())
    {
        const int32_t i   = off + lane_idx;
        const int32_t v   = (i < n) ? val(i) : 0;
        const int32_t inc = warp_prefix_sum(v, opus::get_warp_size());
        if(i < n)
        {
            p_out[i] = base + inc - v;
        }
        base += opus::shfl(inc, opus::get_warp_size() - 1);
    }
    return base;
}

template <typename Traits>
__launch_bounds__(opus::get_warp_size(), 1) __global__
    void kn_get_mla_metadata_v1_2_xcd(MlaMetadataV1KernelParameter params)
{
    using QoState = QoState<Traits>;

    const int32_t num_batches = params.num_batches;
    const int32_t lane_idx    = opus::lane_id();
    const int32_t num_xcd     = params.num_xcd;
    const int32_t num_cu      = params.num_cu;
    const int32_t rows        = num_cu / num_xcd;
    const int32_t kv_gran     = params.kv_granularity;
    const int32_t page_size   = params.page_size;
    // Upper bound on the group count, so the group -> batch map can be sized on the host:
    // F(b) <= max(1, ceil(blocks_b / bpf) + nudge/num_batches + 1), and sum_b blocks_b / bpf is
    // at most eff_splits <= num_splits by the definition of bpf. See the fragment loop below.
    const int32_t max_groups = params.num_splits + 2 * num_batches + num_xcd;

    extern __shared__ uint8_t p_smem[];
    int32_t* p_lds_seqlens_qo = reinterpret_cast<int32_t*>(p_smem);
    int32_t* p_lds_seqlens_kv = p_lds_seqlens_qo + (QoState::is_unique() ? 0 : num_batches);
    // The plan. Everything the emission needs is a plain LDS read: the fragment count per batch,
    // its prefix (so a group knows its batch and fragment index), the reduce-slot prefix, the
    // group -> batch map, the per-lane work count, the per-(lane, row) first-work table and the
    // per-workgroup work prefix (which is work_indptr itself).
    int32_t* p_lds_frags =
        reinterpret_cast<int32_t*>(p_lds_seqlens_kv + (Traits::kLdsBatchInfo ? num_batches : 0));
    int32_t* p_lds_cum_frags   = p_lds_frags + num_batches;
    int32_t* p_lds_cum_splits  = p_lds_cum_frags + num_batches;
    int32_t* p_lds_group_batch = p_lds_cum_splits + num_batches;
    int32_t* p_lds_lane_works  = p_lds_group_batch + max_groups;
    int32_t* p_lds_j0          = p_lds_lane_works + num_xcd;
    int32_t* p_lds_wb          = p_lds_j0 + num_xcd * (rows + 1);

    QoState qo_state(
        params.uni_seqlen_qo,
        params.ori_seqlen_qo,
        params.qk_batch_ratio,
        p_lds_seqlens_qo,
        params.p_seqlens_qo_indptr);

    MlaWorkInfo* p_work_info_set = reinterpret_cast<MlaWorkInfo*>(params.p_work_info_set_raw);

    const int32_t sum_blocks = mla_v12_compute_sum_blocks<Traits>(params,
                                                                  qo_state,
                                                                  p_lds_seqlens_qo,
                                                                  p_lds_seqlens_kv,
                                                                  params.ori_seqlen_qo,
                                                                  num_batches,
                                                                  lane_idx);

    const int32_t seqlen_qo0 = (num_batches > 0) ? qo_state.get_seqlen(0) : 0;
    const int32_t qo_tiles =
        (num_batches > 0) ? mla_v12_num_qo_tiles<Traits>(params, seqlen_qo0) : 1;
    const int32_t qo_tile_size = (num_batches > 0) ? integer_divide_ceil(seqlen_qo0, qo_tiles) : 1;

    // kv blocks of a batch, and the extent the fragments are cut out of
    auto kv_len_of = [&](const int32_t bid) -> int32_t {
        if constexpr(Traits::kLdsBatchInfo)
        {
            return p_lds_seqlens_kv[bid];
        }
        else
        {
            return params.p_seqlens_kv_indptr[bid + 1] - params.p_seqlens_kv_indptr[bid];
        }
    };
    auto kv_begin_of = [&](const int32_t bid) -> int32_t {
        return params.p_seqlens_kv_indptr[bid] - params.p_seqlens_kv_indptr[0];
    };
    auto blocks_of = [&](const int32_t bid) -> int32_t {
        return integer_divide_ceil_power2(kv_len_of(bid), kv_gran, params.kv_granularity_log2);
    };
    // Tile 0 is causally trimmed by qo_tiles - 1 tokens, the deepest trim of the group, and the
    // fragment boundaries have to be the same for every tile (that is what makes the tiles of a
    // fragment read identical KV). So fragments are cut out of the trimmed extent: a fragment
    // starting past it would come out with kv_start > kv_end and send the decode kernel off the
    // end of the cache. The last fragment still runs to the untrimmed end, so nothing is lost.
    const int32_t kv_tail_trim =
        ((page_size == 1) && params.is_causal && !params.is_cp_round_robin) ? (qo_tiles - 1) : 0;
    auto split_blocks_of = [&](const int32_t bid) -> int32_t {
        return max(1,
                   integer_divide_ceil_power2(
                       kv_len_of(bid) - kv_tail_trim, kv_gran, params.kv_granularity_log2));
    };

    // Same budget kn_get_mla_metadata_v1_2 packs against: it uses
    // payload = ceil(sum_blocks, eff_splits) + overhead and then blocks_per_cu = payload -
    // overhead, i.e. blocks_per_cu IS ceil(sum_blocks, eff_splits). sum_blocks already carries
    // the per-work overhead, so subtracting it again here would collapse bpf to 1 and explode
    // the fragment count (overhead is 16 for page_size == 1, not 1).
    const int32_t eff_splits = mla_v12_effective_splits(params, sum_blocks);
    const int32_t bpf        = max(1, integer_divide_ceil(sum_blocks, eff_splits));

    // F(b): the fragment count the payload budget implies, nudged up until the group total is a
    // multiple of num_xcd so the round-robin deal over lanes comes out exact. The nudge is spread
    // over the batches that exist and rounded back through the slice size `per`, which is what
    // keeps every fragment non-empty: F = ceil(blocks, per) puts the last fragment's start
    // strictly inside the extent. The total below is then what the batches actually took -- a
    // phantom group would send a lane past the last batch and scatter LDS and reduce_indptr out
    // of bounds.
    int32_t raw_groups = 0;
    for(int32_t b = lane_idx; b < num_batches; b += opus::get_warp_size())
    {
        const int32_t f = integer_divide_ceil(blocks_of(b), bpf);
        p_lds_frags[b]  = f;
        raw_groups += f;
    }
    raw_groups = aiter::warpReduce<aiter::AddFunctor, int32_t, opus::get_warp_size()>(raw_groups);

    const int32_t nudge      = (num_batches > 0) ? ((num_xcd - raw_groups % num_xcd) % num_xcd) : 0;
    const int32_t nudge_base = (num_batches > 0) ? (nudge / num_batches) : 0;
    const int32_t nudge_rem  = (num_batches > 0) ? (nudge % num_batches) : 0;
    for(int32_t b = lane_idx; b < num_batches; b += opus::get_warp_size())
    {
        const int32_t nb   = split_blocks_of(b);
        const int32_t want = max(1, p_lds_frags[b] + nudge_base + ((b < nudge_rem) ? 1 : 0));
        const int32_t per  = max(1, integer_divide_ceil(nb, want));
        p_lds_frags[b]     = max(1, integer_divide_ceil(nb, per));
    }

    __syncthreads();

    // Group prefix (group -> batch / fragment index) and reduce-slot prefix. The latter is the
    // canonical batch-major order, which is what makes reduce_indptr come out monotone with every
    // fragment agreeing without talking to the others, and its total is the tail value.
    const int32_t total_groups =
        min(mla_v12_warp_exclusive_scan(
                p_lds_cum_frags, num_batches, [&](const int32_t b) { return p_lds_frags[b]; }),
            max_groups);
    const int32_t total_splits =
        mla_v12_warp_exclusive_scan(p_lds_cum_splits, num_batches, [&](const int32_t b) {
            const int32_t fb = p_lds_frags[b];
            return (fb > 1) ? (fb * qo_tiles) : 0;
        });

    for(int32_t b = lane_idx; b < num_batches; b += opus::get_warp_size())
    {
        const int32_t g0 = p_lds_cum_frags[b];
        const int32_t g1 = min(g0 + p_lds_frags[b], max_groups);
        for(int32_t g = g0; g < g1; ++g)
        {
            p_lds_group_batch[g] = b;
        }
    }

    // works this lane owns: ceil((total_groups - r) / num_xcd) groups, qo_tiles works each
    if(lane_idx < num_xcd)
    {
        const int32_t g =
            (total_groups > lane_idx) ? integer_divide_ceil(total_groups - lane_idx, num_xcd) : 0;
        p_lds_lane_works[lane_idx] = g * qo_tiles;
    }

    // reduce_indptr past the last qo tile. The emission below only writes [1, tot_qo_tiles], so
    // this does not race with it.
    const int32_t tot_qo_tiles = num_batches * qo_tiles;
    for(int32_t i = tot_qo_tiles + 1 + lane_idx; i < params.reduce_indptr_size;
        i += opus::get_warp_size())
    {
        params.p_reduce_indptr[i] = total_splits;
    }

    __syncthreads();

    // j0[r][k]: first of lane r's works that row k emits, spreading w_r works over `rows` rows.
    for(int32_t r = 0; r < num_xcd; ++r)
    {
        const int32_t wr = p_lds_lane_works[r];
        for(int32_t k = lane_idx; k <= rows; k += opus::get_warp_size())
        {
            p_lds_j0[r * (rows + 1) + k] = integer_divide_ceil(k * wr, rows);
        }
    }

    __syncthreads();

    // Works emitted by the workgroups before wg -- work_indptr, and the offset the emission adds
    // its lane-local work index to. Workgroups past row `rows` (only reachable when num_xcd does
    // not divide num_cu) get nothing. The extra entry at num_cu holds the total.
    mla_v12_warp_exclusive_scan(p_lds_wb, num_cu + 1, [&](const int32_t wg) {
        const int32_t r   = wg % num_xcd;
        const int32_t k   = wg / num_xcd;
        const int32_t* j0 = p_lds_j0 + r * (rows + 1);
        return ((wg < num_cu) && (k < rows)) ? (j0[k + 1] - j0[k]) : 0;
    });
    if(lane_idx == 0)
    {
        params.p_reduce_indptr[0] = 0;
        params.p_work_metadata_ptrs[0] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.p_work_indptr));
        params.p_work_metadata_ptrs[1] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p_work_info_set));
    }

    __syncthreads();

    // work_indptr[wg] is exactly the prefix above; its last entry is the total work count.
    for(int32_t wg = lane_idx; wg <= num_cu; wg += opus::get_warp_size())
    {
        params.p_work_indptr[wg] = p_lds_wb[wg];
    }

    // One lane per (batch, kv fragment) group; each walks that group's qo tiles.
    for(int32_t g = lane_idx; g < total_groups; g += opus::get_warp_size())
    {
        const int32_t r    = g % num_xcd;
        const int32_t m    = g / num_xcd;
        const int32_t wr   = p_lds_lane_works[r];
        const int32_t b    = p_lds_group_batch[g];
        const int32_t fb   = p_lds_frags[b];
        const int32_t frag = g - p_lds_cum_frags[b];

        // same slicing as the fragment loop above, and the last fragment closes out the blocks
        // past the trimmed extent
        const int32_t nb     = blocks_of(b);
        const int32_t per    = integer_divide_ceil(split_blocks_of(b), fb);
        const int32_t bstart = frag * per;
        const int32_t bend   = (frag == fb - 1) ? nb : opus::min(bstart + per, nb);

        const int32_t kv_begin      = kv_begin_of(b);
        const int32_t kv_end        = kv_begin + kv_len_of(b);
        const int32_t qo_begin      = qo_state.get_begin(b);
        const int32_t qo_limit      = qo_state.get_end(b);
        const int32_t splits_before = p_lds_cum_splits[b];
        const int32_t* p_j0         = p_lds_j0 + r * (rows + 1);

        for(int32_t tile = 0; tile < qo_tiles; ++tile)
        {
            // lane-local work index -> row -> work slot
            const int32_t j        = m * qo_tiles + tile;
            const int32_t k        = (j * rows) / wr;
            const int32_t work_idx = p_lds_wb[k * num_xcd + r] + j - p_j0[k];

            const int32_t gti = b * qo_tiles + tile;
            const int32_t r0  = splits_before + ((fb > 1) ? (tile * fb) : 0);
            const int32_t p0  = r0 * qo_tile_size;

            MlaWorkInfo work_info{};
            work_info.batch_idx = b;
            work_info.qo_start  = qo_begin + tile * qo_tile_size;
            work_info.qo_end    = opus::min(work_info.qo_start + qo_tile_size, qo_limit);
            work_info.kv_start  = kv_begin + bstart * kv_gran;
            if(page_size == 1)
            {
                int32_t batch_tail = params.is_cp_round_robin ? 0 : (qo_tiles - 1 - tile);
                batch_tail         = params.is_causal ? opus::max(batch_tail, 0) : 0;
                work_info.kv_end   = opus::min(kv_begin + bend * kv_gran, kv_end - batch_tail);
                if(frag == fb - 1)
                {
                    work_info.kv_end = opus::min(kv_end - batch_tail, kv_end);
                }
                work_info.kv_offset = kv_end - work_info.kv_end;
            }
            else
            {
                work_info.kv_end    = opus::min(kv_begin + bend * kv_gran, kv_end);
                work_info.kv_offset = (kv_end - work_info.kv_end == 0)
                                          ? 0
                                          : ((kv_end - work_info.kv_end - 1) * page_size +
                                             params.p_kv_last_page_lens[b]);
            }

            if(fb > 1)
            {
                work_info.partial_qo_loc               = p0 + frag * qo_tile_size;
                params.p_reduce_partial_map[r0 + frag] = p0 + frag * qo_tile_size;
                // the whole (batch, tile) is described by its first fragment, so only that one
                // writes the per-tile entries -- the others would store the same values
                if(frag == 0)
                {
                    params.p_reduce_indptr[gti + 1]        = r0 + fb;
                    params.p_reduce_final_map[gti * 2]     = work_info.qo_start;
                    params.p_reduce_final_map[gti * 2 + 1] = work_info.qo_end;
                }
            }
            else
            {
                work_info.partial_qo_loc        = -1;
                params.p_reduce_indptr[gti + 1] = r0;
            }

            p_work_info_set[work_idx] = work_info;
        }
    }
}

template <int32_t kPackedQoLenPerWg, bool kQoSplits, int32_t kUniSeqlenQo, bool kIsSparse>
void dispatch_mla_metadata_v1_2_device(const MlaMetadataV1KernelParameter& params,
                                       const hipStream_t stream,
                                       const int32_t max_seqlen_qo,
                                       const int32_t warp_size,
                                       const int32_t lds_size)
{
    const dim3 grid = dim3(1, 1, 1);

    using DummyTraits =
        MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, true, kIsSparse>;
    const bool is_unique              = QoState<DummyTraits>::is_unique();
    const int32_t lds_bytes_per_batch = sizeof(int32_t) * (is_unique ? 1 : 2);
    const int32_t max_qo_tiles =
        kQoSplits ? (integer_divide_ceil(max_seqlen_qo, kPackedQoLenPerWg)) : 1;
    const int32_t max_lds_batch_size = lds_size / lds_bytes_per_batch;

    const char* parallel_env   = std::getenv("AITER_MLA_META_USE_PARALLEL");
    const bool parallel_wanted = (parallel_env == nullptr) || (std::atoi(parallel_env) != 0);
    const bool use_parallel = parallel_wanted && (max_seqlen_qo == 1) && !kQoSplits && !kIsSparse &&
                              (params.page_size == 1) && (params.qk_batch_ratio == 1);
    const int32_t qo_bytes =
        is_unique ? 0 : static_cast<int32_t>(sizeof(int32_t)) * params.num_batches;
    const int32_t kv_bytes   = static_cast<int32_t>(sizeof(int32_t)) * params.num_batches;
    const int32_t fill_block = warp_size * MLA_V12_FILL_WARPS;

    // Largest chunk whose scratch fits once `reserved` is spoken for: 32 B of
    // scalars plus 20 B per batch in the chunk. Asking this rather than fixing
    // the chunk and testing whether it fits is what keeps one build usable on
    // both cards -- 4096 batches need 81,952 B, which gfx950 has and gfx942,
    // with 64 KiB, does not. A fixed chunk would leave MI300 on the serial
    // fallback at exactly the batch counts the chunking was written for.
    // opus::min is OPUS_D and this is host code, hence the ternaries.
    // Deliberately not capped by num_batches: a short batch list still wants the
    // pinned instantiation, which is what ran before the chunk became a
    // parameter at all. Capping here would push every decode-sized call onto the
    // runtime path and cost it the folding.
    // Lowering the ceiling forces the runtime-chunk instantiation. On a card
    // whose LDS fits the full chunk the dispatch always picks the folded one, so
    // without this hook the runtime path -- the path gfx942 takes in production
    // -- is unreachable from any gfx950 test.
    int32_t chunk_ceiling = MLA_V12_PARALLEL_BATCH_CHUNK;
    if(const char* chunk_env = std::getenv("AITER_MLA_META_BATCH_CHUNK"))
    {
        const int32_t want = std::atoi(chunk_env);
        if((want > 0) && (want < chunk_ceiling))
        {
            chunk_ceiling = want;
        }
    }

    auto chunk_that_fits = [&](const int32_t reserved) -> int32_t {
        const int32_t room = lds_size - reserved - kMlaV12ScratchScalarBytes;
        if(room < kMlaV12ScratchBytesPerBatch)
        {
            return 0;
        }
        const int32_t chunk = room / kMlaV12ScratchBytesPerBatch;
        return (chunk > chunk_ceiling) ? chunk_ceiling : chunk;
    };
    // A chunk below the floor spends more on the three barriers bracketing each
    // pass than the pass saves, so the serial planner is the better answer.
    const int32_t chunk_with_kv = chunk_that_fits(qo_bytes + kv_bytes);
    const int32_t chunk_no_kv   = chunk_that_fits(qo_bytes);

    // The XCD planner keeps its whole plan in LDS on top of the per-batch info: three per-batch
    // arrays, the group -> batch map, and the per-lane / per-(lane, row) / per-workgroup tables.
    // It is the only path that reads these, so nothing else has to reserve for them.
    const int32_t xcd_rows = (params.num_xcd > 0) ? (params.num_cu / params.num_xcd) : 0;
    const int32_t xcd_bytes =
        static_cast<int32_t>(sizeof(int32_t)) *
        (3 * params.num_batches +                                        // frags + both prefixes
         (params.num_splits + 2 * params.num_batches + params.num_xcd) + // group -> batch
         params.num_xcd * (xcd_rows + 2) +                               // j0 table + lane works
         (params.num_cu + 1));                                           // work prefix
    if(params.xcd_lane_works && kQoSplits && !kIsSparse && (params.qk_batch_ratio == 1) &&
       (params.num_xcd > 1) && (params.num_cu >= params.num_xcd) &&
       (qo_bytes + kv_bytes + xcd_bytes <= lds_size))
    {
        using Traits =
            MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, true, kIsSparse>;
        if(QoState<Traits>::is_unique())
        {
            kn_get_mla_metadata_v1_2_xcd<Traits><<<grid, warp_size, lds_size, stream>>>(params);
            return;
        }
    }

    // params arrives by const reference and the kernel takes it by value, so the
    // chunk rides in on a copy rather than widening the caller's contract.
    if(use_parallel && (chunk_with_kv >= MLA_V12_PARALLEL_BATCH_CHUNK_MIN))
    {
        MlaMetadataV1KernelParameter chunked = params;
        chunked.batch_chunk                  = chunk_with_kv;
        using Traits =
            MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, true, kIsSparse>;
        if(chunk_with_kv == MLA_V12_PARALLEL_BATCH_CHUNK)
        {
            kn_get_mla_metadata_v1_2_parallel<Traits, MLA_V12_PARALLEL_BATCH_CHUNK>
                <<<grid, fill_block, lds_size, stream>>>(chunked);
        }
        else
        {
            kn_get_mla_metadata_v1_2_parallel<Traits>
                <<<grid, fill_block, lds_size, stream>>>(chunked);
        }
    }
    else if(use_parallel && (chunk_no_kv >= MLA_V12_PARALLEL_BATCH_CHUNK_MIN))
    {
        MlaMetadataV1KernelParameter chunked = params;
        chunked.batch_chunk                  = chunk_no_kv;
        using Traits =
            MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, false, kIsSparse>;
        if(chunk_no_kv == MLA_V12_PARALLEL_BATCH_CHUNK)
        {
            kn_get_mla_metadata_v1_2_parallel<Traits, MLA_V12_PARALLEL_BATCH_CHUNK>
                <<<grid, fill_block, lds_size, stream>>>(chunked);
        }
        else
        {
            kn_get_mla_metadata_v1_2_parallel<Traits>
                <<<grid, fill_block, lds_size, stream>>>(chunked);
        }
    }
    else if(params.num_batches <= max_lds_batch_size)
    {
        using Traits =
            MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, true, kIsSparse>;
        kn_get_mla_metadata_v1_2<Traits><<<grid, warp_size, lds_size, stream>>>(params);
    }
    else
    {
        using Traits =
            MlaMetadataV12Traits<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, false, kIsSparse>;
        kn_get_mla_metadata_v1_2<Traits><<<grid, warp_size, lds_size, stream>>>(params);
    }
}

void get_mla_metadata_v1_2_device(const aiter_tensor_t& seqlens_qo_indptr, // [batch size + 1]
                                  const aiter_tensor_t& seqlens_kv_indptr, // [batch size + 1]
                                  const aiter_tensor_t& kv_last_page_lens, // [batch size]
                                  const int32_t num_heads_per_head_k,
                                  const int32_t num_heads_k,
                                  const bool is_causal,
                                  const int32_t page_size,
                                  const int32_t kv_granularity,
                                  const int32_t max_seqlen_qo,
                                  const int32_t ori_uni_seqlen_qo,
                                  const int32_t topk,
                                  const int32_t max_split_per_batch,
                                  const AiterDtype q_dtype,
                                  const AiterDtype kv_dtype,
                                  const AiterDtype q_rope_dtype,
                                  const AiterDtype kv_rope_dtype,
                                  const bool is_cp_round_robin,
                                  const MlaVersion mla_version,
                                  aiter_tensor_t& work_metadata_ptrs,
                                  aiter_tensor_t& work_info_set,
                                  aiter_tensor_t& work_indptr,
                                  aiter_tensor_t& reduce_indptr,
                                  aiter_tensor_t& reduce_final_map,
                                  aiter_tensor_t& reduce_partial_map)
{
    const hipStream_t stream = aiter::getCurrentHIPStream();

    hipDevice_t dev;
    hipDeviceProp_t dev_prop;
    hipGetDevice(&dev);
    hipGetDeviceProperties(&dev_prop, dev);

    const bool is_sparse = (topk >= 0);

    int32_t num_batches     = seqlens_kv_indptr.size(0) - 1;
    int32_t num_heads       = num_heads_k * num_heads_per_head_k;
    int32_t qk_batch_ratio  = 1;
    int32_t qk_seqlen_ratio = 1;
    int32_t uni_seqlen_qo   = ori_uni_seqlen_qo;

    auto arch_id = get_gpu_arch();

    const bool enable_experimental = std::getenv("AITER_ENABLE_EXPERIMENTAL") != nullptr &&
                                     std::atoi(std::getenv("AITER_ENABLE_EXPERIMENTAL")) != 0;

    const int32_t cluster_multiplier = mla_metadata_cluster_multiplier(arch_id,
                                                                       enable_experimental,
                                                                       num_heads,
                                                                       max_seqlen_qo,
                                                                       mla_version,
                                                                       q_dtype,
                                                                       q_rope_dtype,
                                                                       kv_dtype,
                                                                       kv_rope_dtype);
    const int32_t num_clusters = (dev_prop.multiProcessorCount * cluster_multiplier) / num_heads_k;

    const bool flydsl_ps1 = std::getenv("AITER_MLA_DECODE_PS1_FLYDSL") != nullptr &&
                            std::atoi(std::getenv("AITER_MLA_DECODE_PS1_FLYDSL")) != 0;

    const MlaDecodeHeadPlan head_plan = mla_decode_head_plan_v1_2(
        arch_id, num_heads, max_seqlen_qo, q_dtype, kv_dtype, page_size,
        {enable_experimental, flydsl_ps1});
    const bool natively_supported = head_plan.natively_supported;

    qk_batch_ratio = head_plan.qk_batch_ratio;
    num_heads      = head_plan.kernel_num_heads;
    num_batches *= qk_batch_ratio;

    AITER_CHECK(
        head_plan.plan != MlaHeadPlan::Unsupported,
        __func__,
        ": only supports #heads in [16, 64, 128], or (#head, uni_seqlen_qo) = (16*N, 1) where "
        "N is in [2, 8), or (#head, max_seqlen_qo) = (8, 4) where q and kv are fp8, "
        "or q and kv are bf16 on gfx950");

    int32_t num_splits = max_split_per_batch < 0
                             ? num_clusters
                             : min(num_clusters, max_split_per_batch * num_batches);

    // auto mode: device derives the split count; num_splits above only caps it
    const bool auto_split = (max_split_per_batch < 0);

    MlaMetadataV1KernelParameter params = {};
    params.p_work_metadata_ptrs         = static_cast<uint64_t*>(work_metadata_ptrs.data_ptr());
    params.p_work_indptr                = static_cast<int32_t*>(work_indptr.data_ptr());
    params.p_work_info_set_raw          = static_cast<int32_t*>(work_info_set.data_ptr());
    params.p_reduce_indptr              = static_cast<int32_t*>(reduce_indptr.data_ptr());
    params.p_reduce_final_map           = static_cast<int32_t*>(reduce_final_map.data_ptr());
    params.p_reduce_partial_map         = static_cast<int32_t*>(reduce_partial_map.data_ptr());
    params.p_seqlens_qo_indptr          = static_cast<int32_t*>(seqlens_qo_indptr.data_ptr());
    params.p_seqlens_kv_indptr          = static_cast<int32_t*>(seqlens_kv_indptr.data_ptr());
    params.p_kv_last_page_lens          = static_cast<int32_t*>(kv_last_page_lens.data_ptr());
    params.num_batches                  = num_batches;
    params.num_heads                    = num_heads;
    params.num_cu                       = num_clusters;
    params.num_splits                   = num_splits;
    params.auto_split                   = auto_split;
    params.reduce_indptr_size           = reduce_indptr.size(0);
    params.page_size                    = page_size;
    params.kv_granularity               = kv_granularity;
    params.kv_granularity_log2          = __builtin_ctz(kv_granularity);
    params.uni_seqlen_qo                = uni_seqlen_qo;
    params.ori_seqlen_qo                = ori_uni_seqlen_qo;
    params.is_causal                    = is_causal;
    params.is_cp_round_robin            = is_cp_round_robin;
    params.topk                         = (topk < 0) ? topk : (topk + page_size - 1) / page_size;
    params.qk_batch_ratio               = qk_batch_ratio;
    params.fixed_over_head_num_blocks   = max(1, (16 + page_size - 1) / page_size);
    // AITER_MLA_META_WHOLE_ROWS=0 makes the parallel planner scan whole-row plans too.
    const char* whole_rows_env = std::getenv("AITER_MLA_META_WHOLE_ROWS");
    params.whole_rows = (whole_rows_env == nullptr) || (std::atoi(whole_rows_env) != 0);
    params.tail_done_threshold          = max_seqlen_qo;

    params.num_xcd = (arch_id == "gfx950") ? 8 : 1;

    const int32_t kPackedQoLenPerWg = head_plan.packed_qo_len_per_wg;

    const int32_t xcd_rows_per_lane = (params.num_xcd > 0) ? (num_clusters / params.num_xcd) : 0;
    const bool xcd_multi_tile       = (num_heads * 2 > kPackedQoLenPerWg) && (max_seqlen_qo > 1) &&
                                (xcd_rows_per_lane > 0) &&
                                ((xcd_rows_per_lane % max_seqlen_qo) == 0);
    params.xcd_lane_works =
        natively_supported && xcd_multi_tile && (topk < 0) && (params.num_xcd > 1);

    // launch kernel
    MLA_METADATA_DISPATCHER(
        max_seqlen_qo * num_heads_per_head_k,
        kPackedQoLenPerWg,
        params.uni_seqlen_qo,
        topk,
        dispatch_mla_metadata_v1_2_device<kPackedQoLenPerWg, kQoSplits, kUniSeqlenQo, kIsSparse>(
            params,
            stream,
            max_seqlen_qo,
            dev_prop.warpSize,
            dev_prop.maxSharedMemoryPerMultiProcessor));
}
