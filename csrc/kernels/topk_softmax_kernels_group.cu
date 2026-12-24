// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
/*
 * @Script: topk_softmax_kernels_group.cu
 * @Author: valarLip
 * @Email: lingpeng.jin@amd.com
 * @Create At: 2025-03-01 12:16:14
 * @Last Modified By: valarLip
 * @Last Modified At: 2025-09-15 15:08:25
 * @Description: This is description.
 */

// This translation unit is torch-free: define AITER_NO_TORCH_TYPES before any
// aiter header so aiter_opus_plus.h does not pull in the c10 half/bfloat16
// headers. The kernels use aiter::hip2opus + the _rmTorch dispatch macros, never
// the t2opus<c10::*> specializations, so nothing here needs torch/ATen/c10.
#define AITER_NO_TORCH_TYPES
#include "aiter_dispatch.h"
#include "aiter_hip_common.h"
#include "aiter_opus_plus.h"
#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "hip_reduce.h"
#include "moe_op.h"
#include "topk_pad_rows.h"
#include "warp_sort.h"
#include <cfloat>
#include <climits>
#include <cstdint>
#include <hip/hip_runtime.h>

#ifndef AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE
#define AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE 0
#endif

// rocm 6.4.1 has compiler problem that can't generate proper dependency for ds_permute
#ifndef AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE_USE_INLINE_ASM
#define AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE_USE_INLINE_ASM 1
#endif

// Minimum topk for the register-resident path. Tunable so the crossover can be
// re-measured per arch rather than guessed.
#ifndef AITER_TOPK_REG_MIN_TOPK
#define AITER_TOPK_REG_MIN_TOPK 4
#endif

// EPL = ceil(num_experts / wave size). Instantiating 1..32 dominates
// module_moe_asm device codegen; keep the shapes this path is meant to hit,
// fall back to LDS for the rest. Both lists are instantiated for every target,
// so the wave32 one reuses wave64 instantiations only: E=384, 768 and 896 would
// need 12, 24 and 28 of their own. Only biased_grouped_topk rows without a
// group filter (topk_grp == num_expert_group), BF16 logits, a BF16 or FP32
// bias, a pitch of whole quads and topk <= 17 at E=768 and 896 take
// topk_reg_mw_kernel, on gfx1250 only; the rest, grouped_topk among them, take
// LDS at wave32, except that BF16 logits with an FP32 bias have no LDS path and
// fail its mixed-dtype check, as on main. Wave32 builds
// leave the EPLs only wave64 launches empty. Override by defining
// AITER_TOPK_REG_LAUNCH_EPLS (wave64) or AITER_TOPK_REG_LAUNCH_EPLS_W32
// (wave32) before include.
#ifndef AITER_TOPK_REG_LAUNCH_EPLS
#define AITER_TOPK_REG_LAUNCH_EPLS(X) \
    X(2)  /* E=128 */                 \
    X(3)  /* E=192 */                 \
    X(4)  /* E=256 */                 \
    X(6)  /* E=384 */                 \
    X(8)  /* E=512 */                 \
    X(14) /* E=896 */                 \
    X(16) /* E=1024 */                \
    X(32) /* E=2048 */
#endif
#ifndef AITER_TOPK_REG_LAUNCH_EPLS_W32
#define AITER_TOPK_REG_LAUNCH_EPLS_W32(X) \
    X(4)  /* E=128 */                     \
    X(6)  /* E=192 */                     \
    X(8)  /* E=256 */                     \
    X(16) /* E=512 */                     \
    X(32) /* E=1024 */
#endif

#ifndef C_LOG2E
#define C_LOG2E 1.44269504088896340736 // log2(e)
#endif

namespace aiter {
namespace impl {
// use this type for argsort
template <typename KType, typename VType>
struct kvpair_t
{
    KType key;
    VType value;
};

using topk_score_t = kvpair_t<int, float>;
} // namespace impl

// template <typename T, typename F, int wave_size_ = 64>
// __device__ constexpr T wave_reduce(T local, F reduce_f, opus::number<wave_size_> = {})
// {
//     constexpr int reduce_stage = []() {
//         if constexpr(wave_size_ == 2)
//             return 1;
//         else if constexpr(wave_size_ == 4)
//             return 2;
//         else if constexpr(wave_size_ == 8)
//             return 3;
//         else if constexpr(wave_size_ == 16)
//             return 4;
//         else if constexpr(wave_size_ == 32)
//             return 5;
//         else if constexpr(wave_size_ == 64)
//             return 6;
//         else
//             return 0;
//     }();
//     T v_local = local;
// #pragma unroll
//     for(int i_stage = 0; i_stage < reduce_stage; i_stage++)
//     {
//         int src_lane = __lane_id() ^ (1 << i_stage);
//         int32_t v_remote_tmp =
//             __builtin_amdgcn_ds_bpermute(src_lane << 2, __builtin_bit_cast(int32_t, v_local));
//         T v_remote = __builtin_bit_cast(T, v_remote_tmp);
//         v_local    = reduce_f(v_local, v_remote);
//     }
//     return v_local;
// }

// every thread hold one value, with pivot (topk value)
// need to find the first topk value that is >= pivot
// e.g.
// value   : [7, 5, 3, 5, 7]
// lane id : [0, 1, 2, 3, 4]
//
// topk = 3 => pivot = 5
// => (out)
// value(out) : [7, 7, 5]
// index(out) : [0, 4, 1]
//
// we need cumsum result
//
// cumsum  : [1, 3, 4, 2, 2] => this is the return value per lane
// lane id : [0, 1, 2, 3, 4]
//
// here cumsum is the index into LDS, with condition (v >= pivot && cumsum <= topk)
// mask    : [1, 1, 0, 0, 1] (of above condition per lane)
// position: [0, 2, x, x, 1] => this is cumsum-1
//
template <typename T, int lanegroup_size_ = WARP_SIZE>
__device__ constexpr int
cumsum_topk_with_pivot(const T& v, const T& pivot, opus::number<lanegroup_size_> = {})
{
    // lanegroup_size_ must be power of 2!

    // fisrt count larger than pivot
    int cnt_ = v > pivot ? 1 : 0;
    warp_cumsum(cnt_, opus::number<lanegroup_size_>{});
    int total_ = __builtin_amdgcn_readlane(cnt_, lanegroup_size_ - 1);

    // 2nd count equal to pivot
    int cnt_2_ = v == pivot ? 1 : 0;
    warp_cumsum(cnt_2_, opus::number<lanegroup_size_>{});
    return v == pivot ? (total_ + cnt_2_) : cnt_;
}

// make sure local_max is local_value, local_max_2 is -INF
template <typename T, int wave_size_ = WARP_SIZE>
__device__ constexpr void
wave_reduce_max2(T& local_max, T& local_max_2, opus::number<wave_size_> = {})
{
    constexpr int reduce_stage = []() {
        if constexpr(wave_size_ == 2)
            return 1;
        else if constexpr(wave_size_ == 4)
            return 2;
        else if constexpr(wave_size_ == 8)
            return 3;
        else if constexpr(wave_size_ == 16)
            return 4;
        else if constexpr(wave_size_ == 32)
            return 5;
        else if constexpr(wave_size_ == 64)
            return 6;
        else
            return 0;
    }();
    // T v_local = local_max;
#pragma unroll
    for(int i_stage = 0; i_stage < reduce_stage; i_stage++)
    {
        int src_lane = __lane_id() ^ (1 << i_stage);
        int32_t remote_max_ =
            __builtin_amdgcn_ds_bpermute(src_lane << 2, __builtin_bit_cast(int32_t, local_max));
        T remote_max = __builtin_bit_cast(T, remote_max_);
        if(remote_max > local_max)
        {
            local_max_2 = local_max;
            local_max   = remote_max;
        }
        else if(remote_max > local_max_2)
        {
            local_max_2 = remote_max;
        }
    }
}

template <typename T, typename I, int wave_size_ = WARP_SIZE>
__device__ constexpr void wave_reduce_argmax2(
    T& local_max, I& idx, T& local_max_2, I& idx_2, opus::number<wave_size_> = {})
{
    constexpr int reduce_stage = []() {
        if constexpr(wave_size_ == 2)
            return 1;
        else if constexpr(wave_size_ == 4)
            return 2;
        else if constexpr(wave_size_ == 8)
            return 3;
        else if constexpr(wave_size_ == 16)
            return 4;
        else if constexpr(wave_size_ == 32)
            return 5;
        else if constexpr(wave_size_ == 64)
            return 6;
        else
            return 0;
    }();
    // T v_local = local_max;
#pragma unroll
    for(int i_stage = 0; i_stage < reduce_stage; i_stage++)
    {
        int src_lane = __lane_id() ^ (1 << i_stage);
        int32_t remote_max_ =
            __builtin_amdgcn_ds_bpermute(src_lane << 2, __builtin_bit_cast(int32_t, local_max));
        T remote_max = __builtin_bit_cast(T, remote_max_);
        if(remote_max > local_max)
        {
            idx_2       = idx;
            local_max_2 = local_max;
            idx         = src_lane;
            local_max   = remote_max;
        }
        else if(remote_max > local_max_2)
        {
            local_max_2 = remote_max;
            idx_2       = src_lane;
        }
    }
}

__inline__ __device__ void warpReduceMax(float& val_o, int& idx)
{
    using kvp = aiter::KeyValuePair<int, float>;
    kvp thread_kvp;
    thread_kvp.key       = idx;
    thread_kvp.value     = val_o;
    auto arg_max = [](kvp a, kvp b) { return a.value > b.value ? a : b; };
    const kvp result_kvp = wave_reduce<kvp, decltype(arg_max), WARP_SIZE, false>(thread_kvp, arg_max);
    val_o = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, result_kvp.value), WARP_SIZE - 1));
    idx = __builtin_bit_cast(int, __builtin_amdgcn_readlane(result_kvp.key, WARP_SIZE - 1));
    // static_assert(64 == WARP_SIZE, "WARP_SIZE == 64");
    // constexpr int lane_steps  = 6;
    // constexpr int row_mask    = 0xf;
    // constexpr int bank_mask   = 0xf;
    // constexpr bool bound_ctrl = true;
    // float val                 = val_o;

    // constexpr auto get_dpp_i = [&](auto i_step) {
    //     if constexpr(i_step.value == 0)
    //         return 0xb1; // quad_perm:[1,0,3,2]
    //     if constexpr(i_step.value == 1)
    //         return 0x4e; // quad_perm:[2,3,0,1]
    //     if constexpr(i_step.value == 2)
    //         return 0x114; // row_shr:4
    //     if constexpr(i_step.value == 3)
    //         return 0x118; // row_shr:8
    //     if constexpr(i_step.value == 4)
    //         return 0x142; // row_bcast:15
    //     if constexpr(i_step.value == 5)
    //         return 0x143; // row_bcast:31
    //     else
    //         return 0xffff; // return a value to let compile crash
    // };
    // opus::static_for<lane_steps>([&](auto i_step) {
    //     constexpr int dpp_i = get_dpp_i(i_step);

    //     float remote_val = __builtin_bit_cast(
    //         float,
    //         __builtin_amdgcn_mov_dpp(
    //             __builtin_bit_cast(int, val), dpp_i, row_mask, bank_mask, bound_ctrl));
    //     int remote_idx = __builtin_bit_cast(
    //         int,
    //         __builtin_amdgcn_mov_dpp(
    //             __builtin_bit_cast(int, idx), dpp_i, row_mask, bank_mask, bound_ctrl));

    //     idx = val > remote_val ? idx : remote_idx;
    //     val = val > remote_val ? val : remote_val;
    // });
    // val_o = __builtin_bit_cast(
    //     float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, val), WARP_SIZE - 1));
    // idx = __builtin_amdgcn_readlane(idx, WARP_SIZE - 1);

    // val = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, val), 63));
    // if (val==val_o)
    // {
    //     unsigned long long active_mask = __builtin_amdgcn_read_exec();
    //     int first_lane;
    //     asm volatile("s_ff1_i32_b64 %0, %1\n" : "=s"(first_lane) : "s"(active_mask));
    //     if(threadIdx.x == first_lane)
    //     {
    //         int tmp = __builtin_amdgcn_readlane(idx, first_lane);
    //         asm volatile("v_writelane_b32 %0, %1, 63\n" : "=v"(idx) : "s"(tmp));
    //     }
    // }
    // val_o = val;
    // idx = __builtin_amdgcn_readlane(idx, 63);

    // #pragma unroll
    //         for(int i = 0; i < 6; i++)
    //         {
    //             int offset = 1 << i;
    //             float tmp_val = __shfl_down(val, offset);
    //             int tmp_idx = __shfl_down(idx, offset);
    //             if (tmp_val > val)
    //             {
    //                 val = tmp_val;
    //                 idx = tmp_idx;
    //             }
    //         }
}

// Compact form of the legacy wave64 DPP tie-priority table.
constexpr int kLegacyTopKLocalBits      = 5;
constexpr int kTopKRegMaxExpertsPerLane = 1 << kLegacyTopKLocalBits;
// Candidates the register path stages before its fallback: one slot per lane
// on wave64, two on wave32. At topk 16, one per lane on wave32 would overflow
// on some random rows (E = 512 and 1024), and each such row takes the much
// slower fallback below.
constexpr int kTopKRegCandCap = 64;

// Wave64 rank; its low five bits are the wave32 rank (permlanex16 for row_bcast).
__device__ __forceinline__ int legacy_topk_lane_rank(int lane)
{
    const int low2 = (lane & 3) ^ ((lane & 4) ? 3 : 0);
    const int bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2;
    return ((~lane) & 0x38) | bit2 | low2;
}

// Legacy float4 order: lane + WARP_SIZE * round, then element 0..3.
__device__ __forceinline__ int legacy_topk_tie_rank(int expert_id)
{
    if(expert_id < 0)
        return 0x7fffffff;
    const int vec4_id   = expert_id >> 2;
    const int lane      = vec4_id & (WARP_SIZE - 1);
    const int local_pos = ((vec4_id / WARP_SIZE) << 2) | (expert_id & 3);
    return (legacy_topk_lane_rank(lane) << kLegacyTopKLocalBits) | local_pos;
}

__device__ __forceinline__ bool
topk_candidate_better(float a_score, int a_id, float b_score, int b_id)
{
    if(a_score != b_score)
        return a_score > b_score;
    return legacy_topk_tie_rank(a_id) < legacy_topk_tie_rank(b_id);
}

// warp_rank_desc over kSlots keys per lane: lane L holds slots L + s * WARP_SIZE,
// and rank[s] counts the slots in [0, n) with a larger key.
template <int kSlots>
__device__ __forceinline__ void
warp_rank_desc_slots(const uint64_t (&key)[kSlots], int (&rank)[kSlots], int n)
{
#pragma unroll
    for(int s = 0; s < kSlots; ++s)
        rank[s] = 0;
    // n is wave-uniform; most rows fit in the first slot row.
    if(n <= WARP_SIZE)
    {
        rank[0] = warp_rank_desc(key[0], n);
        return;
    }
#pragma unroll
    for(int t = 0; t < kSlots; ++t)
    {
        const uint32_t hi = uint32_t(key[t] >> 32), lo = uint32_t(key[t]);
        const int cnt = min(n - t * WARP_SIZE, WARP_SIZE);
#pragma unroll 8
        for(int j = 0; j < cnt; ++j)
        {
            const uint64_t other = (uint64_t(uint32_t(__builtin_amdgcn_readlane(hi, j))) << 32) |
                                   uint32_t(__builtin_amdgcn_readlane(lo, j));
#pragma unroll
            for(int s = 0; s < kSlots; ++s)
                rank[s] += other > key[s] ? 1 : 0;
        }
    }
}

// warp_rank_desc over lanes [0, N); lanes past n_cand hold key 0 and never outrank.
template <int N>
__device__ __forceinline__ int warp_rank_desc_upto(uint64_t key)
{
    const uint32_t hi = uint32_t(key >> 32), lo = uint32_t(key);
    int rank = 0;
#pragma unroll
    for(int j = 0; j < N; ++j)
    {
        const uint64_t other = (uint64_t(uint32_t(__builtin_amdgcn_readlane(hi, j))) << 32) |
                               uint32_t(__builtin_amdgcn_readlane(lo, j));
        rank += other > key ? 1 : 0;
    }
    return rank;
}

// w[0] + w[1] + ... + w[N - 1] over lanes, left to right; unused lanes must hold +0.0f.
template <int N>
__device__ __forceinline__ float lane_serial_sum(float w)
{
    float total = 0.0f;
#pragma unroll
    for(int i = 0; i < N; ++i)
        total +=
            __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, w), i));
    return total;
}

// The caller admits this helper only when finite-only compaction found
// between topk and kTopKRegCandCap candidates; lane L holds slots
// L + s * WARP_SIZE.
template <bool UNROLLED>
__device__ __forceinline__ void emit_legacy_ordered_topk(float* cand_val,
                                                         int* cand_idx,
                                                         const float* sig_scores,
                                                         float* topk_weights,
                                                         int* topk_ids,
                                                         int n_cand,
                                                         int topk,
                                                         float routed_scaling_factor,
                                                         bool need_renorm)
{
    constexpr int kSlots = kTopKRegCandCap / WARP_SIZE;
    const int lane       = threadIdx.x;
    // A larger key is further ahead: the score, then the lower legacy tie rank.
    // Every lane reads its candidates before the slots are reused in order.
    if constexpr(kSlots == 1)
    {
        const bool live    = lane < n_cand;
        const int ci       = live ? cand_idx[lane] : -1;
        const uint64_t key = live ? (uint64_t(float_order_key(cand_val[lane])) << 32) |
                                        uint32_t(~legacy_topk_tie_rank(ci))
                                  : 0;
        const int rank     = UNROLLED && n_cand <= 8    ? warp_rank_desc_upto<8>(key)
                             : UNROLLED && n_cand <= 16 ? warp_rank_desc_upto<16>(key)
                                                        : warp_rank_desc(key, n_cand);
        __builtin_amdgcn_wave_barrier();
        if(live && rank < topk)
        {
            cand_val[rank] = sig_scores[ci];
            cand_idx[rank] = ci;
        }
    }
    else
    {
        int ci[kSlots];
        uint64_t key[kSlots];
#pragma unroll
        for(int s = 0; s < kSlots; ++s)
        {
            const int slot  = lane + s * WARP_SIZE;
            const bool live = slot < n_cand;
            ci[s]           = live ? cand_idx[slot] : -1;
            key[s]          = live ? (uint64_t(float_order_key(cand_val[slot])) << 32) |
                                uint32_t(~legacy_topk_tie_rank(ci[s]))
                                   : 0;
        }
        int rank[kSlots];
        // Not wave32_rank_desc_dpp: that ranks all 32 * kSlots slots, while this
        // stops at n_cand, so the common n_cand <= WARP_SIZE row takes one
        // warp_rank_desc.
        warp_rank_desc_slots(key, rank, n_cand);
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for(int s = 0; s < kSlots; ++s)
        {
            if(ci[s] >= 0 && rank[s] < topk)
            {
                cand_val[rank[s]] = sig_scores[ci[s]];
                cand_idx[rank[s]] = ci[s];
            }
        }
    }
    __builtin_amdgcn_wave_barrier();

    const int out_idx = lane < topk ? cand_idx[lane] : 0;
    float w           = lane < topk ? cand_val[lane] : 0.0f;
    float total       = 0.0f;
    if(need_renorm)
    {
        // Preserve the legacy serial renormalization order.
        if(UNROLLED && topk <= 8)
            total = lane_serial_sum<8>(w);
        else
            for(int i = 0; i < topk; ++i)
                total += __builtin_bit_cast(
                    float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, w), i));
        if(total > 0.0f)
            w *= routed_scaling_factor / total;
        else
            w = 0.0f;
    }
    else
    {
        w *= routed_scaling_factor;
    }
    if(lane < topk)
    {
        topk_weights[lane] = w;
        topk_ids[lane]     = out_idx;
    }
}

__device__ void blockReduceMax(float& val, int& idx)
{
    __shared__ float shared_vals[32];
    __shared__ int shared_idxs[32];

    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    warpReduceMax(val, idx);

    if(lane == 0)
    {
        shared_vals[wid] = val;
        shared_idxs[wid] = idx;
    }
    __syncthreads();

    if(wid == 0)
    {
        val = (lane < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared_vals[lane] : -INFINITY;
        idx = (lane < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared_idxs[lane] : -1;

        warpReduceMax(val, idx);
    }
    __syncthreads();
}

template <typename DTYPE_I,
          typename f32vec,
          int NUM_GRP,
          bool need_renorm,
          bool isBiased,
          bool isSoftmax,
          bool split_input = false>
__global__ void
grouped_topk_kernel(DTYPE_I* __restrict__ gating_output,         // [num_tokens, hidden_size]
                    const DTYPE_I* __restrict__ correction_bias, // [num_expert]
                    float* __restrict__ topk_weights,            // [num_tokens, topk]
                    int* __restrict__ topk_ids,                  // [num_tokens, topk]
                    const size_t stride_gating,
                    const size_t stride_tk,
                    const int num_experts,
                    const int topk,
                    const int topk_group,
                    const int num_tokens,
                    const float routed_scaling_factor,
                    const int* __restrict__ num_valid_rows,
                    const float split_input_scale)
{
    static_assert(NUM_GRP <= WARP_SIZE, "NUM_GRP must be <= WARP_SIZE");
    static constexpr int THREAD_PER_GRP = (WARP_SIZE + NUM_GRP - 1) / NUM_GRP;
    // 256 E, 8->4 group, 32 e/group
    const int experts_per_group = num_experts / NUM_GRP;
    extern __shared__ char shared_mem[];
    const int token_idx = blockIdx.x;
    if(is_pad_row(num_valid_rows, token_idx))
    {
        write_pad_row(topk_weights + token_idx * stride_tk,
                      topk_ids + token_idx * stride_tk,
                      topk,
                      threadIdx.x,
                      blockDim.x);
        return;
    }

    char* ptr     = shared_mem;
    float* scores = reinterpret_cast<float*>(ptr);
    ptr += num_experts * sizeof(float);

    float* group_scores = reinterpret_cast<float*>(ptr);
    ptr += NUM_GRP * sizeof(float);

    float* sig_scores = reinterpret_cast<float*>(ptr);
    if constexpr(isBiased)
        ptr += num_experts * sizeof(float);
    // float* bias = reinterpret_cast<float*>(ptr);
    // ptr += num_experts * sizeof(float);

    // int* topk_indices   = reinterpret_cast<int*>(ptr);
    // ptr += topk * sizeof(int);

    // float* topk_values = reinterpret_cast<float*>(ptr);
    // ptr += topk * sizeof(float);

    // int *topk_indices_f = reinterpret_cast<int *>(ptr);
    // ptr += topk * sizeof(int);

    // float *topk_values_f = reinterpret_cast<float *>(ptr);

    f32vec* scores_vec            = reinterpret_cast<f32vec*>(scores);
    f32vec* sig_vec               = reinterpret_cast<f32vec*>(sig_scores);
    using cktype_i                = typename aiter::hip2opus<DTYPE_I>::type;
    static constexpr int vec_size = opus::vector_traits<f32vec>::size();
    using vec_i                   = opus::vector_t<cktype_i, vec_size>;
    const int num_experts_vec     = num_experts / vec_size;

    if constexpr(!isSoftmax)
    {
        auto const* input_ptr = gating_output + token_idx * stride_gating;
        for(int e = threadIdx.x; e < num_experts_vec; e += blockDim.x)
        {
            vec_i tmp = reinterpret_cast<vec_i const*>(input_ptr)[e];
            vec_i low;
            if constexpr(split_input)
                low = reinterpret_cast<vec_i const*>(input_ptr + num_experts)[e];
            vec_i tmp2;
            f32vec tmp2_f32;
            if constexpr(isBiased)
                tmp2 = reinterpret_cast<vec_i const*>(correction_bias)[e];
            f32vec gating;
            f32vec sig;
#pragma unroll
            for(size_t i = 0; i < vec_size; i++)
            {
                gating[i] = static_cast<float>(tmp[i]);
                if constexpr(split_input)
                    gating[i] = __fmul_rn(
                        __fadd_rn(gating[i], static_cast<float>(low[i])), split_input_scale);
                gating[i] = __builtin_amdgcn_rcpf(1.0f + exp2f(-C_LOG2E * gating[i]));
                if constexpr(isBiased)
                {
                    sig[i] = gating[i]; // pre-bias sigmoid = routing weight
                    tmp2_f32[i] = static_cast<float>(tmp2[i]);
                    gating[i] += tmp2_f32[i];
                }
            }
            scores_vec[e] = gating;
            if constexpr(isBiased)
                sig_vec[e] = sig;
        }
        __syncthreads();
    }
    else
    {
        float max_val = -INFINITY;
        for(int e = threadIdx.x; e < num_experts; e += blockDim.x)
        {

            float gating = gating_output[token_idx * stride_gating + e];
            scores[e]    = gating;
            if(gating > max_val)
            {
                max_val = gating;
            }
        }
        __syncthreads();
        auto max_reduce = [](float a, float b) { return a > b ? a : b; };
        max_val = wave_reduce<float, decltype(max_reduce), WARP_SIZE, true>(max_val, max_reduce);
        float thread_sum = 0.0;
        for(int e = threadIdx.x; e < num_experts; e += blockDim.x)
        {
            scores[e] = expf(scores[e] - max_val);
            thread_sum += scores[e];
        }
        __syncthreads();
        auto sum_reduce = [](float a, float b) { return a + b; };
        thread_sum = wave_reduce<float, decltype(sum_reduce), WARP_SIZE, true>(thread_sum, sum_reduce);
        for(int e = threadIdx.x; e < num_experts; e += blockDim.x)
        {
            scores[e] /= thread_sum;
        }
        __syncthreads();
    }

    if constexpr(NUM_GRP > 1)
    {
        if constexpr(isBiased)
        {
            constexpr int lane_steps = [&]() {
                if constexpr(THREAD_PER_GRP == 32)
                    return 5;
                if constexpr(THREAD_PER_GRP == 16)
                    return 4;
                if constexpr(THREAD_PER_GRP == 8)
                    return 3;
                if constexpr(THREAD_PER_GRP == 4)
                    return 2;
                if constexpr(THREAD_PER_GRP == 2)
                    return 1;
                else
                    return 0;
            }();
            static_assert((1 << lane_steps) == THREAD_PER_GRP,
                          "a group score must reduce over every lane of its group");
            const int lane_id = threadIdx.x % THREAD_PER_GRP;
            for(int g = threadIdx.x / THREAD_PER_GRP; g < NUM_GRP; g += blockDim.x / THREAD_PER_GRP)
            {
                float max1 = -INFINITY, max2 = -INFINITY;
                const int start = g * experts_per_group;
                const int end   = experts_per_group / vec_size;
                f32vec* sc      = reinterpret_cast<f32vec*>(scores + start);

                for(int e = lane_id; e < end; e += THREAD_PER_GRP)
                {
                    auto s_vec = sc[e];
                    for(int j = 0; j < vec_size; j++)
                    {
                        auto s_tmp = s_vec[j];
                        max2       = dev_max_(s_tmp, max2);
                        max2       = s_tmp > max1 ? max1 : max2;
                        max1       = dev_max_(s_tmp, max1);
                    }
                }

                {
                    constexpr int row_mask    = 0xf;
                    constexpr int bank_mask   = 0xf;
                    constexpr bool bound_ctrl = true; // ! out-of-bound is zero !

                    constexpr auto get_dpp_i = [&](auto i_step) {
                        if constexpr(i_step.value == 0)
                            return 0xb1; // quad_perm:[1,0,3,2]
                        if constexpr(i_step.value == 1)
                            return 0x4e; // quad_perm:[2,3,0,1]
                        if constexpr(i_step.value == 2)
                            return 0x141; // row_half_mirror
                        if constexpr(i_step.value == 3)
                            return 0x140; // row_mirror
                        else
                            return 0xffff; // return a value to let compile crash
                    };
                    opus::static_for<lane_steps>([&](auto i_step) {
                        float remote_max_1, remote_max_2;
                        if constexpr(i_step.value == 4)
                        {
                            // DPP does not cross 16-lane rows.
                            remote_max_1 = __shfl_xor(max1, 16);
                            remote_max_2 = __shfl_xor(max2, 16);
                        }
                        else
                        {
                            constexpr int dpp_i = get_dpp_i(i_step);
                            remote_max_1        = __builtin_bit_cast(
                                float,
                                __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, max1),
                                                         dpp_i,
                                                         row_mask,
                                                         bank_mask,
                                                         bound_ctrl));
                            remote_max_2 = __builtin_bit_cast(
                                float,
                                __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, max2),
                                                         dpp_i,
                                                         row_mask,
                                                         bank_mask,
                                                         bound_ctrl));
                        }

                        max2 = dev_max_(remote_max_1, max2);
                        max2 = remote_max_1 > max1 ? max1 : max2;
                        max1 = dev_max_(remote_max_1, max1);
                        max2 = dev_max_(max2, remote_max_2);
                    });
                }
                if(lane_id == 0)
                    group_scores[g] = max1 + max2;
            }
            __syncthreads();
        }
        else
        {
    #pragma unroll
            for(int g = threadIdx.x; g < NUM_GRP; g += blockDim.x)
            {
                float max1      = -INFINITY;
                const int start = g * experts_per_group;
                const int end   = start + experts_per_group;
                for(int e = start; e < end; ++e)
                {
                    max1 = scores[e] > max1 ? scores[e] : max1;
                }
                group_scores[g] = max1;
            }
            __syncthreads();
        }
    
        for(int k = 0; k < topk_group; k++)
        {
            float max_val = -INFINITY;
            int max_idx   = NUM_GRP;
    #pragma unroll
            for(int g = 0; g < NUM_GRP; g++)
            {
                auto gs_tmp = group_scores[g];
                max_idx     = gs_tmp > max_val ? g : max_idx;
                max_val     = gs_tmp > max_val ? gs_tmp : max_val;
            }
            // Fewer than topk_group groups score above -inf (NaN or -inf
            // inputs): max_idx stays NUM_GRP, one past group_scores. The
            // unbiased launch reserves that slot; in biased mode it is
            // sig_scores[0].
            if(!isBiased || max_idx < NUM_GRP)
                group_scores[max_idx] = -INFINITY;
        }

        for(int e = threadIdx.x; e < num_experts_vec; e += blockDim.x)
        {
            int group_idx = e * vec_size / experts_per_group;
            if(group_scores[group_idx] != -INFINITY)
            {
                scores_vec[e] = -INFINITY;
            }
        }
        __syncthreads();
    }

    float sum = 0.0f;
    int topk_indice;
    float topk_value;
    // A pick with no finite score left weighs zero and takes the lowest id not
    // yet emitted (one is at most k, as topk <= WARP_SIZE), so ids stay unique.
    uint64_t emitted = 0;
    for(int k = 0; k < topk; ++k)
    {
        float max_val = -INFINITY;
        int max_idx   = k;

        for(int e = threadIdx.x; e < num_experts_vec; e += blockDim.x)
        {
            f32vec tmp = scores_vec[e];
#pragma unroll
            for(size_t i = 0; i < vec_size; i++)
            {
                if(tmp[i] > max_val)
                {
                    max_val = tmp[i];
                    max_idx = e * vec_size + i;
                }
            }
        }
        // thread_kvp.key = max_idx;
        // thread_kvp.value = max_val;
        // const kvp result_kvp = BlockReduce(tmpStorage).Reduce(thread_kvp, arg_max);

        warpReduceMax(max_val, max_idx);
        // blockReduceMax(max_val, max_idx);

        // if (threadIdx.x == 0)
        {
            // max_val = result_kvp.value;
            // max_idx = result_kvp.key;
            const bool live = max_val > -INFINITY;
            if(!live)
                max_idx = __builtin_ctzll(~emitted);
            emitted |= max_idx < 64 ? 1ull << max_idx : 0;
            if constexpr(isBiased)
            {
                max_val = sig_scores[max_idx];
                // max_val -= bias[max_idx];
            }
            max_val         = live ? max_val : 0.0f;
            scores[max_idx] = -INFINITY;
            // topk_indices[k] = max_idx;
            // topk_values[k] = max_val;
            topk_indice = threadIdx.x == k ? max_idx : topk_indice;
            topk_value  = threadIdx.x == k ? max_val : topk_value;
            if(need_renorm)
            {
                sum += max_val;
            }
        }
        // __syncthreads();
    }

    if(need_renorm)
    {
        sum = sum > 0.0f ? routed_scaling_factor / sum : 0.0f;
    }
    else
    {
        sum = routed_scaling_factor;
    }

    for(int k = threadIdx.x; k < topk; k += blockDim.x)
    {
        topk_weights[token_idx * stride_tk + k] = topk_value * sum;
        topk_ids[token_idx * stride_tk + k]     = topk_indice;
    }
}

constexpr bool topk_reg_w32_launches(int epl)
{
#define AITER_TOPK_REG_IS_EPL(EPL) epl == (EPL) ||
    return AITER_TOPK_REG_LAUNCH_EPLS_W32(AITER_TOPK_REG_IS_EPL) false;
#undef AITER_TOPK_REG_IS_EPL
}

// Single-group top-k that keeps scores in VGPRs and preserves legacy ordering.
// For biased sigmoid the output weights are the pre-bias sigmoid (from LDS),
// not (score - bias).
template <typename DTYPE_I,
          int EXPERTS_PER_LANE,
          bool isBiased,
          bool isSoftmax,
          bool rowVec2,
          bool maskLastRound,
          typename DTYPE_B = DTYPE_I>
__global__ void topk_reg_kernel(DTYPE_I* __restrict__ gating_output,
                                       const DTYPE_B* __restrict__ correction_bias,
                                       float* __restrict__ topk_weights,
                                       int* __restrict__ topk_ids,
                                       const size_t stride_gating,
                                       const size_t stride_tk,
                                       const int num_experts,
                                       const int topk,
                                       const int num_tokens,
                                       const float routed_scaling_factor,
                                       const bool need_renorm,
                                       const int* __restrict__ num_valid_rows)
{
    static constexpr int NVEC     = EXPERTS_PER_LANE / 2;
    static constexpr bool HAS_TAIL = (EXPERTS_PER_LANE % 2) != 0;
    static_assert(!(isBiased && isSoftmax), "biased path is sigmoid only");
    static_assert(EXPERTS_PER_LANE <= kTopKRegMaxExpertsPerLane,
                  "legacy tie-rank encoding reserves five local-position bits");
    // The wave32 dispatch skips this EPL; an empty body saves its codegen.
    if constexpr(WARP_SIZE == 32 && !topk_reg_w32_launches(EXPERTS_PER_LANE))
        return;

    using cktype_i = typename aiter::hip2opus<DTYPE_I>::type;
    using vec_i    = opus::vector_t<cktype_i, 2>;
    using vec_b    = opus::vector_t<typename aiter::hip2opus<DTYPE_B>::type, 2>;
    if constexpr(!isBiased)
        (void)correction_bias;

    extern __shared__ char shared_mem[];
    const int lane      = threadIdx.x;
    const int token_idx = blockIdx.x;
    float* sig_scores   = reinterpret_cast<float*>(shared_mem);
    if(is_pad_row(num_valid_rows, token_idx))
    {
        write_pad_row(topk_weights + token_idx * stride_tk,
                      topk_ids + token_idx * stride_tk,
                      topk,
                      lane,
                      blockDim.x);
        return;
    }

    auto const* input_ptr = gating_output + token_idx * stride_gating;

    // Lane-owned scores. Vec2 rounds first (coalesced pairs), then one scalar
    // tail when EXPERTS_PER_LANE is odd: lane L owns expert
    // 2 * NVEC * WARP_SIZE + L.
    float s[NVEC == 0 ? 1 : NVEC][2];
    float s_tail = -INFINITY;

    // Only the last round (the tail, else the last pair; num_experts is a
    // multiple of 4) can run past the row. Such a slot re-reads the row's end,
    // so loads stay unconditional and LDS writes repeat the owner's value; its
    // score turns -inf before selection.
    const int tail_raw  = 2 * NVEC * WARP_SIZE + lane;
    const bool past_end = maskLastRound &&
                          (HAS_TAIL ? tail_raw : 2 * (lane + (NVEC - 1) * WARP_SIZE)) >= num_experts;
    auto pair_of = [&](int j) {
        return !HAS_TAIL && j == NVEC - 1 && past_end ? num_experts / 2 - 1 : lane + j * WARP_SIZE;
    };
    const int tail_id = past_end ? num_experts - 1 : tail_raw;

    // Visits every score this lane owns as (score&, expert id). Fully unrolled
    // with compile-time indices so s[][] stays in registers -- a dynamic index
    // would push it to scratch -- and so the id arithmetic lives in one place.
    auto for_each_owned = [&](auto&& fn) {
        if constexpr(NVEC > 0)
        {
            opus::static_for<NVEC>([&](auto j) {
                opus::static_for<2>([&](auto i) {
                    fn(s[j.value][i.value], pair_of(j.value) * 2 + i.value);
                });
            });
        }
        if constexpr(HAS_TAIL)
        {
            fn(s_tail, tail_id);
        }
    };

    auto load_sigmoid = [&](auto g, int eid, float& dst, float bias) {
        float sig       = static_cast<float>(g);
        sig             = __builtin_amdgcn_rcpf(1.0f + exp2f(-C_LOG2E * sig));
        sig_scores[eid] = sig;
        dst             = sig + bias;
    };

    // Vec2 needs the row pointer 2-element aligned. Host picks rowVec2 from
    // stride_gating % 2 so the even path stays a pure vec2 load.
#pragma unroll
    for(int j = 0; j < NVEC; j++)
    {
        const int e2 = pair_of(j);
        if constexpr(rowVec2)
        {
            vec_i g = reinterpret_cast<vec_i const*>(input_ptr)[e2];
            if constexpr(isSoftmax)
            {
#pragma unroll
                for(int i = 0; i < 2; i++)
                    s[j][i] = static_cast<float>(g[i]);
            }
            else if constexpr(isBiased)
            {
                vec_b b = reinterpret_cast<vec_b const*>(correction_bias)[e2];
#pragma unroll
                for(int i = 0; i < 2; i++)
                    load_sigmoid(g[i], e2 * 2 + i, s[j][i], static_cast<float>(b[i]));
            }
            else
            {
#pragma unroll
                for(int i = 0; i < 2; i++)
                    load_sigmoid(g[i], e2 * 2 + i, s[j][i], 0.0f);
            }
        }
        else
        {
            auto consume = [&](auto g0, auto g1) {
                if constexpr(isSoftmax)
                {
                    s[j][0] = static_cast<float>(g0);
                    s[j][1] = static_cast<float>(g1);
                }
                else if constexpr(isBiased)
                {
                    vec_b b = reinterpret_cast<vec_b const*>(correction_bias)[e2];
                    load_sigmoid(g0, e2 * 2, s[j][0], static_cast<float>(b[0]));
                    load_sigmoid(g1, e2 * 2 + 1, s[j][1], static_cast<float>(b[1]));
                }
                else
                {
                    load_sigmoid(g0, e2 * 2, s[j][0], 0.0f);
                    load_sigmoid(g1, e2 * 2 + 1, s[j][1], 0.0f);
                }
            };
            consume(input_ptr[e2 * 2], input_ptr[e2 * 2 + 1]);
        }
    }
    if constexpr(HAS_TAIL)
    {
        const int eid = tail_id;
        if constexpr(isSoftmax)
            s_tail = static_cast<float>(input_ptr[eid]);
        else if constexpr(isBiased)
            load_sigmoid(
                input_ptr[eid], eid, s_tail, static_cast<float>(correction_bias[eid]));
        else
            load_sigmoid(input_ptr[eid], eid, s_tail, 0.0f);
    }
    if constexpr(isSoftmax)
    {
        float lmax = -INFINITY;
        for_each_owned([&](float& v, int) { lmax = dev_max_(lmax, v); });
        auto max_op = [](float a, float b) { return a > b ? a : b; };
        lmax = wave_reduce<float, decltype(max_op), WARP_SIZE, true>(lmax, max_op);
        for_each_owned([&](float& v, int id) {
            v = expf(v - lmax);
            sig_scores[id] = v;
        });
        __builtin_amdgcn_wave_barrier();

        // Match the legacy lane-strided softmax reduction.
        float tsum = 0.0f;
        for(int id = lane; id < num_experts; id += WARP_SIZE)
            tsum += sig_scores[id];
        auto add_op = [](float a, float b) { return a + b; };
        tsum = wave_reduce<float, decltype(add_op), WARP_SIZE, true>(tsum, add_op);
        // Complete every lane's strided reads before any lane overwrites the
        // same LDS words with normalized values.
        __builtin_amdgcn_wave_barrier();
        for_each_owned([&](float& v, int id) {
            v /= tsum;
            sig_scores[id] = v;
        });
    }
    if(past_end)
    {
        if constexpr(HAS_TAIL)
            s_tail = -INFINITY;
        else
            s[NVEC - 1][0] = s[NVEC - 1][1] = -INFINITY;
    }
    // One wave, so no s_barrier, but LDS stores to another lane's slot are
    // not visible to alias analysis. wave_barrier is a compiler fence only.
    __builtin_amdgcn_wave_barrier();
    // The lane-max pivot keeps every true winner before candidate sorting.
    float* cand_val = sig_scores + num_experts;
    int* cand_idx   = reinterpret_cast<int*>(cand_val + kTopKRegCandCap);

    // Emit ranks by key, so slot order is free; wider lanes keep the scans to save VGPRs.
    static constexpr bool BALLOT_SLOTS = EXPERTS_PER_LANE <= 8;

    float lmax = -INFINITY;
    for_each_owned([&](float& v, int) { lmax = dev_max_(lmax, v); });
    const float sorted_lmax = warp_bitonic_merge_sort_to_reg(lmax, opus::number<WARP_SIZE>{});
    const float pivot =
        BALLOT_SLOTS
            ? __builtin_bit_cast(
                  float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, sorted_lmax), topk - 1))
            : __shfl(sorted_lmax, topk - 1);
    int cand_slot[EXPERTS_PER_LANE];
    int gt_base = 0, eq_base = 0, n_cand = 0;
    if constexpr(BALLOT_SLOTS)
    {
        int q = 0;
        for_each_owned([&](float& v, int) {
            const uint64_t m = __ballot(v >= pivot);
            const int pos    = n_cand + int(__builtin_amdgcn_mbcnt_hi(
                                             uint32_t(m >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(m), 0u)));
            cand_slot[q++]   = v >= pivot ? pos : -1;
            n_cand += __builtin_popcountll(m);
        });
    }
    else
    {
        // Rank candidates: all elements above the pivot first, then the ties, so a
        // plateau at the pivot cannot hand out the same slot twice.
        int my_gt = 0;
        for_each_owned([&](float& v, int) { my_gt += v > pivot ? 1 : 0; });
        gt_base = my_gt;
        warp_cumsum(gt_base, opus::number<WARP_SIZE>{});
        const int n_gt = __builtin_amdgcn_readlane(gt_base, WARP_SIZE - 1);
        gt_base -= my_gt;

        int my_eq = 0;
        for_each_owned([&](float& v, int) { my_eq += v == pivot ? 1 : 0; });
        eq_base = my_eq;
        warp_cumsum(eq_base, opus::number<WARP_SIZE>{});
        n_cand = n_gt + __builtin_amdgcn_readlane(eq_base, WARP_SIZE - 1);
        eq_base += n_gt - my_eq;
    }

    constexpr int kCandSlots = kTopKRegCandCap / WARP_SIZE;
    if(pivot > -INFINITY && n_cand >= topk && n_cand <= kCandSlots * WARP_SIZE)
    {
        if constexpr(BALLOT_SLOTS)
        {
            int q = 0;
            for_each_owned([&](float& v, int id) {
                const int p = cand_slot[q++];
                if(p >= 0)
                {
                    cand_val[p] = v;
                    cand_idx[p] = id;
                }
            });
        }
        else
        {
            int slot_gt = gt_base;
            int slot_eq = eq_base;
            for_each_owned([&](float& v, int id) {
                if(v > pivot)
                {
                    cand_val[slot_gt] = v;
                    cand_idx[slot_gt] = id;
                    slot_gt++;
                }
                else if(v == pivot)
                {
                    cand_val[slot_eq] = v;
                    cand_idx[slot_eq] = id;
                    slot_eq++;
                }
            });
        }
        __builtin_amdgcn_wave_barrier();

        emit_legacy_ordered_topk<BALLOT_SLOTS>(cand_val,
                                               cand_idx,
                                               sig_scores,
                                               topk_weights + token_idx * stride_tk,
                                               topk_ids + token_idx * stride_tk,
                                               n_cand,
                                               topk,
                                               routed_scaling_factor,
                                               need_renorm);
        return;
    }

    // Fallback when the pivot is -inf (fewer than topk lanes hold a score above
    // -inf) or when more than kTopKRegCandCap candidates reach it; any other
    // pivot always has at least topk. Rare on random rows, but
    // correctness depends on it, so it stays. Still register resident; it
    // only gives up the pivot, not the VGPR-held scores.
    float sum                  = 0.0f;
    int topk_indice            = 0;
    float topk_value           = 0.0f;
    uint32_t selected_low_mask = 0;
    for(int k = 0; k < topk; ++k)
    {
        float max_val = -INFINITY;
        int max_idx   = -1;
        for_each_owned([&](float& v, int id) {
            if(v > -INFINITY && topk_candidate_better(v, id, max_val, max_idx))
            {
                max_val = v;
                max_idx = id;
            }
        });

        using kvp = aiter::KeyValuePair<int, float>;
        const kvp local{max_idx, max_val};
        auto arg_max = [](kvp a, kvp b) {
            return topk_candidate_better(a.value, a.key, b.value, b.key) ? a : b;
        };
        const kvp winner = wave_reduce<kvp, decltype(arg_max), WARP_SIZE, true>(local, arg_max);
        max_val          = winner.value;
        max_idx          = winner.key;
        const bool has_valid_candidate = max_idx >= 0;
        if(!has_valid_candidate)
        {
            // The launcher gate enforces topk <= wave size / 2 (32 at wave64,
            // 16 at wave32), so an unused ID in [0, 31] always exists before
            // each synthetic round.
            const uint32_t unused          = ~selected_low_mask;
            const uint32_t unused_from_k   = unused & (~0u << k);
            const uint32_t fallback_source = unused_from_k != 0 ? unused_from_k : unused;
            max_idx                        = __builtin_ctz(fallback_source);
        }
        if(max_idx >= 0 && max_idx < 32)
            selected_low_mask |= 1u << max_idx;

        // Scores only transition to -Inf and never become selectable again, so
        // retiring a synthetic filler cannot hide a later valid candidate.
        for_each_owned([&](float& v, int id) { v = id == max_idx ? -INFINITY : v; });

        max_val     = has_valid_candidate ? sig_scores[max_idx] : 0.0f;
        topk_indice = lane == k ? max_idx : topk_indice;
        topk_value  = lane == k ? max_val : topk_value;
        if(need_renorm)
        {
            sum += max_val;
        }
    }

    if(need_renorm)
    {
        sum = sum > 0.0f ? routed_scaling_factor / sum : 0.0f;
    }
    else
    {
        sum = routed_scaling_factor;
    }

    // One winner per lane: topk_indice/topk_value are single registers written
    // under `lane == k`, so lanes beyond topk-1 hold nothing. The gate's
    // topk <= lanes/2 keeps that in range; a strided loop here would just
    // re-write lane 0's winner and silently corrupt the tail.
    if(lane < topk)
    {
        topk_weights[token_idx * stride_tk + lane] = topk_value * sum;
        topk_ids[token_idx * stride_tk + lane]     = topk_indice;
    }
}

// Multi-wave register top-k on wave32 (gfx1250), biased sigmoid scores only.
// Aimed at decode, but it runs for every row count.
//
// topk_reg_kernel runs a row per wave: at decode that is a few dozen waves on
// a 256-CU part, each walking E / 32 experts per lane through long serial
// chains. Here a row gets a workgroup of E / 128 waves and every lane owns
// four consecutive experts (one vector load each for logits and bias, at any
// alignment):
//
//   1. sigmoid + bias for the lane's four experts, the lane maximum to LDS;
//   2. barrier; group g is lane g of every wave (E / 32 experts), so every
//      wave sorts the same 32 group maxima and takes the topk-th as the
//      pivot;
//   3. elements >= pivot go to LDS as candidate records, one LDS atomic per
//      wave for the slot base (order is irrelevant: the key is unique);
//   4. barrier; wave 0 ranks up to 64 records by lane rotations and
//      renormalizes in rank order. Rows with more than 64 records take topk
//      wave arg-max rounds over the whole row instead; that includes a -inf
//      pivot, which every key reaches.
//
// The groups only set the pivot. Ids and weights match topk_reg_kernel bit for
// bit: the same score key and legacy tie rank order the picks, the sigmoid gives
// the same bits, and the renormalization sums them serially in rank order.

// sigmoid(x) with the bits of the row-per-wave kernels, which round the f64
// product -C_LOG2E * x to float. For 16-bit inputs a hi/lo split fma gives the
// same sigmoid bits (checked over every bf16 and fp16 value) without the f64
// multiply, which runs at 1/32 rate on gfx1250.
template <typename T>
__device__ __forceinline__ float sigmoid_neg_log2e(T v)
{
    const float x = static_cast<float>(v);
    float t;
    if constexpr(std::is_same_v<T, float>)
        t = static_cast<float>(-C_LOG2E * x);
    else
    {
        static_assert(sizeof(T) == 2, "the split fma matches only for 16-bit inputs");
        constexpr float kNegLog2eHi = -static_cast<float>(C_LOG2E);
        constexpr float kNegLog2eLo =
            static_cast<float>(-C_LOG2E - static_cast<double>(kNegLog2eHi));
        t = __builtin_fmaf(kNegLog2eHi, x, kNegLog2eLo * x);
    }
    return __builtin_amdgcn_rcpf(1.0f + exp2f(t));
}

// Maximum of v[0..N) as a balanced tree, which the compiler leaves unbalanced
// when handed a chain.
template <int N>
__device__ __forceinline__ uint32_t umax_tree(const uint32_t* v)
{
    if constexpr(N == 1)
        return v[0];
    else
        return dev_max_<uint32_t>(umax_tree<N / 2>(v), umax_tree<N - N / 2>(v + N / 2));
}

// Value of lane ^ kXor within a wave32, without an LDS round trip. Every source
// lane is valid, so bound_ctrl changes nothing but lets the DPP combiner fold
// the move into its user.
template <int kXor, typename T>
__device__ __forceinline__ T wave32_xor_lane(T v)
{
    static_assert(sizeof(T) == 4);
    if constexpr(kXor == 1)
        return aiter_dpp::move_dpp<T, 0xb1, 0xf, 0xf, true>(v); // quad_perm:[1,0,3,2]
    else if constexpr(kXor == 2)
        return aiter_dpp::move_dpp<T, 0x4e, 0xf, 0xf, true>(v); // quad_perm:[2,3,0,1]
    else if constexpr(kXor == 4)
        return aiter_dpp::move_dpp<T, 0x164, 0xf, 0xf, true>(v); // row_xmask:4
    else if constexpr(kXor == 8)
        return aiter_dpp::move_dpp<T, 0x168, 0xf, 0xf, true>(v); // row_xmask:8
    else
    {
        static_assert(kXor == 16);
        return warp_permlanex16(v);
    }
}

// Descending bitonic sort of one u32 per lane over a wave32, each
// compare-exchange a single med3: the median of (a, b, ~0u) is max(a, b), of
// (a, b, 0u) min(a, b). Afterwards lane 0 holds the largest.
__device__ __forceinline__ uint32_t wave32_sort_desc_u32(uint32_t v, int lane)
{
    uint32_t lane_bit[6]; // all ones where bit b of the lane is set; K = 32 has none
#pragma unroll
    for(int b = 0; b < 5; ++b)
        lane_bit[b] = 0u - ((uint32_t(lane) >> b) & 1u);
    lane_bit[5] = 0u;
    opus::static_for<5>([&](auto ks) {
        constexpr int k = decltype(ks)::value + 1; // K = 1 << k
        opus::static_for<decltype(ks)::value + 1>([&](auto js) {
            constexpr int j            = k - 1 - decltype(js)::value; // J = 1 << j
            const uint32_t keep_larger = ~(lane_bit[j] ^ lane_bit[k]);
            const uint32_t o           = wave32_xor_lane<1 << j>(v);
            v                          = dev_max_<uint32_t>(dev_min_<uint32_t>(o, v),
                                   dev_min_<uint32_t>(dev_max_<uint32_t>(o, v), keep_larger));
        });
    });
    return v;
}

// warp_rank_desc over all 32 * kSlots keys of a wave32, slot s of lane l
// holding key l + 32 * s, from lane rotations, without the scalar round trip
// of a readlane per lane: row_ror covers the other lanes of a 16-lane row, and
// the same rotations of the row-swapped key the other row. Every rotation of
// every slot meets all of the lane's keys; the unrotated slots count too, as a
// key never outranks itself.
template <int kSlots>
__device__ __forceinline__ void wave32_rank_desc_dpp(const uint64_t (&key)[kSlots],
                                                     int (&rank)[kSlots])
{
#pragma unroll
    for(int t = 0; t < kSlots; ++t)
        rank[t] = 0;
    auto count = [&](uint32_t o_hi, uint32_t o_lo) {
        const uint64_t o = (uint64_t(o_hi) << 32) | o_lo;
#pragma unroll
        for(int t = 0; t < kSlots; ++t)
            rank[t] += o > key[t] ? 1 : 0;
    };
#pragma unroll
    for(int s = 0; s < kSlots; ++s)
    {
        const uint32_t hi = uint32_t(key[s] >> 32), lo = uint32_t(key[s]);
        const uint32_t xhi = warp_permlanex16(hi), xlo = warp_permlanex16(lo);
        if constexpr(kSlots > 1)
            count(hi, lo);
        count(xhi, xlo);
        opus::static_for<15>([&](auto d) {
            constexpr int kRowRor = 0x121 + decltype(d)::value; // row_ror:d+1
            count(aiter_dpp::move_dpp<uint32_t, kRowRor>(hi),
                  aiter_dpp::move_dpp<uint32_t, kRowRor>(lo));
            count(aiter_dpp::move_dpp<uint32_t, kRowRor>(xhi),
                  aiter_dpp::move_dpp<uint32_t, kRowRor>(xlo));
        });
    }
}

// Elements 4 * quad .. 4 * quad + 3 of p, with p aligned to one element only.
// gfx1250 reads unaligned global memory (the compiler assumes the
// unaligned-access mode ROCm sets), so this is still one global_load_b64 or
// _b128, the instruction a vector-typed load of an aligned p gives.
template <typename T>
__device__ __forceinline__ opus::vector_t<typename aiter::hip2opus<T>::type, 4>
load_quad(const T* p, int quad)
{
    opus::vector_t<typename aiter::hip2opus<T>::type, 4> v;
    __builtin_memcpy(&v, p + 4 * quad, sizeof(v));
    return v;
}

// Top-16 routing plus the extra candidate of HERD's top-(K + 1). The
// renormalization reads this many lanes on every row.
constexpr int kTopKRegMwMaxTopK = 17;
// The two-slot ranking parks every rank past the wave in lane 31, which must
// stay past topk, and the fallback draws its fillers from ids 0..31.
static_assert(kTopKRegMwMaxTopK < 32, "lane 31 must not hold a pick");

template <typename DTYPE_I, int kWaves, typename DTYPE_B = DTYPE_I>
__global__ __launch_bounds__(kWaves * 32) void topk_reg_mw_kernel(
    const DTYPE_I* __restrict__ gating_output,   // [num_tokens, kWaves * 128]
    const DTYPE_B* __restrict__ correction_bias, // [kWaves * 128]
    float* __restrict__ topk_weights,            // [num_tokens, topk]
    int* __restrict__ topk_ids,                  // [num_tokens, topk]
    const size_t stride_gating,
    const size_t stride_tk,
    const int topk,
    const float routed_scaling_factor,
    const bool need_renorm,
    const int* __restrict__ num_valid_rows)
{
#if !defined(__GFX9__) // wave64 there; the host launches this only at wave32
    constexpr int W        = 32;
    constexpr int kExperts = kWaves * W * 4;
    static_assert(kWaves >= 1 && kWaves <= 8,
                  "legacy tie-rank encoding reserves five local-position bits");
    static_assert(kTopKRegCandCap == 2 * W);
    using vec_i = opus::vector_t<typename aiter::hip2opus<DTYPE_I>::type, 4>;
    using vec_b = opus::vector_t<typename aiter::hip2opus<DTYPE_B>::type, 4>;
    // float_order_key(-INFINITY), the least key: NaN scores are keyed as -inf.
    constexpr uint32_t kNegInfKey = 0x007fffffu;

    // Lane maxima as [group][wave]; group g is lane g of every wave.
    __shared__ __attribute__((aligned(16))) uint32_t s_gmax[W * 8];
    // Candidates: {score key, ~tie rank << 16 | id, sigmoid bits, unused}, then
    // a dump record per lane for its misses. The overflow lands in the dump
    // records too; past kTopKRegCandCap candidates the fallback reloads the row.
    __shared__ uint4 s_cand[kTopKRegCandCap + W];
    // Sigmoid by expert, for the fallback only.
    __shared__ float s_sig[kExperts];
    // Word W - 1 counts the candidates; the other lanes add 0 to their own word.
    __shared__ uint32_t s_ncand[W];

    const int lane  = threadIdx.x % W;
    const int wave  = __builtin_amdgcn_readfirstlane(threadIdx.x / W);
    const int token = blockIdx.x;
    const int quad  = wave * W + lane; // experts 4 * quad .. 4 * quad + 3

    // Loads go out before the pad-row check so their latency overlaps its
    // scalar load; a pad row's slice is still allocated.
    const DTYPE_I* row = gating_output + token * stride_gating;
    const vec_i g      = load_quad(row, quad);
    const vec_b b      = load_quad(correction_bias, quad);
    if(__builtin_expect(is_pad_row(num_valid_rows, token), 0))
    {
        write_pad_row(topk_weights + token * stride_tk,
                      topk_ids + token * stride_tk,
                      topk,
                      threadIdx.x,
                      blockDim.x);
        return;
    }

    float sig[4];
    uint32_t key[4];
#pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        sig[i]        = sigmoid_neg_log2e(g[i]);
        const float s = sig[i] + static_cast<float>(b[i]);
        // topk_reg_kernel never picks a NaN score either; here it ranks as -inf.
        key[i] = float_order_key(s == s ? s : -INFINITY);
    }

    s_gmax[lane * 8 + wave] =
        dev_max_<uint32_t>(dev_max_<uint32_t>(key[0], key[1]), dev_max_<uint32_t>(key[2], key[3]));
    if(threadIdx.x == 0)
        s_ncand[W - 1] = 0;
    __syncthreads();

    // Every wave derives the same pivot: the topk-th largest group maximum.
    // At least topk scores reach it, so it keeps every winner.
    uint32_t gk = 0;
#pragma unroll
    for(int w = 0; w < kWaves; ++w)
        gk = dev_max_<uint32_t>(gk, s_gmax[lane * 8 + w]);
    // A bitonic network rather than lane-rotation ranks: waves sharing a SIMD
    // fill each other's latency gaps here, and the ranks issue more VALU work.
    gk                   = wave32_sort_desc_u32(gk, lane);
    const uint32_t pivot = __builtin_amdgcn_readlane(gk, topk - 1);

    // Slots are lane-major: a lane's candidates follow those of the lanes
    // below it, counted by mbcnt. Counts, slots and stores all stay on the
    // VALU with the full exec mask; on gfx1250 a scalar op that consumes a
    // fresh compare stalls, and a conditional store pays that for its exec
    // mask. Every lane joins the atomic so its address is divergent and the
    // atomic optimizer leaves it alone.
    bool hit[4];
    int below = 0;
    int mine  = 0;
#pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        hit[i] = key[i] >= pivot;
        below  = __builtin_amdgcn_mbcnt_lo(__builtin_amdgcn_ballot_w32(hit[i]), below);
        mine += hit[i] ? 1 : 0;
    }
    const uint32_t old = atomicAdd(&s_ncand[lane], lane == W - 1 ? uint32_t(below + mine) : 0u);
    int slot           = __builtin_amdgcn_readlane(int(old), W - 1) + below;
#pragma unroll
    for(int i = 0; i < 4; ++i)
    {
        const int id = 4 * quad + i;
        // A min rather than hit && slot < cap, which the compiler ands on the SALU.
        const uint32_t dst =
            dev_min_<uint32_t>(hit[i] ? uint32_t(slot) : ~0u, kTopKRegCandCap + lane);
        s_cand[dst]        = make_uint4(key[i],
                                 (uint32_t(~legacy_topk_tie_rank(id)) << 16) | uint32_t(id),
                                 __builtin_bit_cast(uint32_t, sig[i]),
                                 0u);
        slot += hit[i] ? 1 : 0;
    }
    __syncthreads();
    if(wave != 0)
        return;

    // Lane k ends up with the k-th pick's sigmoid and id. The count and both
    // candidate rows load together; dead slots get a zero key, which ranks
    // last.
    const uint32_t n_raw = s_ncand[W - 1];
    uint4 c0             = s_cand[lane];
    uint4 c1             = s_cand[lane + W];
    // Otherwise the record loads wait for the count.
    __builtin_amdgcn_sched_barrier(0);
    const int n_cand = __builtin_amdgcn_readfirstlane(n_raw);
    if(lane >= n_cand)
        c0 = make_uint4(0u, 0u, 0u, 0u);
    // No pivot or count test: at least topk keys reach the topk-th group
    // maximum, and a -inf pivot is reached by all E > kTopKRegCandCap keys.
    float w = 0.0f;
    int id  = 0;
    // The common path is laid out straight after the barrier, the rest out of line.
    if(__builtin_expect(n_cand <= W, 1))
    {
        // Live keys are unique, so ranks 0..n_cand-1 go to distinct lanes;
        // dead lanes all rank n_cand, a lane past topk.
        const uint64_t k64[1] = {(uint64_t(c0.x) << 32) | c0.y};
        int rank[1];
        wave32_rank_desc_dpp(k64, rank);
        const int dst = rank[0] * 4;
        w             = __builtin_bit_cast(float, __builtin_amdgcn_ds_permute(dst, int(c0.z)));
        id            = __builtin_amdgcn_ds_permute(dst, int(c0.y & 0xffffu));
    }
    else if(n_cand <= kTopKRegCandCap)
    {
        if(lane + W >= n_cand)
            c1 = make_uint4(0u, 0u, 0u, 0u);
        // Each lane below topk gets exactly one of the two pushes, and
        // ds_permute reads 0 where nothing lands. Its targets wrap mod 32,
        // so ranks past the wave are clamped to lane 31, past topk.
        uint32_t got = 0;
        // Keep the lambda: written straight-line, this compiler puts every
        // rank compare in an SGPR mask, each behind an s_delay_alu stall.
        auto rank_and_push = [&] {
            const uint64_t k64[2] = {(uint64_t(c0.x) << 32) | c0.y, (uint64_t(c1.x) << 32) | c1.y};
            int rank[2];
            wave32_rank_desc_dpp(k64, rank);
            const int d0 = dev_min_<uint32_t>(rank[0], W - 1) * 4;
            const int d1 = dev_min_<uint32_t>(rank[1], W - 1) * 4;
            w   = __builtin_bit_cast(float,
                                   __builtin_amdgcn_ds_permute(d0, int(c0.z)) |
                                       __builtin_amdgcn_ds_permute(d1, int(c1.z)));
            got = __builtin_amdgcn_ds_permute(d0, int(c0.y)) |
                  __builtin_amdgcn_ds_permute(d1, int(c1.y));
        };
        rank_and_push();
        id = int(got & 0xffffu);
    }
    else
    {
        // The whole row, which wave 0 reloads: lane L owns quads L + W * r,
        // keyed as the candidate records are. Every pick is a branch-free wave
        // arg-max, the score words first and then the tie words of the scores
        // that reach their maximum: v_max_u64 issues at 1/32 rate on gfx1250,
        // and topk_reg_kernel's scan through topk_candidate_better is slow
        // for a row of ties.
        uint32_t fhi[kWaves * 4]; // score key, 0 once taken or for -inf / NaN
        uint32_t flo[kWaves * 4]; // ~tie rank << 16 | id
#pragma unroll
        for(int r = 0; r < kWaves; ++r)
        {
            const int q    = r * W + lane;
            const vec_i gr = load_quad(row, q);
            const vec_b br = load_quad(correction_bias, q);
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                const int e       = 4 * q + i;
                const float sg    = sigmoid_neg_log2e(gr[i]);
                const float s     = sg + static_cast<float>(br[i]);
                const uint32_t sk = float_order_key(s == s ? s : -INFINITY);
                s_sig[e]          = sg;
                // A -inf or NaN score is never picked, as in topk_reg_kernel.
                fhi[4 * r + i] = sk > kNegInfKey ? sk : 0u;
                flo[4 * r + i] = (uint32_t(~legacy_topk_tie_rank(e)) << 16) | uint32_t(e);
            }
        }
        __builtin_amdgcn_wave_barrier();
        // Full exec here (wave 0, uniform branch), so every lane gets the wave maximum.
        auto umax      = [](uint32_t a, uint32_t b) { return dev_max_<uint32_t>(a, b); };
        auto wave_umax = [&](uint32_t v) {
            return wave_reduce<uint32_t, decltype(umax), W>(v, umax);
        };
        uint32_t selected_low_mask = 0;
        for(int k = 0; k < topk; ++k)
        {
            const uint32_t hmax = wave_umax(umax_tree<kWaves * 4>(fhi));
            uint32_t tie[kWaves * 4];
            opus::static_for<kWaves * 4>(
                [&](auto j) { tie[j.value] = fhi[j.value] == hmax ? flo[j.value] : 0u; });
            const uint32_t lmax            = wave_umax(umax_tree<kWaves * 4>(tie));
            const bool has_valid_candidate = hmax != 0;
            // At most topk - 1 IDs are taken, fewer than 32, so [0, 31] holds an unused one.
            const uint32_t unused        = ~selected_low_mask;
            const uint32_t unused_from_k = unused & (~0u << k);
            const int filler  = __builtin_ctz(unused_from_k != 0 ? unused_from_k : unused);
            const int max_idx = has_valid_candidate ? int(lmax & 0xffffu) : filler;
            selected_low_mask |= max_idx < 32 ? 1u << max_idx : 0u;
            opus::static_for<kWaves * 4>(
                [&](auto j) { fhi[j.value] = flo[j.value] == lmax ? 0u : fhi[j.value]; });
            const float sg     = s_sig[max_idx];
            const float pick_w = has_valid_candidate ? sg : 0.0f;
            id                 = lane == k ? max_idx : id;
            w                  = lane == k ? pick_w : w;
        }
    }

    if(need_renorm)
    {
        // Preserve the legacy serial renormalization order. Unrolled to the
        // host's topk bound so the readlanes issue ahead of the adds; past
        // topk the sum adds +0, which leaves a non-negative total as is.
        // The per-lane +0 seed (w is a finite sigmoid or 0) keeps the adds on
        // the VALU: a scalar add of a readlane result stalls far longer a
        // step on gfx1250 than a vector add.
        const int wm = __builtin_bit_cast(int, lane < topk ? w : 0.0f);
        float total  = w * 0.0f;
#pragma unroll
        for(int i = 0; i < kTopKRegMwMaxTopK; ++i)
            total += __builtin_bit_cast(float, __builtin_amdgcn_readlane(wm, i));
        w = total > 0.0f ? w * (routed_scaling_factor / total) : 0.0f;
    }
    else
    {
        w *= routed_scaling_factor;
    }
    if(lane < topk)
    {
        topk_weights[token * stride_tk + lane] = w;
        topk_ids[token * stride_tk + lane]     = id;
    }
#endif
}

template <typename DTYPE_I,
          typename f32vec,
          int NUM_GRP,
          bool need_renorm,
          bool isBiased,
          bool isSoftmax>
__global__ void
grouped_topk_opt_sort_kernel(DTYPE_I* __restrict__ gating_output, // [num_tokens, hidden_size]
                             const DTYPE_I* __restrict__ correction_bias, // [num_expert]
                             float* __restrict__ topk_weights,            // [num_tokens, topk]
                             int* __restrict__ topk_ids,                  // [num_tokens, topk]
                             const size_t stride_gating,
                             const size_t stride_tk,
                             const int num_experts,
                             const int topk,
                             const int topk_group,
                             const int num_tokens,
                             const float routed_scaling_factor,
                             const int* __restrict__ num_valid_rows)
{
    static_assert(NUM_GRP <= WARP_SIZE, "NUM_GRP must be <= WARP_SIZE");
    // number of lanes responsible for a expert group
    static constexpr int THREAD_PER_GRP = (WARP_SIZE + NUM_GRP - 1) / NUM_GRP;
    // 256 E, 8->4 group, 32 e/group
    const int experts_per_group = num_experts / NUM_GRP;
    extern __shared__ char shared_mem[];
    const int token_idx = blockIdx.x;
    if(is_pad_row(num_valid_rows, token_idx))
    {
        write_pad_row(topk_weights + token_idx * stride_tk,
                      topk_ids + token_idx * stride_tk,
                      topk,
                      threadIdx.x,
                      blockDim.x);
        return;
    }

    char* ptr     = shared_mem; // (char *)(((size_t)shared_mem + 255) & ~255);
    float* scores = reinterpret_cast<float*>(ptr);
    ptr += num_experts * sizeof(float);

    float* group_scores = reinterpret_cast<float*>(ptr);
    ptr += NUM_GRP * sizeof(float);

    int* group_map_idx = reinterpret_cast<int*>(ptr);
    ptr += NUM_GRP * sizeof(int);

    int* final_topk_idx = reinterpret_cast<int*>(ptr);
    // int *topk_indices = final_topk_idx; // reuse
    ptr += topk * sizeof(int);

    float* topk_values = reinterpret_cast<float*>(ptr);
    ptr += topk * sizeof(float);

    float* bias = reinterpret_cast<float*>(ptr);
    ptr += num_experts * sizeof(float);

    // used for arg sort
    int* sorted_k = reinterpret_cast<int*>(ptr);
    ptr += max(topk, topk_group) * sizeof(int);

    float* sorted_v = reinterpret_cast<float*>(ptr);

    // float * sorting_smem = reinterpret_cast<float *>(ptr);

    // int *topk_indices_f = reinterpret_cast<int *>(ptr);
    // ptr += topk * sizeof(int);

    // float *topk_values_f = reinterpret_cast<float *>(ptr);

    f32vec* scores_vec            = reinterpret_cast<f32vec*>(scores);
    using cktype_i                = typename aiter::hip2opus<DTYPE_I>::type;
    static constexpr int vec_size = opus::vector_traits<f32vec>::size();
    using vec_i                   = opus::vector_t<cktype_i, vec_size>;
    const int num_experts_vec     = num_experts / vec_size;

    f32vec gating;
    if constexpr(!isSoftmax)
    {
        auto const* input_ptr = gating_output + token_idx * stride_gating;
        // for(int e = threadIdx.x; e < num_experts_vec; e += blockDim.x)
        int e = threadIdx.x;
        {
            vec_i tmp = reinterpret_cast<vec_i const*>(input_ptr)[e];
            vec_i tmp2;
            f32vec tmp2_f32;
            if constexpr(isBiased)
            {
                tmp2 = reinterpret_cast<vec_i const*>(correction_bias)[e];
            }
            
#pragma unroll
            for(size_t i = 0; i < vec_size; i++)
            {
                gating[i] = static_cast<float>(tmp[i]);
                // gating[i] = __builtin_amdgcn_rcpf(1.0f + expf(-gating[i]));
                gating[i] = __builtin_amdgcn_rcpf(1.0f + exp2f(-C_LOG2E * gating[i]));
                if constexpr(isBiased)
                {
                    tmp2_f32[i] = static_cast<float>(tmp2[i]);
                    gating[i] += tmp2_f32[i];
                }
                gating[i] = ::isnan(gating[i]) ? -INFINITY : gating[i];
            }
            scores_vec[e] = gating;
        }
        //__syncthreads();
    }
    else
    {
        float max_val = -INFINITY;
        float scores_[4];
        // for (int e = threadIdx.x; e < num_experts; e += blockDim.x)
        for(int i_ = 0; i_ < 4; i_++)
        {
            int e = threadIdx.x + i_ * blockDim.x;

            float gating = gating_output[token_idx * stride_gating + e];
            // scores[e] = gating;
            scores_[i_] = gating;
            if(gating > max_val)
            {
                max_val = gating;
            }
        }

        max_val = wave_reduce(max_val, [](auto a, auto b) { return a > b ? a : b; });

        float thread_sum = 0.0;
        // for (int e = threadIdx.x; e < num_experts; e += blockDim.x)
        for(int i_ = 0; i_ < 4; i_++)
        {
            scores_[i_] = expf(scores_[i_] - max_val);
            thread_sum += scores_[i_];
        }
        __syncthreads();
        thread_sum = wave_reduce(thread_sum, [](float a, float b) { return a + b; });
        // for (int e = threadIdx.x; e < num_experts; e += blockDim.x)
        for(int i_ = 0; i_ < 4; i_++)
        {
            int e = threadIdx.x + i_ * blockDim.x;

            scores[e] = scores_[i_] / thread_sum;
        }
        __syncthreads();
    }

    float group_score_;

    if constexpr(isBiased)
    {
        constexpr int lane_steps = [&]() {
            if constexpr(THREAD_PER_GRP == 8)
                return 3;
            if constexpr(THREAD_PER_GRP == 4)
                return 2;
            if constexpr(THREAD_PER_GRP == 2)
                return 1;
            else
                return 0;
        }();
        const int lane_id = threadIdx.x % THREAD_PER_GRP;
        int g = threadIdx.x / THREAD_PER_GRP;
        {
            float max1, max2;
            const int start = g * experts_per_group;
            const int end   = experts_per_group / vec_size;
            //f32vec* sc      = reinterpret_cast<f32vec*>(scores + start);

            {
                int e = lane_id;
                //auto s_vec = sc[e];
                auto s_vec = gating;
                max1 = s_vec[0];
                max2 = -INFINITY;
#pragma unroll
                for(int j = 1; j < vec_size; j++)
                {
                    auto s_tmp = s_vec[j];
                    max2       = dev_med3_(s_tmp, max1, max2);
                    max1       = dev_max_(s_tmp, max1);
                }
            }

            {
                constexpr int row_mask    = 0xf;
                constexpr int bank_mask   = 0xf;
                constexpr bool bound_ctrl = true; // ! out-of-bound is zero !

                constexpr auto get_dpp_i = [&](auto i_step) {
                    if constexpr(i_step.value == 0)
                        return 0xb1; // quad_perm:[1,0,3,2]
                    if constexpr(i_step.value == 1)
                        return 0x4e; // quad_perm:[2,3,0,1]
                    if constexpr(i_step.value == 2)
                        return 0x141; // row_half_mirror
                    else
                        return 0xffff; // return a value to let compile crash
                };
                opus::static_for<lane_steps>([&](auto i_step) {
                    constexpr int dpp_i = get_dpp_i(i_step);
                    float remote_max_1  = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(
                            __builtin_bit_cast(int, max1), dpp_i, row_mask, bank_mask, bound_ctrl));
                    float remote_max_2 = __builtin_bit_cast(
                        float,
                        __builtin_amdgcn_mov_dpp(
                            __builtin_bit_cast(int, max2), dpp_i, row_mask, bank_mask, bound_ctrl));

                    max2 = dev_max_(remote_max_2, max2);
                    max2 = dev_med3_(remote_max_1, max1, max2);
                    max1 = dev_max_(remote_max_1, max1);
                });
            }
            // not all lanes store the correct result!
            group_score_ = max1 + max2;
        }
        // scores_vec[threadIdx.x] = gating;
    }
    else
    {
#if 1
#pragma unroll
        for(int g = threadIdx.x; g < NUM_GRP; g += blockDim.x)
        {
            float max1      = -INFINITY;
            const int start = g * experts_per_group;
            const int end   = start + experts_per_group;
            for(int e = start; e < end; ++e)
            {
                if(scores[e] > max1)
                {
                    max1 = scores[e];
                }
            }
            group_scores[g] = max1;
        }
        __syncthreads();
#else
        for(int i_ = 0; i_ < 8; i_++)
        {
            float max_ = -INFINITY;
            if(threadIdx.x < experts_per_group)
            {
                max_ = scores[i_ * experts_per_group + threadIdx.x];
            }
            max_ = wave_reduce(
                max_, [](auto a, auto b) { return a > b ? a : b; }, opus::number<32>{});
            group_scores[i_] = max_;
        }
        __syncthreads();
#endif
    }

    if constexpr(NUM_GRP == 8 || NUM_GRP == 4 || NUM_GRP == 2)
    {
        float gs_tmp_remote = __shfl(group_score_, threadIdx.x * THREAD_PER_GRP);
        float gs_tmp        =  gs_tmp_remote;

        auto sort_res = warp_bitonic_merge_sort_to_reg(gs_tmp, opus::number<NUM_GRP>{});
        auto pivot    = __shfl(sort_res, 3);

        int local_cnt = cumsum_topk_with_pivot(gs_tmp, pivot, opus::number<NUM_GRP>{});

        if(gs_tmp >= pivot && local_cnt <= topk_group && threadIdx.x < NUM_GRP)
        {
            group_map_idx[local_cnt - 1] = threadIdx.x;
        }
        __syncthreads();
    }
    else
    {
#pragma unroll
        for(int k = 0; k < topk_group; k++)
        {
            float max_val = -INFINITY;
            int max_idx   = NUM_GRP;
#pragma unroll
            for(int g = 0; g < NUM_GRP; g++)
            {
                auto gs_tmp = group_scores[g];
                max_idx     = gs_tmp > max_val ? g : max_idx;
                max_val     = gs_tmp > max_val ? gs_tmp : max_val;
            }
            group_scores[max_idx] = -INFINITY;
        }
    }

    float sum = 0.0f;

    if constexpr(NUM_GRP == 8)
    {
        constexpr int experts_per_group___ = 32;
        constexpr int final_score_vec      = 2;

        using final_score_vec_t = opus::vector_t<float, final_score_vec>;
        using final_expid_vec_t = opus::vector_t<int, final_score_vec>;
        final_score_vec_t s;
        final_expid_vec_t e;
        final_expid_vec_t remapped_group_ids;

        for(int i = 0; i < final_score_vec; i++)
        {
            int expert_group_id        = (threadIdx.x + i * 64) / experts_per_group___; //
            int expert_id_inside_group = threadIdx.x % experts_per_group___;
            remapped_group_ids[i]      = group_map_idx[expert_group_id];
            e[i] = remapped_group_ids[i] * experts_per_group___ + expert_id_inside_group;
            s[i] = scores[remapped_group_ids[i] * experts_per_group___ + expert_id_inside_group];
        }

#if 1
        float o_sorted_32_0 = warp_bitonic_merge_sort_build_with_early_stop(s[0], threadIdx.x, opus::number<64>{}, opus::number<32>{}, opus::number<1>{});
        float o_sorted_32_1 = warp_bitonic_merge_sort_build_with_early_stop(s[1], threadIdx.x, opus::number<64>{}, opus::number<32>{}, opus::number<1>{});

        // descending
        // 0..>..15, 16..<..31, 32..>..47, 48..<..63
        // 0..7=>0..7, 24..31=> 8..15, 32..39=>16..23, 56..63=>24..31
        // 0           16              48              32
        // now we rearrange the data, pick up 8 out of 16 number, which could just fit in wave64
        // lane0~31 hold o_sorted_32_0 (8 out of 16), lane 32~63 hold o_sorted_32_1 (8 out of 16)
        int half_lane_id = threadIdx.x % 32;
        int m8_gid = half_lane_id / 8;
        int twi_0_ = m8_gid ^ (m8_gid / 2); // 0,1,2,3 ^ 0,0,1,1 -> 0,1,3,2
        int twi_1_ = twi_0_ * 16;

        float o_t_0 = __shfl(o_sorted_32_0, half_lane_id ^ twi_1_);
        float o_t_1 = __shfl(o_sorted_32_1, half_lane_id ^ twi_1_);
        float o_t  = threadIdx.x < 32 ? o_t_0 : o_t_1;
        float o_r = warp_swap_(o_t, threadIdx.x, opus::number<16>{});
        // 0..>..15, 16..<..31, 32..>..47, 48..<..63
        float o_y = warp_bitonic_merge_sort_combine(o_t, o_r, threadIdx.x, (threadIdx.x / 16) & 1, opus::number<16>{}, opus::number<1>{});
        float o_q = __shfl(o_y, threadIdx.x ^ twi_1_);
        float o_w = warp_swap_(o_q, threadIdx.x, opus::number<16>{});
        // 0..>..15, 16..<..31
        float o_o = warp_bitonic_merge_sort_combine(o_q, o_w, threadIdx.x, (threadIdx.x / 16) & 1, opus::number<16>{}, opus::number<1>{});
        float o_p = __shfl(o_o, threadIdx.x ^ twi_1_);
        float o_z = warp_swap_(o_p, threadIdx.x, opus::number<16>{});
        // 0..>..15,
        float o_n = warp_bitonic_merge_sort_combine(o_p, o_z, threadIdx.x, 0, opus::number<16>{}, opus::number<1>{});
        float pivot = __shfl(o_n, 7);
#else
        auto bitonic_get = [&](float v_, auto is_descending_){
            
            float o_x = warp_bitonic_merge_sort_build_with_early_stop(v_, threadIdx.x, opus::number<64>{}, opus::number<32>{}, opus::number<1>{});
            // descending
            // 0..>..15, 16..<..31, 32..>..47, 48..<..63
            // 0..7=>0..7, 24..31=> 8..15, 32..39=>16..23, 56..63=>24..31
            // 0           16              48              32
            // 
            int m8_gid = threadIdx.x / 8;
            int twi_0_ = m8_gid ^ (m8_gid / 2); // 0,1,2,3 ^ 0,0,1,1 -> 0,1,3,2
            int twi_1_ = twi_0_ * 16;
            float o_t = __shfl(o_x, threadIdx.x ^ twi_1_);
            float o_r = warp_swap_(o_t, threadIdx.x, opus::number<16>{});
            

            // 0..>..15, 16..<..31,
            float o_y = warp_bitonic_merge_sort_combine(o_t, o_r, threadIdx.x, (threadIdx.x / 16) & 1, opus::number<16>{}, opus::number<1>{});
            float o_q = __shfl(o_y, threadIdx.x ^ twi_1_);

            
            float o_w = warp_swap_(o_q, threadIdx.x, opus::number<16>{});
            float o_o = warp_bitonic_merge_sort_combine(o_q, o_w, threadIdx.x, 0, opus::number<16>{}, is_descending_);
            // printf("[%2d] v:%f, o_x:%f, o_t:%f, o_r:%f o_y:%f, o_q:%f, o_w:%f, o_o:%f\n", threadIdx.x, v_, o_x, o_t, o_r, o_y, o_q, o_w, o_o);
            return o_o;
        };

        // o_0: 0..>.16, o_1: 0..<..15
        float o_0 = bitonic_get(s[0], opus::number<1>{});
        float o_1 = bitonic_get(s[1], opus::number<0>{});
        float o_m = ((threadIdx.x / 8) == 0) ? o_0 : o_1;
        float o_t = warp_swap_(o_m, threadIdx.x, opus::number<16>{});
        float o_sorted = warp_bitonic_merge_sort_combine(o_m, o_t, threadIdx.x, 0, opus::number<16>{}, opus::number<1>{});
        float pivot = __shfl(o_sorted, 7);
#endif
        int offset = 0;
        final_expid_vec_t cumsum_cnt{0};
        // 1st
        for(int i = 0; i < final_score_vec; i++)
        {
            int cnt_ = s[i] > pivot ? 1 : 0;
            warp_cumsum(cnt_, opus::number<64>{});
            cnt_ += offset;

            offset        = __builtin_amdgcn_readlane(cnt_, 63);
            cumsum_cnt[i] = cnt_;
        }
        // 2nd
        for(int i = 0; i < final_score_vec; i++)
        {
            int cnt_ = s[i] == pivot ? 1 : 0;
            warp_cumsum(cnt_, opus::number<64>{});
            cnt_ += offset;

            offset        = __builtin_amdgcn_readlane(cnt_, 63);
            cumsum_cnt[i] = s[i] == pivot ? cnt_ : cumsum_cnt[i];
        }

#if AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE
        float topk_vs[final_score_vec];
        int topk_is[final_score_vec];
#if AITER_TOPK_SOFTMAX_GROUP_PERMUTE_SCORE_USE_INLINE_ASM
        {
            int remote_lane_id_0 = (s[0] >= pivot && cumsum_cnt[0] <= topk) ?  ((cumsum_cnt[0] - 1) << 2) : (topk << 2);
            int remote_lane_id_1 = (s[1] >= pivot && cumsum_cnt[1] <= topk) ?  ((cumsum_cnt[1] - 1) << 2) : (topk << 2);
            asm volatile(
                "ds_permute_b32 %[v_topk_v_0], %[v_lane_id_0], %[v_src_v_0]\n"
                "ds_permute_b32 %[v_topk_v_1], %[v_lane_id_1], %[v_src_v_1]\n"
                "ds_permute_b32 %[v_topk_i_0], %[v_lane_id_0], %[v_src_i_0]\n"
                "ds_permute_b32 %[v_topk_i_1], %[v_lane_id_1], %[v_src_i_1]\n"
                "s_waitcnt lgkmcnt(0)\n"
                :
                [v_topk_v_0]"+v"(topk_vs[0]),
                [v_topk_i_0]"+v"(topk_is[0]),
                [v_topk_v_1]"+v"(topk_vs[1]),
                [v_topk_i_1]"+v"(topk_is[1]),
                [v_lane_id_0]"+v"(remote_lane_id_0),
                [v_lane_id_1]"+v"(remote_lane_id_1),
                [v_src_v_0]"+v"(s[0]),
                [v_src_v_1]"+v"(s[1]),
                [v_src_i_0]"+v"(e[0]),
                [v_src_i_1]"+v"(e[1])
                :
                :
            );
        }
#else
        opus::static_for<final_score_vec>([&](auto i_){
            constexpr int i = i_.value;

            int remote_lane_id = (s[i] >= pivot && cumsum_cnt[i] <= topk) ?  ((cumsum_cnt[i] - 1) << 2) : (topk << 2);
            int s_ = __builtin_bit_cast(int, s[i]);
            int e_ = __builtin_bit_cast(int, e[i]);
            topk_vs[i] = __builtin_bit_cast(float,
                    __builtin_amdgcn_ds_permute(remote_lane_id, s_));
            topk_is[i] = __builtin_bit_cast(int,
                    __builtin_amdgcn_ds_permute(remote_lane_id, e_));
            // printf("[%2d:%d] remote:%d valid:%d topk_vs:%f, topk_is:%d (s:%f, e:%d)\n", threadIdx.x, i, remote_lane_id >> 2,  (s[i] >= pivot && cumsum_cnt[i] <= topk)? 1 : 0, 
            //   topk_vs[i],  topk_is[i]  , s[i], e[i]);
        });
#endif
        float topk_v = topk_vs[0] + topk_vs[1];
        int topk_i = topk_is[0] + topk_is[1];

        if(threadIdx.x < topk)
        {
            // A pick with no finite score left weighs zero; with a -inf bias
            // the subtraction is NaN, which would zero the whole row's renorm.
            const bool live = topk_v > -INFINITY;
            if constexpr(isBiased)
            {
                topk_v -= static_cast<float>(correction_bias[topk_i]);
            }
            topk_v = live ? topk_v : 0.0f;
            if(need_renorm)
            {
                sum    = multithread_reduce(topk_v, [&](auto x_, auto y_) { return x_ + y_; }, 8);
                topk_v = sum > 0.0f
                             ? topk_v * routed_scaling_factor * __builtin_amdgcn_rcpf(sum)
                             : 0.0f;
            }
            topk_weights[token_idx * stride_tk + threadIdx.x] = topk_v;
            topk_ids[token_idx * stride_tk + threadIdx.x]     = topk_i;
        }
#else
        for(int i = 0; i < final_score_vec; i++)
        {
            if(s[i] >= pivot && cumsum_cnt[i] <= topk)
            {
                int expert_id_inside_group = threadIdx.x % experts_per_group___;
                final_topk_idx[cumsum_cnt[i] - 1] = e[i] ;
                topk_values[cumsum_cnt[i] - 1] = s[i];
            }
        }

        __syncthreads();

        if(threadIdx.x < topk)
        {
            float topk_v = topk_values[threadIdx.x];
            int topk_i   = final_topk_idx[threadIdx.x];
            // A pick with no finite score left weighs zero; with a -inf bias
            // the subtraction is NaN, which would zero the whole row's renorm.
            const bool live = topk_v > -INFINITY;
            if constexpr(isBiased)
            {
                topk_v -= static_cast<float>(correction_bias[topk_i]);
            }
            topk_v = live ? topk_v : 0.0f;
            if(need_renorm)
            {
                sum    = multithread_reduce(topk_v, [&](auto x_, auto y_) { return x_ + y_; }, 8);
                topk_v = sum > 0.0f
                             ? topk_v * routed_scaling_factor * __builtin_amdgcn_rcpf(sum)
                             : 0.0f;
            }
            topk_weights[token_idx * stride_tk + threadIdx.x] = topk_v;
            topk_ids[token_idx * stride_tk + threadIdx.x]     = topk_i;
        }
#endif
    }
}

// Biased sigmoid grouped top-k for wave32, one token per wave (TPB tokens a
// block), everything in VGPRs. Lane l holds experts [l * EPL, (l + 1) * EPL),
// so each of the NG groups spans 32 / NG lanes and its score (top-2 sum)
// reduces over DPP alone.
// Output matches grouped_topk_kernel bit for bit, tie order included, except
// that picks with no finite score left weigh zero and two groups get their
// full top-2 score (that kernel reduces over a 16-lane group only partly).
template <typename DTYPE_I, int EPL, int NG, int TPB, bool SPLIT_INPUT>
__global__ __launch_bounds__(32 * TPB) void
biased_grouped_topk_w32_kernel(const DTYPE_I* __restrict__ gating_output, // [num_tokens, E]
                               const DTYPE_I* __restrict__ correction_bias, // [E]
                               float* __restrict__ topk_weights,            // [num_tokens, topk]
                               int* __restrict__ topk_ids,                  // [num_tokens, topk]
                               const size_t stride_gating,
                               const size_t stride_tk,
                               const int topk,
                               const int topk_group,
                               const bool need_renorm,
                               const float routed_scaling_factor,
                               const int num_tokens,
                               const int* __restrict__ num_valid_rows,
                               const float split_input_scale)
{
#if !defined(__GFX9__) // wave64 there; the host launches this only at wave32
    constexpr int W = 32;
    using in_t      = typename aiter::hip2opus<DTYPE_I>::type;
    using in_vec_t  = opus::vector_t<in_t, EPL>;
    const int lane  = threadIdx.x % W;
    const int64_t token =
        static_cast<int64_t>(blockIdx.x) * TPB + __builtin_amdgcn_readfirstlane(threadIdx.x / W);
    if(token >= num_tokens)
        return;
    if(is_pad_row(num_valid_rows, token))
    {
        write_pad_row(topk_weights + token * stride_tk, topk_ids + token * stride_tk, topk, lane, W);
        return;
    }

    // Ties follow grouped_topk_kernel at wave32. Its float4 layout puts expert
    // e in lane (e / 4) % 32 at local slot (e / 128) * 4 + e % 4, and its DPP
    // arg-max ranks lanes as legacy_topk_lane_rank without the wave64 bit.
    // Within this lane that is index order on each half of its experts, the
    // upper half first when lane & 2, so the halves are swapped on load and a
    // slot index is the in-lane tie order.
    // A select between the halves became a dynamic index the compiler moved to
    // LDS; an integer blend stays in registers.
    const uint32_t swap_mask = -static_cast<uint32_t>((lane >> 1) & 1);
    auto load = [&](const DTYPE_I* p) {
        constexpr int N = sizeof(in_vec_t) / sizeof(uint32_t);
        struct D
        {
            uint32_t w[N];
        };
        const D d = __builtin_bit_cast(D, reinterpret_cast<const in_vec_t*>(p)[lane]);
        D s;
#pragma unroll
        for(int k = 0; k < N; ++k)
            s.w[k] = d.w[k] ^ ((d.w[k] ^ d.w[k ^ (N / 2)]) & swap_mask);
        return __builtin_bit_cast(in_vec_t, s);
    };
    const DTYPE_I* row = gating_output + token * stride_gating;
    const in_vec_t x = load(row);
    in_vec_t low;
    if constexpr(SPLIT_INPUT)
        low = load(row + W * EPL);
    const in_vec_t b = load(correction_bias);
    auto slot_expert = [](int l, int j) { return l * EPL + (j ^ ((l & 2) << 1)); };
    auto slot_rank   = [&](int j) {
        const int e = slot_expert(lane, j);
        const int v = e >> 2;
        return ((legacy_topk_lane_rank(v & 31) & 31) << kLegacyTopKLocalBits) |
               ((v >> 5) << 2) | (e & 3);
    };
    // Scores are compared as order-preserving integers: integer max/min skip
    // the NaN canonicalization every float max carried. kDead sits below
    // every score, -inf (what a NaN maps to) included.
    constexpr int kDead = INT_MIN;
    auto to_key         = [](float f) {
        const int u = __builtin_bit_cast(int, f);
        return u ^ ((u >> 31) & 0x7fffffff);
    };
    auto to_float = [](int k) { return __builtin_bit_cast(float, k ^ ((k >> 31) & 0x7fffffff)); };
    const int kNegInf = to_key(-INFINITY);
    float sig[EPL];
    int key[EPL], id[EPL];
#pragma unroll
    for(int i = 0; i < EPL; ++i)
    {
        if constexpr(SPLIT_INPUT)
        {
            const float logit = __fmul_rn(__fadd_rn(x[i], low[i]), split_input_scale);
            sig[i] = sigmoid_neg_log2e(logit);
        }
        else
            sig[i] = sigmoid_neg_log2e(x[i]);
        const float s = sig[i] + static_cast<float>(b[i]);
        key[i]        = to_key(::isnan(s) ? -INFINITY : s);
        id[i]         = i;
    }

    if(topk_group < NG)
    {
        // Lane top-2 as a tree, then across the group's lanes.
        auto merge = [](int& a1, int& a2, int b1, int b2) {
            a2 = max(min(a1, b1), max(a2, b2));
            a1 = max(a1, b1);
        };
        int t1[EPL / 2], t2[EPL / 2];
#pragma unroll
        for(int i = 0; i < EPL / 2; ++i)
        {
            t1[i] = max(key[2 * i], key[2 * i + 1]);
            t2[i] = min(key[2 * i], key[2 * i + 1]);
        }
#pragma unroll
        for(int w = EPL / 4; w >= 1; w /= 2)
        {
#pragma unroll
            for(int i = 0; i < w; ++i)
                merge(t1[i], t2[i], t1[i + w], t2[i + w]);
        }
        int m1 = t1[0], m2 = t2[0];
        // A group is W / NG lanes: 4, 8, 16 or 32.
        constexpr int lane_shift = __builtin_ctz(W) - __builtin_ctz(NG);
        merge(m1, m2, aiter_dpp::move_dpp<int, 0xb1>(m1), aiter_dpp::move_dpp<int, 0xb1>(m2));
        merge(m1, m2, aiter_dpp::move_dpp<int, 0x4e>(m1), aiter_dpp::move_dpp<int, 0x4e>(m2));
        if constexpr(lane_shift > 2) // row_xmask:4
            merge(m1, m2, aiter_dpp::move_dpp<int, 0x164>(m1), aiter_dpp::move_dpp<int, 0x164>(m2));
        if constexpr(lane_shift > 3) // row_xmask:8
            merge(m1, m2, aiter_dpp::move_dpp<int, 0x168>(m1), aiter_dpp::move_dpp<int, 0x168>(m2));
        if constexpr(lane_shift > 4)
            merge(m1, m2, warp_permlanex16(m1), warp_permlanex16(m2));
        // + 0 folds -0 into +0, which the float compares here used to equate.
        const float gs = to_float(m1) + to_float(m2) + 0.0f;
        const int gk   = to_key(::isnan(gs) ? -INFINITY : gs);
        const int g    = lane >> lane_shift;
        // Rank among the groups, ties to the lower group: group h outranks g if
        // its key is above gk, or equal with h < g, i.e. above gk - 1. Kept as
        // integer arithmetic; float compares joined by and/or bounced each
        // term through SALU.
        int rank = 0;
#pragma unroll
        for(int h = 0; h < NG; ++h)
            rank += __builtin_amdgcn_readlane(gk, h << lane_shift) > gk + ((h - g) >> 31);
        const bool drop = rank >= topk_group;
#pragma unroll
        for(int i = 0; i < EPL; ++i)
            key[i] = drop ? kDead : key[i];
    }

    // Sort each lane's experts once (descending, ties to the lower slot), so a pick
    // only has to compare lane heads and the winner shifts its list up.
    // Taking the lane maximum every pick instead ran two seven-deep select
    // chains per pick.
    static_assert(EPL == 8, "sorting network is for eight experts per lane");
    constexpr int kNet[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6},
                                 {5, 7}, {1, 2}, {5, 6}, {0, 4}, {3, 7}, {1, 5}, {2, 6},
                                 {1, 4}, {3, 6}, {2, 4}, {3, 5}, {3, 4}};
#pragma unroll
    for(int c = 0; c < 19; ++c)
    {
        const int p = kNet[c][0], q = kNet[c][1];
        // Selects here were turned into exec-masked branches; the keys take
        // max/min (equal on a tie) and the payload an integer blend instead.
        const int swap = -static_cast<int>((key[q] > key[p]) | ((key[q] == key[p]) & (id[q] < id[p])));
        const int kp   = key[p];
        key[p]         = max(kp, key[q]);
        key[q]         = min(kp, key[q]);
        const int ds   = (__builtin_bit_cast(int, sig[p]) ^ __builtin_bit_cast(int, sig[q])) & swap;
        sig[p]         = __builtin_bit_cast(float, __builtin_bit_cast(int, sig[p]) ^ ds);
        sig[q]         = __builtin_bit_cast(float, __builtin_bit_cast(int, sig[q]) ^ ds);
        const int di   = (id[p] ^ id[q]) & swap;
        id[p] ^= di;
        id[q] ^= di;
    }

    auto max_op = [](int a, int c) { return max(a, c); };
    auto min_op = [](int a, int c) { return min(a, c); };
    float sum = 0.0f, out_w = 0.0f;
    int out_id = 0;
    // Lane heads tie across lanes only on exactly equal scores. The first pass
    // takes the lowest tied lane and just records whether that ever happened;
    // a second pass then settles ties by the legacy rank. A per-pick tie
    // branch cost 0.2 us at T=1536.
    auto select = [&](auto by_rank) {
        int k_[EPL], d_[EPL];
        float s_[EPL];
#pragma unroll
        for(int i = 0; i < EPL; ++i)
        {
            k_[i] = key[i];
            s_[i] = sig[i];
            d_[i] = id[i];
        }
        sum           = 0.0f;
        uint32_t ties = 0;
        auto shift    = [&](bool hit) {
#pragma unroll
            for(int i = 0; i < EPL - 1; ++i)
            {
                k_[i] = hit ? k_[i + 1] : k_[i];
                s_[i] = hit ? s_[i + 1] : s_[i];
                d_[i] = hit ? d_[i + 1] : d_[i];
            }
            k_[EPL - 1] = hit ? kDead : k_[EPL - 1];
        };
        // Pick k is slot `slot` and weight `sv` of lane wl, scored wm.
        auto record = [&](int k, int wl, int slot, float sv, int wm) {
            const int wid  = slot_expert(wl, __builtin_amdgcn_readlane(slot, wl));
            const float ws = __builtin_bit_cast(
                float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, sv), wl));
            // A select on wm (a VGPR) became a branch around the readlane.
            const float wk = __builtin_bit_cast(
                float, __builtin_bit_cast(int, ws) & -static_cast<int>(wm > kNegInf));
            out_id = lane == k ? wid : out_id;
            out_w  = lane == k ? wk : out_w;
            sum += wk;
        };
        if constexpr(!by_rank)
        {
            // Without ties the lane matching the maximum is the winner, so it
            // shifts straight off the compare, and recording pick k waits
            // until pick k + 1 is reducing: its ballot, readlanes and scalar
            // work then fill the DPP chain's bubbles instead of stalling it.
            int wm         = wave_reduce<int, decltype(max_op), W>(k_[0], max_op);
            bool match     = k_[0] == wm;
            uint32_t won   = __builtin_amdgcn_ballot_w32(match);
            int won_slot   = d_[0];
            float won_sig  = s_[0];
            shift(match);
            auto book = [&](int k) {
                ties |= won & (won - 1);
                record(k, __builtin_ctz(won), won_slot, won_sig, wm);
            };
            for(int k = 1; k < topk; ++k)
            {
                const int wm_next = wave_reduce<int, decltype(max_op), W>(k_[0], max_op);
                match             = k_[0] == wm_next;
                book(k - 1);
                wm       = wm_next;
                won      = __builtin_amdgcn_ballot_w32(match);
                won_slot = d_[0];
                won_sig  = s_[0];
                shift(match);
            }
            book(topk - 1);
            return ties;
        }
        for(int k = 0; k < topk; ++k)
        {
            const int wm        = wave_reduce<int, decltype(max_op), W>(k_[0], max_op);
            const bool match    = k_[0] == wm;
            const uint32_t tied = __builtin_amdgcn_ballot_w32(match);
            int wl              = __builtin_ctz(tied);
            if constexpr(by_rank)
            {
                if(tied & (tied - 1))
                {
                    const int hr = match ? slot_rank(d_[0]) : INT_MAX;
                    const int r  = wave_reduce<int, decltype(min_op), W>(hr, min_op);
                    wl           = __builtin_ctz(__builtin_amdgcn_ballot_w32(hr == r));
                }
            }
            else
                ties |= tied & (tied - 1);
            record(k, wl, d_[0], s_[0], wm);
            shift(lane == wl);
        }
        return ties;
    };
    if(select(std::false_type{}))
        select(std::true_type{});

    const float scale =
        need_renorm ? (sum > 0.0f ? routed_scaling_factor / sum : 0.0f) : routed_scaling_factor;
    if(lane < topk)
    {
        topk_weights[token * stride_tk + lane] = out_w * scale;
        topk_ids[token * stride_tk + lane]     = out_id;
    }
#endif
}
} // namespace aiter

// The wave32 register paths (topk_reg_kernel at wave32 and topk_reg_mw_kernel)
// have run on gfx1250 only. RDNA GPUs are wave32 too and compile them, but
// keep the LDS kernel until the paths are tested there. Per device, cached by
// get_device_gfx; callers hold a HipDeviceGuard for the input's device.
static bool topk_reg_w32_arch_ok()
{
    const std::string_view gfx = get_device_gfx();
    return gfx == "gfx1250" || gfx == "gfx1250-strict";
}

// Shape and dtype contract of topk_reg_mw_kernel, for the current device. The
// row pitch is the caller's to check; any pointer alignment is fine.
static bool
topk_reg_mw_args_ok(int64_t num_experts, int64_t topk, int64_t gating_dtype, int64_t bias_dtype)
{
    const int64_t waves = num_experts / 128;
    return num_experts == 128 * waves && (waves == 4 || waves == 6 || waves == 7 || waves == 8) &&
           topk >= 1 && topk <= aiter::kTopKRegMwMaxTopK && gating_dtype == AITER_DTYPE_bf16 &&
           (bias_dtype == AITER_DTYPE_bf16 || bias_dtype == AITER_DTYPE_fp32) &&
           get_warp_size_func() == 32 && topk_reg_w32_arch_ok();
}

bool topk_reg_mw_supports(
    int64_t num_experts, int64_t topk, int64_t gating_dtype, int64_t bias_dtype, int64_t device_id)
{
    if(device_id < 0)
        return topk_reg_mw_args_ok(num_experts, topk, gating_dtype, bias_dtype);
    HipDeviceGuard device_guard(static_cast<int>(device_id));
    return topk_reg_mw_args_ok(num_experts, topk, gating_dtype, bias_dtype);
}

#define LAUNCH_KERNEL()                                                        \
    LAUNCHER_TOPK_REG()                                                        \
    AITER_CHECK(!isBiased || correction_bias.dtype() == gating_output.dtype(), \
                "Mixed bias dtype requires the register top-k path");          \
    AITER_CHECK(num_experts % num_expert_group == 0,                           \
                "Unequal expert groups require the register top-k path, but "  \
                "got num_experts=",                                            \
                num_experts,                                                   \
                ", num_expert_group=",                                         \
                num_expert_group);                                             \
    /* The group scores and the group mask read whole vectors, so a vector     \
       must not cross a group boundary. */                                     \
    switch((num_experts / num_expert_group) % 4)                               \
    {                                                                          \
    case 0:                                                                    \
        using vec4_type = opus::vector_t<float, 4>;                            \
        LAUNCHER2(vec4_type)                                                   \
        break;                                                                 \
    case 2:                                                                    \
        using vec2_type = opus::vector_t<float, 2>;                            \
        LAUNCHER2(vec2_type)                                                   \
        break;                                                                 \
    default:                                                                   \
        using vec1_type = opus::vector_t<float, 1>;                            \
        LAUNCHER2(vec1_type)                                                   \
        break;                                                                 \
    }
#define AITER_TOPK_REG_LAUNCH_ONE(EPL)                                               \
            if(experts_per_lane == (EPL))                                            \
            {                                                                        \
                if constexpr(isBiased)                                               \
                {                                                                    \
                    LAUNCHER_topk_reg_kernel(EPL, true, false)                       \
                }                                                                    \
                else if(isSoftmax)                                                   \
                {                                                                    \
                    LAUNCHER_topk_reg_kernel(EPL, false, true)                       \
                }                                                                    \
                else                                                                 \
                {                                                                    \
                    LAUNCHER_topk_reg_kernel(EPL, false, false)                      \
                }                                                                    \
                return;                                                              \
            }

/* Register-resident path, one token per wave (wave64 or wave32). Gates:
 * - no group filter: topk_grp == num_expert_group
 * - num_experts % 4 == 0, so the legacy float4 tie order still describes it
 * - ceil(num_experts / wave size) in AITER_TOPK_REG_LAUNCH_EPLS (wave64) or
 *   AITER_TOPK_REG_LAUNCH_EPLS_W32 (wave32), else LDS; lanes past num_experts
 *   in the last round are masked
 * - topk in [AITER_TOPK_REG_MIN_TOPK, wave size / 2]
 * - wave64, or wave32 on gfx1250 (topk_reg_w32_arch_ok), tested last: the arch
 *   query costs more than the terms above
 */
#define LAUNCHER_TOPK_REG()                                                          \
    {                                                                                \
        constexpr int kMaxExpertsPerLane = aiter::kTopKRegMaxExpertsPerLane;         \
        const int reg_lanes        = static_cast<int>(get_warp_size_func());         \
        const int experts_per_lane = (num_experts + reg_lanes - 1) / reg_lanes;      \
        if(topk_grp == num_expert_group &&                                           \
           (num_experts % 4) == 0 &&                                                 \
           experts_per_lane <= kMaxExpertsPerLane &&                                 \
           topk <= reg_lanes / 2 &&                                                  \
           topk >= AITER_TOPK_REG_MIN_TOPK &&                                        \
           (reg_lanes == 64 || topk_reg_w32_arch_ok()))                              \
        {                                                                            \
            const size_t shared_mem_size =                                           \
                num_experts * sizeof(float) +                                        \
                aiter::kTopKRegCandCap * (sizeof(float) + sizeof(int));              \
            if(reg_lanes == 64)                                                      \
            {                                                                        \
                AITER_TOPK_REG_LAUNCH_EPLS(AITER_TOPK_REG_LAUNCH_ONE)                \
            }                                                                        \
            else                                                                     \
            {                                                                        \
                AITER_TOPK_REG_LAUNCH_EPLS_W32(AITER_TOPK_REG_LAUNCH_ONE)            \
            }                                                                        \
        }                                                                            \
    }

#define LAUNCHER2(VEC_F)                                                                    \
    switch(num_expert_group)                                                                \
    {                                                                                       \
    case 8: LAUNCHER3(VEC_F, 8) break;                                                      \
    case 4: LAUNCHER3(VEC_F, 4) break;                                                      \
    case 2: LAUNCHER3(VEC_F, 2) break;                                                      \
    case 1: LAUNCHER3(VEC_F, 1) break;                                                      \
    default: AITER_CHECK(false, "Unsupported num_expert_group: ", num_expert_group); break; \
    }
#define LAUNCHER3(VEC_F, NUM_GRP)                     \
    switch(need_renorm)                               \
    {                                                 \
    case true: LAUNCHER4(VEC_F, NUM_GRP, true) break; \
    default: LAUNCHER4(VEC_F, NUM_GRP, false)         \
    }

#define LAUNCHER4(VEC_F, NUM_GRP, need_renorm)                                                     \
    if constexpr(isBiased)                                                                         \
    {                                                                                              \
        if(use_opt_sort)                                                                           \
        {                                                                                          \
            LAUNCHER_biased_grouped_topk_opt_sort_kernel(VEC_F, NUM_GRP, need_renorm, true, false) \
        }                                                                                          \
        else                                                                                       \
        {                                                                                          \
            LAUNCHER_biased_grouped_topk_kernel(VEC_F, NUM_GRP, need_renorm, true, false)          \
        }                                                                                          \
    }                                                                                              \
    else                                                                                           \
    {                                                                                              \
        if(isSoftmax)                                                                              \
        {                                                                                          \
            LAUNCHER_grouped_topk_kernel(VEC_F, NUM_GRP, need_renorm, false, true)                 \
        }                                                                                          \
        else                                                                                       \
        {                                                                                          \
            LAUNCHER_grouped_topk_kernel(VEC_F, NUM_GRP, need_renorm, false, false)                \
        }                                                                                          \
    }

#define LAUNCHER_biased_grouped_topk_kernel(VEC_F, NUM_GRP, need_renorm, isBiased, isSoftmax)      \
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "biased_grouped_topk_kernel", [&] {  \
        hipLaunchKernelGGL(                                                                        \
            (aiter::                                                                               \
                 grouped_topk_kernel<scalar_t, VEC_F, NUM_GRP, need_renorm, isBiased, isSoftmax>), \
            dim3(grid),                                                                            \
            dim3(block),                                                                           \
            shared_mem_size,                                                                       \
            stream,                                                                                \
            reinterpret_cast<scalar_t*>(gating_output.data_ptr()),                                                    \
            reinterpret_cast<scalar_t*>(correction_bias.data_ptr()),                                                  \
            reinterpret_cast<float*>(topk_weights.data_ptr()),                                                        \
            reinterpret_cast<int*>(topk_ids.data_ptr()),                                                              \
            stride_gating,                                                                         \
            stride_tk,                                                                             \
            num_experts,                                                                           \
            topk,                                                                                  \
            topk_grp,                                                                              \
            num_tokens,                                                                            \
            routed_scaling_factor,                                                                 \
            aiter::num_valid_rows_ptr(num_valid_rows),                                              \
            1.0f);                                                                                 \
    });

#define LAUNCHER_grouped_topk_kernel(VEC_F, NUM_GRP, need_renorm, isBiased, isSoftmax)             \
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "grouped_topk_kernel", [&] {         \
        hipLaunchKernelGGL(                                                                        \
            (aiter::                                                                               \
                 grouped_topk_kernel<scalar_t, VEC_F, NUM_GRP, need_renorm, isBiased, isSoftmax>), \
            dim3(grid),                                                                            \
            dim3(block),                                                                           \
            shared_mem_size,                                                                       \
            stream,                                                                                \
            reinterpret_cast<scalar_t*>(gating_output.data_ptr()),                                                    \
            nullptr,                                                                               \
            reinterpret_cast<float*>(topk_weights.data_ptr()),                                                        \
            reinterpret_cast<int*>(topk_ids.data_ptr()),                                                              \
            stride_gating,                                                                         \
            stride_tk,                                                                             \
            num_experts,                                                                           \
            topk,                                                                                  \
            topk_grp,                                                                              \
            num_tokens,                                                                            \
            routed_scaling_factor,                                                                 \
            aiter::num_valid_rows_ptr(num_valid_rows),                                              \
            1.0f);                                                                                 \
    });

#define LAUNCHER_biased_grouped_topk_opt_sort_kernel(                             \
    VEC_F, NUM_GRP, need_renorm, isBiased, isSoftmax)                             \
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(                                         \
        gating_output.dtype(), "biased_grouped_topk_opt_sort_kernel", [&] { \
            hipLaunchKernelGGL((aiter::grouped_topk_opt_sort_kernel<scalar_t,     \
                                                                    VEC_F,        \
                                                                    NUM_GRP,      \
                                                                    need_renorm,  \
                                                                    isBiased,     \
                                                                    isSoftmax>),  \
                               dim3(grid),                                        \
                               dim3(block),                                       \
                               shared_mem_size,                                   \
                               stream,                                            \
                               reinterpret_cast<scalar_t*>(gating_output.data_ptr()),                \
                               reinterpret_cast<scalar_t*>(correction_bias.data_ptr()),              \
                               reinterpret_cast<float*>(topk_weights.data_ptr()),                    \
                               reinterpret_cast<int*>(topk_ids.data_ptr()),                          \
                               stride_gating,                                     \
                               stride_tk,                                         \
                               num_experts,                                       \
                               topk,                                              \
                               topk_grp,                                          \
                               num_tokens,                                        \
                               routed_scaling_factor,                             \
                               aiter::num_valid_rows_ptr(num_valid_rows));        \
        });

#define LAUNCHER_topk_reg_kernel(EPL, isBiased, isSoftmax)                                        \
    if(num_experts == (EPL) * reg_lanes)                                                           \
    {                                                                                              \
        LAUNCHER_topk_reg_kernel_stride(EPL, isBiased, isSoftmax, false)                           \
    }                                                                                              \
    else                                                                                           \
    {                                                                                              \
        LAUNCHER_topk_reg_kernel_stride(EPL, isBiased, isSoftmax, true)                            \
    }

#define LAUNCHER_topk_reg_kernel_stride(EPL, isBiased, isSoftmax, maskLastRound)                   \
    if((stride_gating % 2) == 0)                                                                   \
    {                                                                                              \
        LAUNCHER_topk_reg_kernel_row(EPL, isBiased, isSoftmax, true, maskLastRound)                \
    }                                                                                              \
    else                                                                                           \
    {                                                                                              \
        LAUNCHER_topk_reg_kernel_row(EPL, isBiased, isSoftmax, false, maskLastRound)               \
    }

#define LAUNCHER_topk_reg_kernel_row(EPL, isBiased, isSoftmax, rowVec2, maskLastRound)             \
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "topk_reg_kernel", [&] {           \
        auto launch = [&](auto bias_tag) {                                                         \
            using BiasType = decltype(bias_tag);                                                   \
            hipLaunchKernelGGL((aiter::topk_reg_kernel<scalar_t,                                   \
                                                       EPL,                                        \
                                                       isBiased,                                   \
                                                       isSoftmax,                                  \
                                                       rowVec2,                                    \
                                                       maskLastRound,                              \
                                                       BiasType>),                                 \
                               dim3(grid),                                                         \
                               dim3(block),                                                        \
                               shared_mem_size,                                                    \
                               stream,                                                             \
                               reinterpret_cast<scalar_t*>(gating_output.data_ptr()),              \
                               isBiased ? reinterpret_cast<BiasType*>(correction_bias.data_ptr())  \
                                        : nullptr,                                                 \
                               reinterpret_cast<float*>(topk_weights.data_ptr()),                  \
                               reinterpret_cast<int*>(topk_ids.data_ptr()),                        \
                               stride_gating,                                                      \
                               stride_tk,                                                          \
                               num_experts,                                                        \
                               topk,                                                               \
                               num_tokens,                                                         \
                               routed_scaling_factor,                                              \
                               need_renorm,                                                        \
                               aiter::num_valid_rows_ptr(num_valid_rows));                         \
        };                                                                                         \
        if constexpr(isBiased)                                                                     \
        {                                                                                          \
            if(correction_bias.dtype() == AITER_DTYPE_fp32)                                        \
                launch(float{});                                                                   \
            else                                                                                   \
            {                                                                                      \
                AITER_CHECK(correction_bias.dtype() == gating_output.dtype(),                      \
                            "Unsupported mixed router bias dtype");                                \
                launch(scalar_t{});                                                                \
            }                                                                                      \
        }                                                                                          \
        else                                                                                       \
            launch(scalar_t{});                                                                    \
    });

void biased_grouped_topk(const aiter_tensor_t& gating_output,   // [num_tokens, num_experts]
                         const aiter_tensor_t& correction_bias, // [num_expert]
                         const aiter_tensor_t& topk_weights,    // [num_tokens, topk]
                         const aiter_tensor_t& topk_ids,        // [num_tokens, topk]
                         int num_expert_group,
                         int topk_grp,
                         bool need_renorm,
                         const float routed_scaling_factor,
                         std::optional<aiter_tensor_t> num_valid_rows,
                         std::optional<float> split_input_scale)
{
    const bool isBiased = true;
    bool isSoftmax = false;
    const bool split_input = split_input_scale.has_value();
    if(split_input)
        AITER_CHECK(gating_output.dim() == 2, "split input must be a 2-D tensor");
    const int num_tokens = gating_output.size(0);
    const int input_width = gating_output.size(1);
    const int num_experts = split_input ? input_width / 2 : input_width;
    int topk            = topk_ids.size(1);
    size_t stride_gating = gating_output.stride(0);
    size_t stride_tk    = topk_ids.stride(0);
    AITER_CHECK(topk_weights.dtype() == AITER_DTYPE_fp32,
                "topk_weights must be float32");
    AITER_CHECK(topk_ids.dtype() == AITER_DTYPE_i32,
                "topk_ids must be int32");
    AITER_CHECK(gating_output.stride(1) == 1, "gating_output last dimension must be contiguous");
    if(split_input)
        AITER_CHECK(input_width == 512 && stride_gating >= 512 && num_expert_group == 1 &&
                        gating_output.dtype() == AITER_DTYPE_fp32 &&
                        correction_bias.dtype() == AITER_DTYPE_fp32 &&
                        correction_bias.dim() == 1 && correction_bias.size(0) == 256 &&
                        correction_bias.stride(0) == 1,
                    "split input requires fp32 logits [tokens, 512], fp32 bias [256], and one expert group");
    AITER_CHECK(topk_grp >= 1 && topk_grp <= num_expert_group,
                "topk_grp must be in [1, num_expert_group], but got topk_grp=",
                topk_grp,
                ", num_expert_group=",
                num_expert_group);

    HipDeviceGuard device_guard(gating_output.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const bool wave32        = get_warp_size_func() == 32;

    // wave32: one token per wave, eight experts per lane in registers. A group
    // must cover whole lanes, and the rows are read as naturally aligned
    // eight-element vectors (16 B for 16-bit inputs, 32 B for fp32).
    constexpr int W32_EPL = 8;
    const int vec_bytes   = W32_EPL * gating_output.element_size();
    if(wave32 && num_experts == 32 * W32_EPL &&
       num_expert_group <= 8 && 32 % num_expert_group == 0 && topk >= 1 && topk <= 32 &&
       topk <= topk_grp * (num_experts / num_expert_group) &&
       stride_gating % W32_EPL == 0 &&
       reinterpret_cast<uintptr_t>(gating_output.data_ptr()) % vec_bytes == 0 &&
       reinterpret_cast<uintptr_t>(correction_bias.data_ptr()) % vec_bytes == 0 &&
       correction_bias.dtype() == gating_output.dtype())
    {
        if(num_tokens == 0)
            return;
        // Eight tokens a block once that still fills every CU (T=16384:
        // 10.1 -> 8.9 us); fewer tokens spread one a block.
        const bool tpb8 = num_tokens >= 8 * static_cast<int>(get_num_cu_func());
        auto launch = [&](auto ng, auto tpb, auto split) {
            auto launch_typed = [&](auto scalar) {
                using scalar_t = decltype(scalar);
                hipLaunchKernelGGL(
                    (aiter::biased_grouped_topk_w32_kernel<scalar_t, W32_EPL, ng.value, tpb.value, split.value>),
                    dim3((num_tokens + tpb.value - 1) / tpb.value),
                    dim3(32 * tpb.value),
                    0,
                    stream,
                    reinterpret_cast<const scalar_t*>(gating_output.data_ptr()),
                    reinterpret_cast<const scalar_t*>(correction_bias.data_ptr()),
                    reinterpret_cast<float*>(topk_weights.data_ptr()),
                    reinterpret_cast<int*>(topk_ids.data_ptr()),
                    stride_gating,
                    stride_tk,
                    topk,
                    topk_grp,
                    need_renorm,
                    routed_scaling_factor,
                    num_tokens,
                    aiter::num_valid_rows_ptr(num_valid_rows),
                    split_input_scale.value_or(1.0f));
            };
            if constexpr(split.value)
                launch_typed(float{});
            else
                VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "biased_grouped_topk_w32", [&] {
                    launch_typed(scalar_t{});
                });
        };
        auto launch_ng = [&](auto ng, auto split) {
            if(tpb8)
                launch(ng, opus::number<8>{}, split);
            else
                launch(ng, opus::number<1>{}, split);
        };
        if(split_input)
        {
            launch_ng(opus::number<1>{}, opus::number<1>{});
            return;
        }
        constexpr auto no_split = opus::number<0>{};
        switch(num_expert_group)
        {
        case 8: launch_ng(opus::number<8>{}, no_split); break;
        case 4: launch_ng(opus::number<4>{}, no_split); break;
        case 2: launch_ng(opus::number<2>{}, no_split); break;
        default: launch_ng(opus::number<1>{}, no_split); break;
        }
        return;
    }
    if(split_input)
    {
        // get_gpu_arch() queries the driver on every call; the router runs every layer.
        static const bool is_gfx950 = get_gpu_arch() == "gfx950";
        AITER_CHECK(!wave32 && is_gfx950 && topk >= 1 && topk <= 32 &&
                        stride_gating % W32_EPL == 0 &&
                        reinterpret_cast<uintptr_t>(gating_output.data_ptr()) % vec_bytes == 0 &&
                        reinterpret_cast<uintptr_t>(correction_bias.data_ptr()) % vec_bytes == 0,
                    "split input requires the aligned gfx950 or wave32 biased grouped top-k path");
        if(num_tokens == 0)
            return;
        // Reuse the wave64 grouped reduction. Only the logits load differs.
        using vec4 = opus::vector_t<float, 4>;
        const size_t shared_size = (2 * num_experts + num_expert_group) * sizeof(float);
        auto launch = [&](auto renorm) {
            hipLaunchKernelGGL(
                (aiter::grouped_topk_kernel<float, vec4, 1, renorm.value, true, false, true>),
                dim3(num_tokens),
                dim3(64),
                shared_size,
                stream,
                reinterpret_cast<float*>(gating_output.data_ptr()),
                reinterpret_cast<const float*>(correction_bias.data_ptr()),
                reinterpret_cast<float*>(topk_weights.data_ptr()),
                reinterpret_cast<int*>(topk_ids.data_ptr()),
                stride_gating,
                stride_tk,
                num_experts,
                topk,
                topk_grp,
                num_tokens,
                routed_scaling_factor,
                aiter::num_valid_rows_ptr(num_valid_rows),
                split_input_scale.value());
        };
        if(need_renorm)
            launch(std::true_type{});
        else
            launch(std::false_type{});
        return;
    }

    // wave32 without a group filter, E = 128 * waves: a row per workgroup,
    // four experts per lane, one vector load each from the BF16 logits and the
    // BF16 or FP32 bias at any alignment. The pitch must be whole quads, the
    // validated range; other pitches fall through to topk_reg_kernel or LDS
    // below. A BF16-logit, FP32-bias row that fails only the pitch term goes to
    // topk_reg_kernel at E=512/1024 with 4 <= topk <= 16; otherwise (E=768/896,
    // or topk < 4 or 17) it fails the mixed-dtype AITER_CHECK in LAUNCH_KERNEL,
    // as on main.
    // biased_grouped_topk in aiter/ops/topk.py asks topk_reg_mw_supports,
    // the same topk_reg_mw_args_ok, and applies the same pitch term, so rows the
    // Triton kernel takes stay on it (test_exact_sigmoid_topk_matches_torch
    // relies on that, pitch E + 17).
    const int mw_waves      = num_experts / 128;
    const bool mw_bias_fp32 = correction_bias.dtype() == AITER_DTYPE_fp32;
    if(wave32 && topk_grp == num_expert_group && stride_gating % 4 == 0 &&
       topk_reg_mw_args_ok(num_experts, topk, gating_output.dtype(), correction_bias.dtype()))
    {
        if(num_tokens == 0)
            return;
        auto launch = [&](auto waves, auto bias_tag) {
            using BiasType = decltype(bias_tag);
            hipLaunchKernelGGL((aiter::topk_reg_mw_kernel<hip_bfloat16, waves.value, BiasType>),
                               dim3(num_tokens),
                               dim3(waves.value * 32),
                               0,
                               stream,
                               reinterpret_cast<const hip_bfloat16*>(gating_output.data_ptr()),
                               reinterpret_cast<const BiasType*>(correction_bias.data_ptr()),
                               reinterpret_cast<float*>(topk_weights.data_ptr()),
                               reinterpret_cast<int*>(topk_ids.data_ptr()),
                               stride_gating,
                               stride_tk,
                               topk,
                               routed_scaling_factor,
                               need_renorm,
                               aiter::num_valid_rows_ptr(num_valid_rows));
        };
        auto launch_bias = [&](auto waves) {
            if(mw_bias_fp32)
                launch(waves, float{});
            else
                launch(waves, hip_bfloat16{});
        };
        switch(mw_waves)
        {
        case 4: launch_bias(opus::number<4>{}); break;
        case 6: launch_bias(opus::number<6>{}); break;
        case 7: launch_bias(opus::number<7>{}); break;
        case 8: launch_bias(opus::number<8>{}); break;
        default: AITER_CHECK(false, "topk_reg_mw_kernel: unsupported waves ", mw_waves); break;
        }
        return;
    }

    // TODO: expand usage in the future
    // bool use_opt_sort = false;
    bool use_opt_sort = (topk == 8) && (num_expert_group == 8) && (num_experts == 256) &&
                        (topk_grp == 4) && (isBiased == true) && !wave32;

    // No tokens (for example an idle data-parallel rank): a zero-size grid is an invalid launch.
    if(num_tokens == 0)
        return;

    dim3 grid(num_tokens);
    dim3 block(get_warp_size_func());
    size_t shared_mem_size =
        (2 * num_experts * sizeof(float) + num_expert_group * sizeof(float)); // additional buf for sig_scores
    shared_mem_size += !use_opt_sort
                           ? 0
                           : (num_expert_group * sizeof(int) /*group_map_idx*/
                              + topk * sizeof(int)           /*idx+weight*/
                              + topk * sizeof(float)         /*idx+weight*/
                              //   + num_experts * sizeof(float)                         /*bias*/
                              + (topk > topk_grp ? topk : topk_grp) * sizeof(int)   /* sort_k*/
                              + (topk > topk_grp ? topk : topk_grp) * sizeof(float) /* sort_v*/
                              //    + 64 / num_expert_group * sizeof(float) /* for sorting */
                             );

    LAUNCH_KERNEL()
}

void grouped_topk(const aiter_tensor_t& gating_output, // [num_tokens, num_experts]
                  const aiter_tensor_t& topk_weights,  // [num_tokens, topk]
                  const aiter_tensor_t& topk_ids,      // [num_tokens, topk]
                  int num_expert_group,
                  int topk_grp,
                  bool need_renorm,
                  bool is_softmax,
                  const float routed_scaling_factor,
                  std::optional<aiter_tensor_t> num_valid_rows)
{
    const bool isBiased  = false;
    bool isSoftmax       = is_softmax;
    int num_tokens       = gating_output.size(0);
    int num_experts      = gating_output.size(1);
    int topk             = topk_ids.size(1);
    size_t stride_gating = gating_output.stride(0);
    size_t stride_tk     = topk_ids.stride(0);
    const aiter_tensor_t& correction_bias = topk_ids;
    AITER_CHECK(topk_weights.dtype() == AITER_DTYPE_fp32,
                "topk_weights must be float32");
    AITER_CHECK(topk_ids.dtype() == AITER_DTYPE_i32,
                "topk_ids must be int32");
    AITER_CHECK(gating_output.stride(1) == 1, "gating_output last dimension must be contiguous");
    AITER_CHECK(topk_grp >= 1 && topk_grp <= num_expert_group,
                "topk_grp must be in [1, num_expert_group], but got topk_grp=",
                topk_grp,
                ", num_expert_group=",
                num_expert_group);

    // TODO: expand usage in the future
    bool use_opt_sort = false;

    // No tokens (for example an idle data-parallel rank): a zero-size grid is an invalid launch.
    if(num_tokens == 0)
        return;

    dim3 grid(num_tokens);
    dim3 block(get_warp_size_func());
    size_t shared_mem_size = (num_experts * sizeof(float) + (num_expert_group + 1) * sizeof(float) +
                              topk * sizeof(int) + topk * sizeof(float) + 255) &
                             ~255;

    HipDeviceGuard device_guard(gating_output.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    LAUNCH_KERNEL()
}

#undef LAUNCHER_topk_reg_kernel_row
#undef LAUNCHER_topk_reg_kernel
#undef AITER_TOPK_REG_LAUNCH_ONE
#undef LAUNCHER_TOPK_REG
#undef LAUNCHER4
#undef LAUNCHER3
#undef LAUNCHER2
#undef LAUNCH_KERNEL
