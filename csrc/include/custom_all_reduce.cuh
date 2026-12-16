#pragma once
/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (C) 2024-2026, The vLLM team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "aiter_hip_common.h"
#include "hip_float8.h"
#include "mx_quant_utils.h"
#include "opus/opus.hpp"
#include "quant_amax_floor.h"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace aiter {

// Selects which input dim is the scatter dim for reduce_scatter.
// Python framework collapses the tensor to one of these canonical shapes:
//   kFirst : input flattened to (k,)             ; only `k` used (= numel)
//   kLast  : input reshaped  to (n, k)           ; `m=0`, n/k used
//   kMid   : input reshaped  to (m, n, k)        ; all three used
// In all cases `n` (or `k` for kFirst) is the INPUT dim length; output's
// corresponding dim = input_dim / ngpus.
enum class ReduceScatterSplitDim : int { kFirst = 0, kLast = 1, kMid = 2 };

constexpr int kMaxBlocks = 80;
// note: we don't want to use atomics for signals because peer atomics are no
// supported on PCIe links
struct Signal
{
    alignas(128) uint32_t start[kMaxBlocks][8];
    alignas(128) uint32_t end[kMaxBlocks][8];
    alignas(128) uint32_t _flag[kMaxBlocks]; // incremental flags for each rank
};

#ifdef USE_ROCM
struct __align__(16) RankData
{
    const void* ptrs[8];
};
#else
struct __align__(16) RankData
{
    const void* __restrict__ ptrs[8];
};
#endif

struct __align__(16) RankSignals
{
#ifndef USE_ROCM
    volatile
#endif
        Signal* signals[8];
};

#define DINLINE __device__ __forceinline__

// scalar cast functions
template <typename inp_dtype>
DINLINE opus::fp32_t upcast_s(inp_dtype val)
{ return opus::cast<opus::fp32_t>(val); }

template <>
DINLINE opus::fp32_t upcast_s<opus::fp32_t>(opus::fp32_t val)
{ return val; }

template <typename out_dtype>
DINLINE out_dtype downcast_s(opus::fp32_t val)
{ return opus::cast<out_dtype>(val); }

template <>
DINLINE opus::fp32_t downcast_s<opus::fp32_t>(opus::fp32_t val)
{ return val; }

// scalar add functions
// for some reason when compiling with Pytorch, the + operator for half and
// bfloat is disabled so we call the intrinsics directly
template <typename T, int N>
DINLINE opus::vector_t<T, N>& packed_assign_add(opus::vector_t<T, N>& a, opus::vector_t<T, N> b)
{
    if constexpr(std::is_same<T, opus::fp32_t>::value)
    {
        a += b;
    }
    else
    {
#pragma unroll
        for(int i = 0; i < N; i++)
        {
            a[i] = downcast_s<T>(upcast_s(a[i]) + upcast_s(b[i]));
        }
    }
    return a;
}

// not support fp8 pack convert
template <typename V, std::enable_if_t<opus::is_vector_v<V>, bool> = true>
DINLINE auto upcast(V val) -> opus::vector_t<float, opus::vector_traits<V>::size()>
{
    using T         = typename opus::vector_traits<V>::dtype;
    constexpr int N = opus::vector_traits<V>::size();
    if constexpr(std::is_same<T, opus::fp32_t>::value)
    {
        return val;
    }
    else
    {
        opus::vector_t<float, N> out;
#pragma unroll
        for(int i = 0; i < N; i++)
        {
            out[i] = upcast_s(val[i]);
        }
        return out;
    }
}

template <typename O, typename V, std::enable_if_t<opus::is_vector_v<V>, bool> = true>
DINLINE O downcast(V val)
{
    using T         = typename opus::vector_traits<O>::dtype;
    constexpr int N = opus::vector_traits<O>::size();
    if constexpr(std::is_same<T, float>::value)
    {
        return val;
    }
    else
    {
        O out;
#pragma unroll
        for(int i = 0; i < N; i++)
        {
            out[i] = downcast_s<T>(val[i]);
        }
        return out;
    }
}

// This function is meant to be used as the first synchronization in the all
// reduce kernel. Thus, it doesn't need to make any visibility guarantees for
// prior memory accesses. Note: volatile writes will not be reordered against
// other volatile writes.
template <int ngpus>
DINLINE void start_sync(const RankSignals& sg,
#ifndef USE_ROCM
                        volatile
#endif
                        Signal* self_sg,
                        int rank)
{
#ifdef USE_ROCM
    uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
    if(threadIdx.x < ngpus)
    {
        // simultaneously write to the corresponding flag of all ranks.
        // Latency = 1 p2p write
        __scoped_atomic_store_n(&sg.signals[threadIdx.x]->start[blockIdx.x][rank],
                                flag,
                                __ATOMIC_RELAXED,
                                __MEMORY_SCOPE_SYSTEM);
        // wait until we got true from all ranks
        while(__scoped_atomic_load_n(&self_sg->start[blockIdx.x][threadIdx.x],
                                     __ATOMIC_RELAXED,
                                     __MEMORY_SCOPE_SYSTEM) < flag)
            ;
    }
    __syncthreads();
    // use one thread to update flag
    if(threadIdx.x == 0)
        self_sg->_flag[blockIdx.x] = flag;
#else
    if(threadIdx.x < ngpus)
    {
        // reset flag for next time
        self_sg->end[blockIdx.x][threadIdx.x] = 0;
        // simultaneously write to the corresponding flag of all ranks.
        // Latency = 1 p2p write
        sg.signals[threadIdx.x]->start[blockIdx.x][rank] = 1;
        // wait until we got true from all ranks
        while(!self_sg->start[blockIdx.x][threadIdx.x])
            ;
    }
    __syncthreads();
#endif
}

// This function is meant to be used as the second or the final synchronization
// barrier in the all reduce kernel. If it's the final synchronization barrier,
// we don't need to make any visibility guarantees for prior memory accesses.
template <int ngpus, bool final_sync = false>
DINLINE void end_sync(const RankSignals& sg,
#ifndef USE_ROCM
                      volatile
#endif
                      Signal* self_sg,
                      int rank)
{
#ifdef USE_ROCM
    __syncthreads();
    // eliminate the case that prior writes are not visible after signals become
    // visible. Note that I did not managed to make this happen through a lot of
    // testing. Might be the case that hardware provides stronger guarantee than
    // the memory model.
    uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
    if(threadIdx.x < ngpus)
    {
        // simultaneously write to the corresponding flag of all ranks.
        // Latency = 1 p2p write
        __scoped_atomic_store_n(&sg.signals[threadIdx.x]->end[blockIdx.x][rank],
                                flag,
                                final_sync ? __ATOMIC_RELAXED : __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_SYSTEM);
        // wait until we got true from all ranks
        while(__scoped_atomic_load_n(&self_sg->end[blockIdx.x][threadIdx.x],
                                     __ATOMIC_RELAXED,
                                     __MEMORY_SCOPE_SYSTEM) < flag)
            ;
        // Pair with the peer's release once, after the flag is observed.
        if constexpr(!final_sync)
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    // use one thread to update flag
    if(threadIdx.x == 0)
        self_sg->_flag[blockIdx.x] = flag;
#else
    __syncthreads();
    // eliminate the case that prior writes are not visible after signals become
    // visible. Note that I did not managed to make this happen through a lot of
    // testing. Might be the case that hardware provides stronger guarantee than
    // the memory model.
    if constexpr(!final_sync)
        __threadfence_system();
    if(threadIdx.x < ngpus)
    {
        // reset flag for next time
        self_sg->start[blockIdx.x][threadIdx.x] = 0;
        // simultaneously write to the corresponding flag of all ranks.
        // Latency = 1 p2p write
        sg.signals[threadIdx.x]->end[blockIdx.x][rank] = 1;
        // wait until we got true from all ranks
        while(!self_sg->end[blockIdx.x][threadIdx.x])
            ;
    }
    if constexpr(!final_sync)
        __syncthreads();
#endif
}

template <typename P, int ngpus, typename A>
DINLINE P packed_reduce(const P* ptrs[], int idx)
{
    A tmp = upcast(ptrs[0][idx]);
#pragma unroll
    for(int i = 1; i < ngpus; i++)
    {
        packed_assign_add<typename opus::vector_traits<A>::dtype, opus::vector_traits<A>::size()>(
            tmp, upcast(ptrs[i][idx]));
    }
    return downcast<P>(tmp);
}

template <typename T, int ngpus, bool is_broadcast_reg_outptr = false>
__global__ void __launch_bounds__(512, 1) cross_device_reduce_1stage_naive(RankData* _input_dp,
                                                                           RankData* _output_dp,
                                                                           RankSignals sg,
#ifndef USE_ROCM
                                                                           volatile
#endif
                                                                           Signal* self_sg,
                                                                           T* __restrict__ result,
                                                                           int rank,
                                                                           int size)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    // note: we don't reorder the address so the accumulation order is the same
    // for all ranks, ensuring bitwise identical results
    auto dp = *_input_dp;
    start_sync<ngpus>(sg, self_sg, rank);
    // do the actual reduction
    for(int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size; idx += gridDim.x * blockDim.x)
    {
        ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// Meta buffer layout: [Signal][LL / LL128 scratch][tmp]. The LL kernels write
// into peers' scratch without a barrier, while the 2-stage kernels have no
// final barrier, so peers may still read their tmp when the next LL kernel
// starts. The two regions must not overlap.
constexpr int    kLLMaxRanks       = 8;      // gfx9 supports up to 8 ranks
constexpr size_t kLLPocSlotCapPk   = 16384;  // per-rank slot cap in 8B packets (<=128KB msg)
// LL sub-region size: 2 banks * ngpus * slotCap * 16B, sized for kLLMaxRanks
// so the LL128 sub-region can start after it at a fixed offset.
constexpr size_t kLLPocRegionBytes =
    (size_t)2 * kLLMaxRanks * kLLPocSlotCapPk * sizeof(uint4);
// Max message (bytes) the LL128 fast path serves; bounds its scratch. The
// dispatch sends at most 896 KB (gfx942 TP2).
constexpr size_t kLL128PocCapBytes = (size_t)1024 * 1024;
// Per-rank LL128 slot stride in uint32 words, sized for kLL128PocCapBytes so
// that consecutive calls of different sizes never overlap a peer's unread slots.
constexpr int    kLL128SlotStride = (int)((kLL128PocCapBytes + 239) / 240) * 128 * 2 / 4;
// LL128 sub-region: 2 banks * ngpus * kLL128SlotStride words.
constexpr size_t kLLScratchBytes =
    kLLPocRegionBytes + (size_t)2 * kLLMaxRanks * kLL128SlotStride * sizeof(uint32_t);
static_assert(kLLScratchBytes % 16 == 0, "tmp buffer must stay 16B aligned");

template <typename P>
#ifdef USE_ROCM
DINLINE P* get_tmp_buf(Signal* sg)
{
#else
DINLINE P* get_tmp_buf(volatile Signal* sg)
{
#endif
    return (P*)((char*)(((Signal*)sg) + 1) + kLLScratchBytes);
}

// HAS_RESIDUAL adds residual (identical on every rank) to the reduced value
// after it has rounded to T, matching all-reduce followed by a separate add.
template <typename T, int ngpus, bool is_broadcast_reg_outptr = false, bool HAS_RESIDUAL = false>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage_naive(RankData* _input_dp,
                                     RankData* _output_dp,
                                     RankSignals sg,
#ifndef USE_ROCM
                                     volatile
#endif
                                     Signal* self_sg,
                                     T* __restrict__ result,
                                     int rank,
                                     int size,
                                     const T* __restrict__ residual = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int tid                 = blockIdx.x * blockDim.x + threadIdx.x;
    int stride              = gridDim.x * blockDim.x;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int part                = size / ngpus;
    int start               = rank * part;
    int end                 = rank == ngpus - 1 ? size : start + part;
    int largest_part        = part + size % ngpus;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        int target = (rank + i) % ngpus;
        // Keep the sum order independent of the reduce-scatter owner.
        ptrs[i]    = (const P*)_input_dp->ptrs[i];
        tmps[i]    = get_tmp_buf<P>(sg.signals[target]);
    }
    auto tmp_out = tmps[0];
    start_sync<ngpus>(sg, self_sg, rank);
    // stage 1: reduce scatter
    for(int idx = start + tid; idx < end; idx += stride)
    {
        tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
    }
    end_sync<ngpus>(sg, self_sg, rank);

    // stage 2: allgather. Note: it's important to match the tid between
    // the two stages, because visibility across devices is only guaranteed
    // between threads that have the same tid. If thread i computes the sum of
    // start + i in the first stage, then thread i also gathers start + i from all
    // ranks.
    for(int idx = tid; idx < largest_part; idx += stride)
    {
#pragma unroll
        for(int i = 0; i < ngpus; i++)
        {
            int gather_from_rank = ((rank + i) % ngpus);
            if(gather_from_rank == ngpus - 1 || idx < part)
            {
                int dst_idx = gather_from_rank * part + idx;
                P reduced   = tmps[i][idx];
                if constexpr(HAS_RESIDUAL)
                    packed_assign_add<T, pack_size>(reduced, ((const P*)residual)[dst_idx]);
                ((P*)result)[dst_idx] = reduced;
            }
        }
    }
}

#define THREAD_NUM 512

// HAS_RESIDUAL: see cross_device_reduce_2stage_naive.
template <typename T, int ngpus, bool is_broadcast_reg_outptr = false, bool HAS_RESIDUAL = false>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _input_dp,
                               RankData* _output_dp,
                               RankSignals sg,
#ifndef USE_ROCM
                               volatile
#endif
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size,
                               const T* __restrict__ residual = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;

    constexpr int tnum_gpu = THREAD_NUM / ngpus;
    // note: we don't reorder the address so the accumulation order is the same
    // for all ranks, ensuring bitwise identical results
    auto dp     = *_input_dp;
    // When ngpus does not divide THREAD_NUM (e.g. 6), the last THREAD_NUM %
    // ngpus threads get warp_id == ngpus: they only join the barriers.
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;

    // --- double buffer: tmp_smem[0] and tmp_smem[1] ---
    __shared__ P tmp_smem[2][tnum_gpu * ngpus];

    const int step  = gridDim.x * tnum_gpu;
    const int start = blockIdx.x * tnum_gpu + lane_id;

    start_sync<ngpus>(sg, self_sg, rank);

    // --- compute uniform iteration count (to keep barriers well-formed) ---
    const int first = blockIdx.x * tnum_gpu;
    int iters       = 0;
    {
        int rem = size - first;
        iters   = rem > 0 ? (rem + step - 1) / step : 0;
    }

    // -------------------------------
    // fill buffer 0
    // -------------------------------
    int buf  = 0;
    int idx0 = start;

    if(warp_id < ngpus && idx0 < size)
    {
        P val                                       = ((const P**)&dp.ptrs[0])[warp_id][idx0];
        tmp_smem[buf][warp_id * tnum_gpu + lane_id] = val;
    }
    __syncthreads();

    for(int it = 0; it < iters; ++it)
    {
        const int cur_idx  = idx0 + it * step;
        const int next_idx = cur_idx + step;
        const int next_buf = buf ^ 1;

        // =======================================================
        // 1. Warp 0 REDUCES current buffer
        // =======================================================
        if(warp_id == 0 && cur_idx < size)
        {
            // GPU 0 contribution
            P v0 = tmp_smem[buf][0 * tnum_gpu + lane_id];

            A acc;
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] = upcast_s(v0[j]);

            // GPUs 1..(ngpus-1)
#pragma unroll
            for(int g = 1; g < ngpus; ++g)
            {
                P vg = tmp_smem[buf][g * tnum_gpu + lane_id];
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                    acc[j] += upcast_s(vg[j]);
            }

            if constexpr(HAS_RESIDUAL)
            {
                // Round the reduced value to T before the add, like the
                // 2-stage kernels and all-reduce followed by a separate add.
                P res = ((const P*)residual)[cur_idx];
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                    acc[j] = upcast_s(downcast_s<T>(acc[j])) + upcast_s(res[j]);
            }

            // store result
            P out;
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                out[j] = downcast_s<T>(acc[j]);

            ((P*)result)[cur_idx] = out;
        }

        // =======================================================
        // 2. ALL warps prefetch NEXT buffer
        //    (including warp 0; safe to issue after reduction)
        // =======================================================
        if(warp_id < ngpus && next_idx < size)
        {
            P nxt = ((const P**)&dp.ptrs[0])[warp_id][next_idx];
            tmp_smem[next_buf][warp_id * tnum_gpu + lane_id] = nxt;
        }

        __syncthreads();

        buf = next_buf;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// HAS_RESIDUAL: see cross_device_reduce_2stage_naive.
template <typename T,
          int ngpus,
          bool is_broadcast_reg_outptr = false,
          bool has_tail                = false,
          bool HAS_RESIDUAL            = false>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage(RankData* _input_dp,
                               RankData* _output_dp,
                               RankSignals sg,
#ifndef USE_ROCM
                               volatile
#endif
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size,
                               const T* __restrict__ residual = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int warp_id             = threadIdx.x / tnum_gpu;
    int lane_id             = threadIdx.x % tnum_gpu;
    int tid                 = blockIdx.x * tnum_gpu + lane_id;
    int stride              = gridDim.x * tnum_gpu;
    int part                = size / ngpus;
    int start               = rank * part;
    int end                 = rank == ngpus - 1 ? size : start + part;
    int largest_part        = part + size % ngpus;
    __shared__ T tmp_smem[tnum_gpu * ngpus * pack_size];
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        int target = (rank + i) % ngpus;
        // Keep the sum order independent of the reduce-scatter owner.
        ptrs[i]    = (const P*)_input_dp->ptrs[i];
        tmps[i]    = get_tmp_buf<P>(sg.signals[target]);
    }
    auto tmp_out = tmps[0];
    start_sync<ngpus>(sg, self_sg, rank);
    // stage 1: reduce scatter. The optimized dispatch has equal rank partitions.
    int loop_end = end;
    if constexpr(has_tail)
    {
        loop_end -= (end - start) % tnum_gpu;
    }
    int idx = start + tid;
    for(; idx < loop_end; idx += stride)
    {
        *(reinterpret_cast<P*>(&tmp_smem[0]) + threadIdx.x) = ptrs[warp_id][idx];
        __syncthreads();
        // cal add in first 64 threads
        if(warp_id == 0)
        {
            A add_reg;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                add_reg[i] = upcast_s(tmp_smem[pack_size * threadIdx.x + i]);
            }
            constexpr int smem_gpu_loop_stride = tnum_gpu * pack_size;
#pragma unroll
            for(int i = 1; i < ngpus; ++i)
            {
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                {
                    add_reg[j] +=
                        upcast_s(tmp_smem[i * smem_gpu_loop_stride + pack_size * threadIdx.x + j]);
                }
            }
            P write_reg;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                write_reg[i] = downcast_s<T>(add_reg[i]);
            }
            tmp_out[idx - start] = write_reg;
        }
        __syncthreads();
    }
    if constexpr(has_tail)
    {
        // Preserve the full-tile loop and its barriers. The remaining packs are
        // reduced by their original owner threads without shared memory.
        if(warp_id == 0 && idx < end)
        {
            tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
        }
    }
    end_sync<ngpus>(sg, self_sg, rank);

    // stage 2: allgather. Note: it's important to match the tid between
    // the two stages, because visibility across devices is only guaranteed
    // between threads that have the same tid. If thread i computes the sum of
    // start + i in the first stage, then thread i also gathers start + i from all
    // ranks.
    for(int idx = tid; idx < largest_part; idx += stride)
    {
        int dst_idx = (warp_id + rank) % ngpus * part + idx;
        P reduced   = tmps[warp_id][idx];
        if constexpr(HAS_RESIDUAL)
            packed_assign_add<T, pack_size>(reduced, ((const P*)residual)[dst_idx]);
        ((P*)result)[dst_idx] = reduced;
    }
}

// HAS_RESIDUAL: see cross_device_reduce_2stage_naive; the reducing rank adds it
// before sending.
template <typename T, int ngpus, bool is_broadcast_reg_outptr = false, bool HAS_RESIDUAL = false>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage_write_mode(RankData* _input_dp,
                                          RankData* _output_dp,
                                          RankSignals sg,
#ifndef USE_ROCM
                                          volatile
#endif
                                          Signal* self_sg,
                                          T* __restrict__ result,
                                          int rank,
                                          int size,
                                          const T* __restrict__ residual = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    __shared__ T tmp_smem[tnum_gpu * ngpus * pack_size];
    __shared__ T res_smem[tnum_gpu * pack_size];
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;
    int tid     = blockIdx.x * tnum_gpu + lane_id;
    int stride  = gridDim.x * tnum_gpu;
    int part    = size / ngpus;
    P* output_ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    if(is_broadcast_reg_outptr)
    {
#pragma unroll
        for(int i = 0; i < ngpus; i++)
        {
            output_ptrs[i] = (P*)_output_dp->ptrs[i];
        }
    }
    const P* input_ptr = (const P*)_input_dp->ptrs[rank];
    auto tmp_out       = tmps[rank];
    int stage3_offset  = size;

    // stage1: write local rank data to remote rank
    int start = warp_id * part;
    int end   = warp_id == ngpus - 1 ? size : start + part;
    for(int idx = start + tid; idx < end; idx += stride)
    {
        tmps[warp_id][rank * part + idx - start] = input_ptr[idx];
    }
    end_sync<ngpus>(sg, self_sg, rank);

    // stage 2: reduce scatter & write result to remote rank
    end = rank != ngpus - 1 ? part : size - part * (ngpus - 1);
    // Uniform trip count, see cross_device_reduce_2stage.
    int loop_end = (end + stride - 1) / stride * stride;
    for(int idx = tid; idx < loop_end; idx += stride)
    {
        bool active = idx < end;
        if(active)
            *(reinterpret_cast<P*>(&tmp_smem[0]) + threadIdx.x) = tmp_out[warp_id * part + idx];
        __syncthreads();
        // cal add in first 64 threads
        if(warp_id == 0 && active)
        {
            A add_reg;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                add_reg[i] = upcast_s(tmp_smem[pack_size * threadIdx.x + i]);
            }
            constexpr int smem_gpu_loop_stride = tnum_gpu * pack_size;
#pragma unroll
            for(int i = 1; i < ngpus; ++i)
            {
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                {
                    add_reg[j] +=
                        upcast_s(tmp_smem[i * smem_gpu_loop_stride + pack_size * threadIdx.x + j]);
                }
            }
            P write_reg;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                write_reg[i] = downcast_s<T>(add_reg[i]);
            }
            if constexpr(HAS_RESIDUAL)
                packed_assign_add<T, pack_size>(write_reg, ((const P*)residual)[rank * part + idx]);
            *(reinterpret_cast<P*>(&res_smem[0]) + lane_id) = write_reg;
        }
        __syncthreads();
        if(!active)
            continue;
        // send data to remote rank
        if(is_broadcast_reg_outptr)
        {
            P temp_val    = *(reinterpret_cast<P*>(&res_smem[0]) + lane_id);
            auto src_addr = (reinterpret_cast<int*>(&temp_val));
            auto dst_addr = (reinterpret_cast<int*>(&output_ptrs[warp_id][rank * part + idx]));
            __builtin_nontemporal_store(*src_addr, dst_addr);
            __builtin_nontemporal_store(*(src_addr + 1), dst_addr + 1);
            __builtin_nontemporal_store(*(src_addr + 2), dst_addr + 2);
            __builtin_nontemporal_store(*(src_addr + 3), dst_addr + 3);
        }
        else
        {
            tmps[warp_id][rank * part + idx + stage3_offset] =
                *(reinterpret_cast<P*>(&res_smem[0]) + lane_id);
        }
    }
    end_sync<ngpus>(sg, self_sg, rank);

    if(!is_broadcast_reg_outptr)
    {
        // stage 3: get the output from tmp_buffer
        end = warp_id == ngpus - 1 ? size : start + part;
        for(int idx = start + tid; idx < end; idx += stride)
        {
            ((P*)result)[idx] = tmp_out[idx + stage3_offset];
        }
    }
}

/*
 * naive allgather
 * for case: input(1345,)
 * */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) allgather_naive(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int size)
{
    constexpr int tnum_gpu = THREAD_NUM / ngpus;
    int warp_id            = threadIdx.x / tnum_gpu;
    int lane_id            = threadIdx.x % tnum_gpu;
    int tid                = blockIdx.x * tnum_gpu + lane_id;
    int stride             = gridDim.x * tnum_gpu;
    const T* ptrs[ngpus];

#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const T*)_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = tid; idx < size; idx += stride)
    {
        int write_idx     = warp_id * size + idx;
        result[write_idx] = ptrs[warp_id][idx];
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) allgather_vec(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int size)
{
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    int warp_id             = threadIdx.x / tnum_gpu;
    int lane_id             = threadIdx.x % tnum_gpu;
    int tid                 = blockIdx.x * tnum_gpu + lane_id;
    int stride              = gridDim.x * tnum_gpu;
    const P* ptrs[ngpus];

#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = tid; idx < size; idx += stride)
    {
        int write_idx                                   = warp_id * size + idx;
        *(reinterpret_cast<P*>(&result[0]) + write_idx) = ptrs[warp_id][idx];
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// Up to this many tensors gathered by one allgatherv launch.
constexpr int kAllGatherVMax = 4;

// One launch, one rank barrier, for the first-dim all-gather of several
// tensors whose row counts may differ per rank. Rank w holds `rows[w]` rows of
// every tensor; tensor t's rows are `row_bytes[t]` bytes, read at `in_off[t]`
// past rank w's `dp[t]` pointer and written to the contiguous `out[t]` from
// row `row_start[w]`.
struct AllGatherVArgs
{
    const RankData* dp[kAllGatherVMax];
    int64_t in_off[kAllGatherVMax];
    uint8_t* out[kAllGatherVMax];
    int64_t row_bytes[kAllGatherVMax];
    int64_t rows[8];
    int64_t row_start[8];
    int n;
};

template <int ngpus>
__global__ void __launch_bounds__(512, 1)
    allgatherv(AllGatherVArgs args, RankSignals sg, Signal* self_sg, int rank)
{
    using P                = opus::vector_t<uint32_t, 4>;
    constexpr int tnum_gpu = THREAD_NUM / ngpus;
    int warp_id            = threadIdx.x / tnum_gpu;
    int lane_id            = threadIdx.x % tnum_gpu;
    int tid                = blockIdx.x * tnum_gpu + lane_id;
    int stride             = gridDim.x * tnum_gpu;
    start_sync<ngpus>(sg, self_sg, rank);

    for(int t = 0; t < args.n; ++t)
    {
        const int64_t row_bytes = args.row_bytes[t];
        // Under 2 GiB a rank (checked on the host), so 32-bit indices.
        const int bytes = static_cast<int>(args.rows[warp_id] * row_bytes);
        const uint8_t* src =
            static_cast<const uint8_t*>(args.dp[t]->ptrs[warp_id]) + args.in_off[t];
        uint8_t* dst = args.out[t] + args.row_start[warp_id] * row_bytes;
        // 16-byte units when every rank's slice stays 16-byte aligned in the
        // output, 4-byte words otherwise.
        if(row_bytes % 16 == 0)
        {
            for(int idx = tid; idx < bytes / 16; idx += stride)
            {
                reinterpret_cast<P*>(dst)[idx] = reinterpret_cast<const P*>(src)[idx];
            }
        }
        else
        {
            for(int idx = tid; idx < bytes / 4; idx += stride)
            {
                reinterpret_cast<uint32_t*>(dst)[idx] =
                    reinterpret_cast<const uint32_t*>(src)[idx];
            }
        }
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// allgather along the last dim fused with the residual adds that follow it:
// result = T(T(gathered + b) [+ c]), the same double rounding as the unfused
// add-then-add (sglang add3). b and c are [rows, ngpus * last_dim] like result.
template <typename T, int ngpus, bool kHasC>
__global__ void __launch_bounds__(512, 1) allgather_lastdim_add(RankData* _dp,
                                                                RankSignals sg,
                                                                Signal* self_sg,
                                                                T* __restrict__ result,
                                                                int rank,
                                                                int size,
                                                                int last_dim_size,
                                                                const T* __restrict__ add_b,
                                                                const T* __restrict__ add_c)
{
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int warp_id             = threadIdx.x / tnum_gpu;
    int lane_id             = threadIdx.x % tnum_gpu;
    int tid                 = blockIdx.x * tnum_gpu + lane_id;
    int stride              = gridDim.x * tnum_gpu;

    last_dim_size /= pack_size;
    const P* ptrs[ngpus];

#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
    }
    const P* bp = reinterpret_cast<const P*>(add_b);
    const P* cp = reinterpret_cast<const P*>(add_c);
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = tid; idx < size; idx += stride)
    {
        int y         = idx / last_dim_size;
        int x         = idx % last_dim_size;
        int write_idx = (ngpus * y + warp_id) * last_dim_size + x;
        A acc         = upcast(ptrs[warp_id][idx]);
        packed_assign_add<opus::fp32_t, pack_size>(acc, upcast(bp[write_idx]));
        P out = downcast<P>(acc);
        if constexpr(kHasC)
        {
            A acc2 = upcast(out);
            packed_assign_add<opus::fp32_t, pack_size>(acc2, upcast(cp[write_idx]));
            out = downcast<P>(acc2);
        }
        *(reinterpret_cast<P*>(&result[0]) + write_idx) = out;
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) allgather_lastdim(RankData* _dp,
                                                            RankSignals sg,
                                                            Signal* self_sg,
                                                            T* __restrict__ result,
                                                            int rank,
                                                            int size,
                                                            int last_dim_size)
{
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    int warp_id             = threadIdx.x / tnum_gpu;
    int lane_id             = threadIdx.x % tnum_gpu;
    int tid                 = blockIdx.x * tnum_gpu + lane_id;
    int stride              = gridDim.x * tnum_gpu;

    last_dim_size /= pack_size;
    const P* ptrs[ngpus];

#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
    }
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = tid; idx < size; idx += stride)
    {
        int y                                           = idx / last_dim_size;
        int x                                           = idx % last_dim_size;
        int write_idx                                   = (ngpus * y + warp_id) * last_dim_size + x;
        *(reinterpret_cast<P*>(&result[0]) + write_idx) = ptrs[warp_id][idx];
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ========== reduce_scatter kernel start ==========
//
// reduce_scatter has 3 categories depending on where the scatter dim sits in
// the input tensor. Any higher-rank tensor can be collapsed into one of these
// shapes by flattening the dims before / after the scatter dim:
//   - scatter dim is the first  dim: input(ngpus*m, n[, ...])      -> output(m, n[, ...])
//   - scatter dim is the last   dim: input(m, ngpus*n)             -> output(m, n)
//   - scatter dim is a middle   dim: input(m, ngpus*n, k)          -> output(m, n, k)
// Each non-first-dim case has a vectorized kernel (pack 16B per thread) and a
// naive fallback for shapes that cannot be vectorized along the inner dim.
//
// Block size of reduce_scatter_split_first_dim, timed on MI355X over 256 ... 1024.
// TP8: 512 is the fastest. TP4: 512 is up to 10% slower at 7-14 MiB; 320 is
// within 1% of 256 above that and the closest to the old kernel below. TP2:
// within 2% across them.
constexpr int rs_first_dim_threads(int ngpus) { return ngpus == 4 ? 320 : 512; }

// reduce_scatter, scatter on first dim.
// Note: `range` is the per-rank packed element count, i.e. total_elems / (ngpus * pack_size).
// cond: total_elems % (ngpus * pack_size) == 0
// One group of threads per peer loads a pack into LDS and group 0 sums, as in
// stage 1 of cross_device_reduce_2stage: a thread keeps one remote load in
// flight, not ngpus.
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) reduce_scatter_split_first_dim(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int range)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int tnum_gpu  = rs_first_dim_threads(ngpus) / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int warp_id             = threadIdx.x / tnum_gpu;
    int lane_id             = threadIdx.x % tnum_gpu;
    int stride              = gridDim.x * tnum_gpu;
    __shared__ P tmp_smem[tnum_gpu * ngpus];
    // Keep the sum order independent of the reduce-scatter owner.
    const P* src = (const P*)_dp->ptrs[warp_id] + rank * range;
    const P* ptrs[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        ptrs[i] = tmp_smem + i * tnum_gpu;
    }
    start_sync<ngpus>(sg, self_sg, rank);

    for(int base = blockIdx.x * tnum_gpu; base < range; base += stride)
    {
        int idx       = base + lane_id;
        bool in_range = idx < range;
        if(in_range)
        {
            tmp_smem[threadIdx.x] = src[idx];
        }
        __syncthreads();
        if(warp_id == 0 && in_range)
        {
            *(reinterpret_cast<P*>(result) + idx) = packed_reduce<P, ngpus, A>(ptrs, lane_id);
        }
        __syncthreads();
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on last dim — naive (non-vectorized) fallback.
// Use when the last dim cannot be vectorized along pack_size
// (e.g. n % (ngpus * pack_size) != 0). Slower than the vectorized version.
// Params: `n` is the input's last-dim length; output's last dim = n / ngpus.
// cond: n % ngpus == 0
// shape: input (m, n) -> output (m, n / ngpus)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) reduce_scatter_split_lastdim_naive(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int m, int n
)
{
  int size = m * n / ngpus;
  int splited_n = n / ngpus;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  const T* ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i)
  {
    // Keep the sum order independent of the reduce-scatter owner.
    ptrs[i] = (const T*)_dp->ptrs[i];
  }
  start_sync<ngpus>(sg, self_sg, rank);
  for (int i = index; i < size; i += blockDim.x * gridDim.x)
  {
    int index_x = i % splited_n;
    int index_y = i / splited_n;
    int load_index = index_y * n + rank * splited_n + index_x;
    opus::fp32_t rslt_reg = 0.0f;
#pragma unroll
    for (int j = 0; j < ngpus; ++j)
    {
      rslt_reg += upcast_s(ptrs[j][load_index]);
    }
    result[i] = downcast_s<T>(rslt_reg);
  }
  end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on last dim — vectorized (16B / thread).
// Params: `n` is the input's last-dim length; output's last dim = n / ngpus.
// cond: n % (ngpus * pack_size) == 0
// shape: input (m, n) -> output (m, n / ngpus)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) reduce_scatter_split_lastdim(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int m, int n
)
{
  constexpr int pack_size = 16 / sizeof(T);
  using P = typename opus::vector_t<T, pack_size>;
  using A = typename opus::vector_t<opus::fp32_t, pack_size>;
  int size = m * n / (ngpus * pack_size);
  int splited_n = n / (ngpus * pack_size);
  int packed_dim_n = n / pack_size;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  const P* ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i)
  {
    // Keep the sum order independent of the reduce-scatter owner.
    ptrs[i] = (const P*)_dp->ptrs[i];
  }
  start_sync<ngpus>(sg, self_sg, rank);
  for (int i = index; i < size; i += blockDim.x * gridDim.x)
  {
    int index_x = i % splited_n;
    int index_y = i / splited_n;
    int load_index = index_y * packed_dim_n + rank * splited_n + index_x;
    *(reinterpret_cast<P*>(result) + i) = packed_reduce<P, ngpus, A>(ptrs, load_index);
  }
  end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on middle dim — naive (non-vectorized) fallback.
// Use when the inner dim `k` cannot be vectorized (k % pack_size != 0).
// Params: `n` is the input's middle-dim length; output's middle dim = n / ngpus.
// cond: n % ngpus == 0
// shape: input (m, n, k) -> output (m, n / ngpus, k)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) reduce_scatter_split_middim_naive(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int m, int n, int k
)
{
  int size = m * n * k / ngpus;
  int splited_n = n / ngpus;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  const T* ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i)
  {
    // Keep the sum order independent of the reduce-scatter owner.
    ptrs[i] = (const T*)_dp->ptrs[i];
  }
  start_sync<ngpus>(sg, self_sg, rank);
  for (int i = index; i < size; i += blockDim.x * gridDim.x)
  {
    int index_m = i / (splited_n * k);
    int index_n = (i % (splited_n * k)) / k;
    int index_k = (i % (splited_n * k)) % k;
    int load_index = index_m * (n * k) + (rank * splited_n + index_n) * k + index_k;
    opus::fp32_t rslt_reg = 0.0f;
#pragma unroll
    for (int j = 0; j < ngpus; ++j)
    {
      rslt_reg += upcast_s(ptrs[j][load_index]);
    }
    result[i] = downcast_s<T>(rslt_reg);
  }
  end_sync<ngpus, true>(sg, self_sg, rank);
}

// reduce_scatter, scatter on middle dim — vectorized (16B / thread along k).
// Params: `n` is the input's middle-dim length; output's middle dim = n / ngpus.
// cond: n % ngpus == 0 && k % pack_size == 0
// shape: input (m, n, k) -> output (m, n / ngpus, k)
template <typename T, int ngpus>
__global__ void __launch_bounds__(256, 1) reduce_scatter_split_middim(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int m, int n, int k
)
{
  constexpr int pack_size = 16 / sizeof(T);
  using P = typename opus::vector_t<T, pack_size>;
  using A = typename opus::vector_t<opus::fp32_t, pack_size>;
  int size = m * n * k / (pack_size * ngpus);
  int splited_n = n / ngpus;
  int packed_dim_k = k / pack_size;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  const P* ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i)
  {
    // Keep the sum order independent of the reduce-scatter owner.
    ptrs[i] = (const P*)_dp->ptrs[i];
  }
  start_sync<ngpus>(sg, self_sg, rank);
  for (int i = index; i < size; i += blockDim.x * gridDim.x)
  {
    int index_m = i / (splited_n * packed_dim_k);
    int index_n = (i % (splited_n * packed_dim_k)) / packed_dim_k;
    int index_k = (i % (splited_n * packed_dim_k)) % packed_dim_k;
    int load_index = index_m * (n * packed_dim_k) + (rank * splited_n + index_n) * packed_dim_k + index_k;
    *(reinterpret_cast<P*>(result) + i) = packed_reduce<P, ngpus, A>(ptrs, load_index);
  }
  end_sync<ngpus, true>(sg, self_sg, rank);
}
// ========== reduce_scatter kernel end ==========

// fp8 quant all-reduce code start
template <typename T>
struct Fp16Filter
{
    static const bool value = false;
};

template <>
struct Fp16Filter<opus::fp16_t>
{
    static const bool value = true;
};

template <typename T>
struct Bf16Filter
{
    static const bool value = false;
};

template <>
struct Bf16Filter<opus::bf16_t>
{
    static const bool value = true;
};

// dtypes only support half and bf16 now
#define FP16_FILTER typename std::enable_if<Fp16Filter<T>::value, void>::type* = nullptr

#define BF16_FILTER typename std::enable_if<Bf16Filter<T>::value, void>::type* = nullptr

template <template <typename> class functor, typename T, int size>
DINLINE T packReduce(opus::vector_t<T, size> pack)
{
    auto op   = functor<T>();
    T ret_val = pack[0];
#pragma unroll
    for(int i = 1; i < size; ++i)
    {
        ret_val = op(ret_val, pack[i]);
    }
    return ret_val;
}

template <template <typename> class functor, typename T, int size>
DINLINE opus::vector_t<T, size> packOp(opus::vector_t<T, size> a, opus::vector_t<T, size> b)
{
    auto op = functor<T>();
    opus::vector_t<T, size> ret_pack;
#pragma unroll
    for(int i = 0; i < size; ++i)
    {
        ret_pack[i] = op(a[i], b[i]);
    }
    return ret_pack;
}

template <typename T>
struct AddFunctor
{
    DINLINE T operator()(T a, T b)
    {
        opus::fp32_t a_fp32 = upcast_s(a);
        opus::fp32_t b_fp32 = upcast_s(b);
        return downcast_s<T>(a_fp32 + b_fp32);
    }
};

template <>
struct AddFunctor<opus::fp32_t>
{
    DINLINE opus::fp32_t operator()(opus::fp32_t a, opus::fp32_t b) { return a + b; }
};

// MLA metadata used this specialisation
template <>
struct AddFunctor<int>
{
    DINLINE int operator()(int a, int b) { return a + b; }
};

template <typename T>
struct MaxFunctor
{
    DINLINE T operator()(T a, T b) { return max(a, b); }
};

/*
 * todo:
 * static_cast may not safe
 * need a convert dtype template function defined by myself
 *
 * done
 * */
template <typename T>
struct AbsMaxFunctor
{
    DINLINE T operator()(T a, T b)
    {
        T zero_t = downcast_s<T>(0.0f);
        a        = a > zero_t ? a : zero_t - a;
        b        = b > zero_t ? b : zero_t - b;
        return max(a, b);
    }
};

// cross-lane butterfly shuffle (XOR) via ds_bpermute
template<typename T>
DINLINE T shfl_xor(T var, int mask, int width = opus::get_warp_size())
{
    static_assert(sizeof(T) == 4); 
    int self = opus::lane_id();
    int index = (self & ~(width - 1)) + ((self ^ mask) & (width - 1));
    return __builtin_bit_cast(T, __builtin_amdgcn_ds_bpermute(index << 2, __builtin_bit_cast(int, var)));
}

// shfl_xor support 4bytes dtype only
template <template <typename> class functor, typename T, int reduce_range, int stop_stride = 0>
DINLINE T warpReduce(T val)
{
    if constexpr (sizeof(T) == 4)
    {
        auto op = functor<T>();
#pragma unroll
        for(int stride = reduce_range / 2; stride > stop_stride; stride >>= 1)
        {
            T tmp = shfl_xor(val, stride, reduce_range);
            val   = op(val, tmp);
        }
    }
    else
    {
        auto op = functor<float>();
        float val_fp32 = upcast_s(val);
#pragma unroll
        for(int stride = reduce_range / 2; stride > stop_stride; stride >>= 1)
        {
            float tmp = shfl_xor(val_fp32, stride, reduce_range);
            val_fp32  = op(val_fp32, tmp);
        }
        val = downcast_s<T>(val_fp32);
    }
    return val;
}

// Runtime reduce_range version for non-compile-time-known block sizes
template <template <typename> class functor, typename T>
DINLINE T warpReduceRuntime(T val, int reduce_range)
{
    auto op = functor<T>();
    for(int stride = reduce_range / 2; stride > 0; stride >>= 1)
    {
        T tmp = shfl_xor(val, stride, reduce_range);
        val   = op(val, tmp);
    }
    return val;
}

// the following code only support bf16 and fp16
// pack_size must be divisible by 4
// TODO: check if pack_size is divisible by 4
template <typename T, int pack_size>
DINLINE opus::vector_t<opus::fp8_t, pack_size> packQuant(opus::vector_t<T, pack_size> inp_pack,
                                                         T scale_functor)
{
    opus::vector_t<opus::fp8_t, pack_size> ret_val;
#pragma unroll
    for(int i = 0; i < pack_size / 4; ++i)
    {
        opus::fp32x4_t tmp;
#pragma unroll
        for(int j = 0; j < 4; ++j)
        {
            tmp[j] = upcast_s(inp_pack[i * 4 + j]);
        }
        *(reinterpret_cast<opus::fp8x4_t*>(&ret_val) + i) =
            opus::cast<opus::fp8_t>(tmp / upcast_s(scale_functor));
    }
    return ret_val;
}

template <typename T, int pack_size>
DINLINE opus::vector_t<T, pack_size> packDequant(opus::vector_t<opus::fp8_t, pack_size> inp_pack,
                                                 T scale_functor)
{
    opus::vector_t<T, pack_size> ret_val;
#pragma unroll
    for(int i = 0; i < pack_size / 4; ++i)
    {
        opus::fp32x4_t tmp =
            opus::cast<opus::fp32_t>(*(reinterpret_cast<opus::fp8x4_t*>(&inp_pack) + i));
        tmp *= upcast_s(scale_functor);
#pragma unroll
        for(int j = 0; j < 4; ++j)
        {
            ret_val[i * 4 + j] = downcast_s<T>(tmp[j]);
        }
    }
    return ret_val;
}

template <typename T, int pack_size, int ngpus>
DINLINE opus::vector_t<T, pack_size>
multiGPUPackReduce(const opus::vector_t<T, pack_size>* ptrs[ngpus], int index)
{
    opus::vector_t<opus::fp32_t, pack_size> ret_val = upcast(ptrs[0][index]);
#pragma unroll
    for(int gpu_id = 1; gpu_id < ngpus; ++gpu_id)
    {
        opus::vector_t<opus::fp32_t, pack_size> tmp = upcast(ptrs[gpu_id][index]);
        ret_val += tmp;
    }
    return downcast<opus::vector_t<T, pack_size>>(ret_val);
}

// bf16 quant fp8 kernel function
// too slow need to be optimized
// fp16
template <typename T, int quant_scale, int pack_size, int ngpus, FP16_FILTER>
__global__ __forceinline__ void __launch_bounds__(512, 1) allReduceQuantFp8(
    RankData* _dp, RankSignals sg, Signal* self_sg, T* __restrict__ result, int rank, int size)
{
    float FP8_UPBOUND = opus::cast<opus::fp32_t>(opus::numeric_limits<opus::fp8_t>::max());
    int tid           = blockIdx.x * blockDim.x + threadIdx.x;
    int stride        = gridDim.x * blockDim.x;
    using inp_pack    = opus::vector_t<T, pack_size>;
    using fp8_pack    = opus::vector_t<opus::fp8_t, pack_size>;
    int part          = size / ngpus;
    int start         = rank * part;
    int end           = rank == ngpus - 1 ? size : start + part;
    int largest_part  = part + size % ngpus;
    const inp_pack* ptrs[ngpus];
    fp8_pack* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; i++)
    {
        int target = (rank + i) % ngpus;
        // Keep the sum order independent of the reduce-scatter owner.
        ptrs[i]    = (const inp_pack*)_dp->ptrs[i];
        tmps[i]    = get_tmp_buf<fp8_pack>(sg.signals[target]);
    }
    auto tmp_out = tmps[0];
    start_sync<ngpus>(sg, self_sg, rank);
    // stage 1: reduce scatter
    for(int idx = start + tid; idx < end; idx += stride)
    {
        inp_pack half8_reg;
        // half8_reg = packed_reduce<P, ngpus, A>(ptrs, idx);
        half8_reg                = multiGPUPackReduce<T, pack_size, ngpus>(ptrs, idx);
        ((inp_pack*)result)[idx] = half8_reg;
        // quant
        T thread_max         = packReduce<AbsMaxFunctor, T, pack_size>(half8_reg);
        thread_max           = warpReduce<MaxFunctor, T, quant_scale / pack_size>(thread_max);
        T scale_factor       = downcast_s<T>(upcast_s(thread_max) / FP8_UPBOUND);
        tmp_out[idx - start] = packQuant<T, pack_size>(half8_reg, scale_factor);
        if(threadIdx.x % (quant_scale / pack_size) == 0)
        {
            *(reinterpret_cast<T*>(&tmp_out[part]) + (idx - start) / (quant_scale / pack_size)) =
                scale_factor;
        }
    }
    end_sync<ngpus>(sg, self_sg, rank);

    // stage 2: all-gather
    for(int idx = tid; idx < largest_part; idx += stride)
    {
#pragma unroll
        for(int i = 1; i < ngpus; i++)
        {
            int gather_from_rank = ((rank + i) % ngpus);
            if(gather_from_rank == ngpus - 1 || idx < part)
            {
                // dequant
                T scale_factor;
                int factor_stride = quant_scale / pack_size;
                if(threadIdx.x % factor_stride == 0)
                {
                    scale_factor = *(reinterpret_cast<T*>(&tmps[i][part]) + idx / factor_stride);
                }
                float scale_factor_fp32 = upcast_s(scale_factor);
                scale_factor_fp32 = opus::shfl(scale_factor_fp32, (threadIdx.x / factor_stride) * factor_stride);
                scale_factor = downcast_s<T>(scale_factor_fp32);
                inp_pack half8_reg = packDequant<T, pack_size>(tmps[i][idx], scale_factor);
                int dst_idx        = gather_from_rank * part + idx;
                ((inp_pack*)result)[dst_idx] = half8_reg;
            }
        }
    }
}

// fused allreduce rmsnorm first step
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1) reduce_scatter_cross_device_store(
    RankData* _dp,
    RankSignals sg,
    Signal* self_sg,
    int rank,
    int m,
    int hidden_dim,
    int input_hidden_dim)
{
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int tnum_gpu  = THREAD_NUM / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    __shared__ T tmp_smem[tnum_gpu * ngpus * pack_size];
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;
    int tid     = blockIdx.x * tnum_gpu + lane_id;
    int valid_pack_count = hidden_dim / pack_size;
    int input_pack_count = input_hidden_dim / pack_size;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    start_sync<ngpus>(sg, self_sg, rank);

    int part = m * valid_pack_count / ngpus;
    // Uniform trip count, see cross_device_reduce_2stage.
    int stride   = gridDim.x * tnum_gpu;
    int loop_end = (part + stride - 1) / stride * stride;
    for(int idx = tid; idx < loop_end; idx += stride)
    {
        bool active = idx < part;
        if(active)
        {
            int flat_idx  = rank * part + idx;
            int row       = flat_idx / valid_pack_count;
            int col       = flat_idx % valid_pack_count;
            int input_idx = row * input_pack_count + col;
            // cross device read by all warp
            P input_reg                                         = ptrs[warp_id][input_idx];
            *(reinterpret_cast<P*>(&tmp_smem[0]) + threadIdx.x) = input_reg;
        }
        __syncthreads();
        // calculate and save in first warp
        if(warp_id == 0 && active)
        {
            A add_reg;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                add_reg[i] = upcast_s(tmp_smem[pack_size * threadIdx.x + i]);
            }
#pragma unroll
            for(int i = 1; i < ngpus; ++i)
            {
#pragma unroll
                for(int j = 0; j < pack_size; ++j)
                {
                    add_reg[j] +=
                        upcast_s(tmp_smem[i * pack_size * tnum_gpu + pack_size * threadIdx.x + j]);
                }
            }
            P add_rslt;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                add_rslt[i] = downcast_s<T>(add_reg[i]);
            }
            *(reinterpret_cast<P*>(&tmp_smem[0]) + lane_id) = add_rslt;
        }
        __syncthreads();
        if(active)
        {
            // cross device store
            P rslt                           = *(reinterpret_cast<P*>(&tmp_smem[0]) + lane_id);
            tmps[warp_id][rank * part + idx] = rslt;
        }
        __syncthreads();
    }
    // NOTE: must use final_sync=false (RELEASE/ACQUIRE) here. Stage 2
    // (local_device_load_rmsnorm*) on each rank reads `tmps` on the
    // rank's own memory which contains IPC writes from peer ranks'
    // stage 1 kernels. With final_sync=true (RELAXED) those cross-device
    // writes are not guaranteed to be visible even after we observe the
    // peers' end flags, and the kernel produces progressively corrupted
    // output at per-rank volumes above ~1.2 MB (verified via
    // sglang/benchmark/kernels/all_reduce/repro_ar_rmsnorm_corruption.py).
    end_sync<ngpus, false>(sg, self_sg, rank);
}

template <int reduce_range>
DINLINE void smemReduceSum(float* smem_addr)
{
    // a warp executes the same instruction
#pragma unroll
    for(int stride = reduce_range / 2; stride > 32; stride >>= 1)
    {
        if(threadIdx.x < stride)
        {
            smem_addr[threadIdx.x] += smem_addr[threadIdx.x + stride];
        }
        __syncthreads();
    }
    volatile float* v_smem = &smem_addr[0];
    if(threadIdx.x < 32)
    {
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 32];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 16];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 8];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 4];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 2];
        v_smem[threadIdx.x] += v_smem[threadIdx.x + 1];
    }
    __syncthreads();
}

/*
 * input case n dim should be divided by 4096 with dtype bf16
 * and should be divided by 2048 with dtype fp32
 * */
// ROW_OPTS=false keeps the plain path (residual add, every row normalized).
// ROW_OPTS=true skips the residual add if skip_residual and normalizes only the
// first norm_rows rows; residual_out still gets every row.
template <typename T, int tnum, int n_loop, bool GEMMA_NORM = false, bool ROW_OPTS = false>
__global__ void __launch_bounds__(tnum, 1)
    local_device_load_rmsnorm_naive(RankSignals sg,
                                    T* __restrict__ residual_inp,
                                    T* __restrict__ residual_out,
                                    T* __restrict__ results,
                                    T* __restrict__ weight,
                                    float eps,
                                    int rank,
                                    int m,
                                    int n,
                                    int norm_rows      = std::numeric_limits<int>::max(),
                                    bool skip_residual = false)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    __shared__ float smem[tnum];
    P* tmps = get_tmp_buf<P>(sg.signals[rank]);

    for(int bid = blockIdx.x; bid < m; bid += gridDim.x)
    {
        const bool do_norm = !ROW_OPTS || bid < norm_rows;
        float square_sum   = 0.0f;
        A rms_inp_f32[n_loop];
        P w_arr[n_loop];
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            int read_idx      = bid * n_loop * blockDim.x + n_iter * blockDim.x + threadIdx.x;
            P reduce_out_pack = tmps[read_idx];
            P residual_inp_pack;
            if(!ROW_OPTS || !skip_residual)
                residual_inp_pack = *(reinterpret_cast<P*>(residual_inp) + read_idx);
            if constexpr(!ROW_OPTS)
                w_arr[n_iter] = *(reinterpret_cast<P*>(weight) + n_iter * blockDim.x + threadIdx.x);
            A reduce_pack;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                float rms_inp = upcast_s(reduce_out_pack[i]);
                if(!ROW_OPTS || !skip_residual)
                    rms_inp += upcast_s(residual_inp_pack[i]);
                rms_inp_f32[n_iter][i] = rms_inp;
                reduce_pack[i]         = rms_inp * rms_inp;
            }
            if constexpr(ROW_OPTS)
            {
                // Write residual_out here so rows that skip the norm still get it.
                if(do_norm)
                {
                    w_arr[n_iter] =
                        *(reinterpret_cast<P*>(weight) + n_iter * blockDim.x + threadIdx.x);
                    square_sum += packReduce<AddFunctor, float, pack_size>(reduce_pack);
                }
                P rmsnorm_inp;
#pragma unroll
                for(int i = 0; i < pack_size; ++i)
                    rmsnorm_inp[i] = downcast_s<T>(rms_inp_f32[n_iter][i]);
                *(reinterpret_cast<P*>(residual_out) + read_idx) = rmsnorm_inp;
            }
            else
            {
                square_sum += packReduce<AddFunctor, float, pack_size>(reduce_pack);
            }
        }
        if(!do_norm)
            continue;
        smem[threadIdx.x] = square_sum;
        __syncthreads();
        smemReduceSum<tnum>(&smem[0]);
        square_sum  = smem[0];
        float denom = rsqrtf(square_sum / n + eps);
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            P rmsnorm_rslt;
            P rmsnorm_inp;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                float x_f32 = rms_inp_f32[n_iter][i];
                float w_f32 = upcast_s(w_arr[n_iter][i]);
                if constexpr(GEMMA_NORM)
                    w_f32 += 1.0f;
                rmsnorm_inp[i]  = downcast_s<T>(x_f32);
                rmsnorm_rslt[i] = downcast_s<T>(x_f32 * w_f32 * denom);
            }
            int write_idx = bid * n_loop * blockDim.x + n_iter * blockDim.x + threadIdx.x;
            *(reinterpret_cast<P*>(results) + write_idx) = rmsnorm_rslt;
            if constexpr(!ROW_OPTS)
                *(reinterpret_cast<P*>(residual_out) + write_idx) = rmsnorm_inp;
        }
    }
}

/*
 * block size can be 256 and 512
 * corresponding 2048 and 4096 elem per block
 * */
// ROW_OPTS: see local_device_load_rmsnorm_naive.
template <typename T, int tnum, int n_loop, bool GEMMA_NORM = false, bool ROW_OPTS = false>
__global__ void __launch_bounds__(tnum, 1) local_device_load_rmsnorm(RankSignals sg,
                                                                     T* __restrict__ residual_inp,
                                                                     T* __restrict__ residual_out,
                                                                     T* __restrict__ results,
                                                                     T* __restrict__ weight,
                                                                     float eps,
                                                                     int rank,
                                                                     int m,
                                                                     int n,
                                                                     int out_hidden_dim,
                                                                     int norm_rows = std::numeric_limits<int>::max(),
                                                                     bool skip_residual = false)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    __shared__ float smem[tnum];
    P* tmps = get_tmp_buf<P>(sg.signals[rank]);
    int in_pack_count   = n / pack_size;
    int out_pack_count  = out_hidden_dim / pack_size;
    int tail_pack_count = out_pack_count - in_pack_count;

    for(int bid = blockIdx.x; bid < m; bid += gridDim.x)
    {
        const bool do_norm = !ROW_OPTS || bid < norm_rows;
        float square_sum   = 0.0f;
        A rms_inp_f32[n_loop];
        P w_arr[n_loop];
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            if(n_iter * tnum + threadIdx.x < in_pack_count)
            {
                int read_idx      = bid * in_pack_count + n_iter * tnum + threadIdx.x;
                P reduce_out_pack = tmps[read_idx];
                P residual_inp_pack;
                if(!ROW_OPTS || !skip_residual)
                    residual_inp_pack = *(reinterpret_cast<P*>(residual_inp) + read_idx);
                if constexpr(!ROW_OPTS)
                    w_arr[n_iter] = *(reinterpret_cast<P*>(weight) + n_iter * tnum + threadIdx.x);
                A reduce_pack;
#pragma unroll
                for(int i = 0; i < pack_size; ++i)
                {
                    float rms_inp = upcast_s(reduce_out_pack[i]);
                    if(!ROW_OPTS || !skip_residual)
                        rms_inp += upcast_s(residual_inp_pack[i]);
                    rms_inp_f32[n_iter][i] = rms_inp;
                    reduce_pack[i]         = rms_inp * rms_inp;
                }
                if constexpr(ROW_OPTS)
                {
                    // Write residual_out here so rows that skip the norm still get it.
                    if(do_norm)
                    {
                        w_arr[n_iter] =
                            *(reinterpret_cast<P*>(weight) + n_iter * tnum + threadIdx.x);
                        square_sum += packReduce<AddFunctor, float, pack_size>(reduce_pack);
                    }
                    P rmsnorm_inp;
#pragma unroll
                    for(int i = 0; i < pack_size; ++i)
                        rmsnorm_inp[i] = downcast_s<T>(rms_inp_f32[n_iter][i]);
                    *(reinterpret_cast<P*>(residual_out) + read_idx) = rmsnorm_inp;
                }
                else
                {
                    square_sum += packReduce<AddFunctor, float, pack_size>(reduce_pack);
                }
            }
        }
        if(!do_norm)
            continue;
        smem[threadIdx.x] = square_sum;
        __syncthreads();
        smemReduceSum<tnum>(&smem[0]);
        square_sum  = smem[0];
        float denom = rsqrtf(square_sum / n + eps);
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            if(n_iter * tnum + threadIdx.x < in_pack_count)
            {
                P rmsnorm_rslt;
                P rmsnorm_inp;
#pragma unroll
                for(int i = 0; i < pack_size; ++i)
                {
                    float x_f32 = rms_inp_f32[n_iter][i];
                    float w_f32 = upcast_s(w_arr[n_iter][i]);
                    if constexpr(GEMMA_NORM)
                        w_f32 += 1.0f;
                    rmsnorm_inp[i]  = downcast_s<T>(x_f32);
                    rmsnorm_rslt[i] = downcast_s<T>(x_f32 * w_f32 * denom);
                }
                int read_idx         = bid * in_pack_count + n_iter * tnum + threadIdx.x;
                int output_write_idx = bid * out_pack_count + n_iter * tnum + threadIdx.x;
                *(reinterpret_cast<P*>(results) + output_write_idx) = rmsnorm_rslt;
                if constexpr(!ROW_OPTS)
                    *(reinterpret_cast<P*>(residual_out) + read_idx) = rmsnorm_inp;
            }
        }
        for(int tail_offset = threadIdx.x; tail_offset < tail_pack_count; tail_offset += blockDim.x)
        {
            P zero_pack{};
            int tail_idx = bid * out_pack_count + in_pack_count + tail_offset;
            *(reinterpret_cast<P*>(results) + tail_idx) = zero_pack;
        }
    }
}

template <typename T, int n_loop, bool GEMMA_NORM = false>
__global__ void __launch_bounds__(256, 1)
    local_device_load_rmsnorm_512n(RankSignals sg,
                                   T* __restrict__ residual_inp,
                                   T* __restrict__ residual_out,
                                   T* __restrict__ results,
                                   T* __restrict__ weight,
                                   float eps,
                                   int rank,
                                   int m,
                                   int n)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    P* tmps                 = get_tmp_buf<P>(sg.signals[rank]);
    int warp_id             = threadIdx.x / 64;
    int lane_id             = threadIdx.x % 64;
    int warp_num            = blockDim.x / 64;

    for(int bid = blockIdx.x * warp_num + warp_id; bid < m; bid += gridDim.x * warp_num)
    {
        float square_sum = 0.0f;
        A rms_inp_f32[n_loop];
        P w_arr[n_loop];
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            int read_idx        = bid * 64 * n_loop + n_iter * 64 + lane_id;
            P reduce_out_pack   = tmps[read_idx];
            P residual_inp_pack = *(reinterpret_cast<P*>(residual_inp) + read_idx);
            w_arr[n_iter]       = *(reinterpret_cast<P*>(weight) + n_iter * 64 + lane_id);
            A reduce_pack;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                float ar_out           = upcast_s(reduce_out_pack[i]);
                float res_inp          = upcast_s(residual_inp_pack[i]);
                float rms_inp          = ar_out + res_inp;
                rms_inp_f32[n_iter][i] = rms_inp;
                reduce_pack[i]         = rms_inp * rms_inp;
            }
            float tmp_sum = packReduce<AddFunctor, float, pack_size>(reduce_pack);
            square_sum += tmp_sum;
        }
        square_sum  = warpReduce<AddFunctor, float, 64>(square_sum);
        float denom = rsqrtf(square_sum / n + eps);
#pragma unroll
        for(int n_iter = 0; n_iter < n_loop; ++n_iter)
        {
            P rmsnorm_rslt;
            P rmsnorm_inp;
#pragma unroll
            for(int i = 0; i < pack_size; ++i)
            {
                float x_f32     = rms_inp_f32[n_iter][i];
                float w_f32     = upcast_s(w_arr[n_iter][i]);
                if constexpr(GEMMA_NORM)
                    w_f32 += 1.0f;
                rmsnorm_inp[i]  = downcast_s<T>(x_f32);
                rmsnorm_rslt[i] = downcast_s<T>(x_f32 * w_f32 * denom);
            }
            int write_idx = bid * 64 * n_loop + n_iter * 64 + lane_id;
            *(reinterpret_cast<P*>(results) + write_idx)      = rmsnorm_rslt;
            *(reinterpret_cast<P*>(residual_out) + write_idx) = rmsnorm_inp;
        }
    }
}

template <template <typename> class functor, typename T, int WARP_SIZE = 32>
__device__ __forceinline__ T ar_fusion_epilogue_block_reduce(T val, int block_size)
{
    static __shared__ T shared[32]; // max 1024 / 32 = 32
    const int tid       = threadIdx.x;
    const int w_tid     = tid % WARP_SIZE;
    const int wid       = tid / WARP_SIZE;
    const int num_warps = block_size / WARP_SIZE;
    // round up to next power of 2 for shfl_xor correctness
    int reduce_width    = 1;
    while(reduce_width < num_warps)
        reduce_width <<= 1;
    val                 = warpReduce<functor, T, WARP_SIZE>(val);
    if(w_tid == 0)
    {
        shared[wid] = val;
    }
    __syncthreads();
    val = (w_tid < num_warps) ? shared[w_tid] : T(0);
    __syncthreads();
    val = warpReduceRuntime<functor, T>(val, reduce_width);
    return val;
}

template <typename P,
          typename A,
          typename O,
          typename OT,
          int PACK_SIZE,
          int WARP_SIZE = 32,
          bool GEMMA_NORM = false>
__device__ __forceinline__ void
ar_fusion_epilogue_rms_norm(O& out, A& in, P& weight, float eps, int hidden_dim, int block_size)
{
    __shared__ float s_val;
    float acc = 0.f;
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        float v = upcast_s(in[i]);
        acc += v * v;
    }
    acc = ar_fusion_epilogue_block_reduce<AddFunctor, float, WARP_SIZE>(acc, block_size);
    if(threadIdx.x == 0)
    {
        s_val = rsqrtf(acc / hidden_dim + eps);
    }
    __syncthreads();
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        float w = upcast_s(weight[i]);
        if constexpr(GEMMA_NORM)
            w += 1.0f;
        float out_ = in[i] * s_val * w;
        out[i]     = downcast_s<OT>(out_);
    }
}

template <typename A, int PACK_SIZE, int WARP_SIZE = 32>
__device__ __forceinline__ float ar_fusion_epilogue_reduce_abs_max(A& data, int block_size)
{
    __shared__ float s_val;
    auto fn   = [](float a, float b) { return a > b ? a : b; };
    float acc = -1.f;
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        float v = upcast_s(data[i]);
        acc     = fn(acc, std::abs(v));
    }
    acc = ar_fusion_epilogue_block_reduce<MaxFunctor, float, WARP_SIZE>(acc, block_size);
    if(threadIdx.x == 0)
    {
        s_val = acc;
    }
    __syncthreads();
    acc = s_val;
    return acc;
}

__device__ __forceinline__ uint8_t ar_mxfp4_encode(float x)
{
    uint8_t sign = x < 0.0f ? 0x8 : 0x0;
    float ax = fabsf(x);
    uint8_t mag;
    if(ax < 0.25f)
        mag = 0x0; // 0
    else if(ax < 0.75f)
        mag = 0x1; // 0.5
    else if(ax < 1.25f)
        mag = 0x2; // 1
    else if(ax < 1.75f)
        mag = 0x3; // 1.5
    else if(ax < 2.5f)
        mag = 0x4; // 2
    else if(ax < 3.5f)
        mag = 0x5; // 3
    else if(ax < 5.0f)
        mag = 0x6; // 4
    else
        mag = 0x7; // 6
    return sign | mag;
}

__device__ __forceinline__ uint8_t ar_mxfp4_scale_e8m0(float amax)
{
    union
    {
        float f;
        uint32_t u;
    } v;
    v.f = amax;
    v.u = (v.u + 0x200000u) & 0xFF800000u;
    uint32_t exponent = (v.u >> 23) & 0xFFu;
    if(exponent <= 2)
        return 0;
    return static_cast<uint8_t>(exponent - 2);
}

__device__ __forceinline__ float ar_mxfp4_quant_scale(uint8_t scale_e8m0)
{
    union
    {
        float f;
        uint32_t u;
    } v;
    v.u = (254u - static_cast<uint32_t>(scale_e8m0)) << 23;
    return v.f;
}

// Rotates each 32-element group by the normalized Sylvester Hadamard matrix, then
// quantizes it exactly as per_1x32_f4_quant_hip(hadamard_rotate=True) does on the
// normed output in T: same butterfly order, same RoundUp e8m0 scale, same FP4 convert.
// The group is spread over 32 / PACK_SIZE consecutive lanes, so the butterfly stages
// below PACK_SIZE run in registers and the rest exchange with __shfl_xor.
template <typename T, int PACK_SIZE, typename A>
__device__ __forceinline__ void ar_mxfp4_hadamard32_quant(const A& out,
                                                          int lane_in_group,
                                                          uint8_t* __restrict__ packed,
                                                          uint8_t& scale_e8m0)
{
    constexpr int threads_per_group = 32 / PACK_SIZE;
    static_assert(32 % PACK_SIZE == 0);
    float v[PACK_SIZE];
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
        v[i] = upcast_s(downcast_s<T>(out[i]));
#pragma unroll
    for(int h = 1; h < PACK_SIZE; h <<= 1)
    {
#pragma unroll
        for(int i = 0; i < PACK_SIZE; i += 2 * h)
        {
#pragma unroll
            for(int j = i; j < i + h; ++j)
            {
                const float a = v[j];
                const float b = v[j + h];
                v[j]          = a + b;
                v[j + h]      = a - b;
            }
        }
    }
#pragma unroll
    for(int lane_mask = 1; lane_mask < threads_per_group; lane_mask <<= 1)
    {
        const bool upper = (lane_in_group & lane_mask) != 0;
#pragma unroll
        for(int i = 0; i < PACK_SIZE; ++i)
        {
            const float other = __shfl_xor(v[i], lane_mask, threads_per_group);
            v[i]              = upper ? other - v[i] : v[i] + other;
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663687f;
    float amax                 = aiter::kAmaxFloor;
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        v[i] = upcast_s(downcast_s<T>(v[i] * kInvSqrt32));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    for(int stride = threads_per_group / 2; stride > 0; stride >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, stride, threads_per_group));

    const float dq_scale =
        aiter::fp_f32_to_e8m0_scale<aiter::kDefaultMxScaleRoundMode, aiter::MxDtype::FP4_E2M1>(
            amax);
    scale_e8m0 = static_cast<uint8_t>((__builtin_bit_cast(uint32_t, dq_scale) >> 23) & 0xFFu);
#pragma unroll
    for(int i = 0; i < PACK_SIZE; i += 2)
        packed[i / 2] = __builtin_bit_cast(
            uint8_t, opus::fp32_to_fp4_packed_x2(opus::fp32x2_t{v[i], v[i + 1]}, dq_scale));
}

template <typename P,
          typename A,
          typename T,
          int PACK_SIZE,
          bool GEMMA_NORM = false,
          bool HADAMARD32 = false>
__device__ __forceinline__ void ar_fusion_epilogue_mxfp4(
    A& in,
    P& weight,
    int hidden_dim,
    float eps,
    int idx,
    int tidx,
    int block_size,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ scale_out,
    bool active = true,
    T* __restrict__ bf16_output = nullptr)
{
    static_assert(PACK_SIZE % 2 == 0, "MXFP4 output packs two values per byte");
    constexpr int MXFP4_GROUP_SIZE = 32;
    A out;

    ar_fusion_epilogue_rms_norm<P, A, A, float, PACK_SIZE, 32, GEMMA_NORM>(
        out, in, weight, eps, hidden_dim, block_size);

    if(bf16_output != nullptr && active)
    {
        P bf16_pack;
#pragma unroll
        for(int i = 0; i < PACK_SIZE; ++i)
            bf16_pack[i] = downcast_s<T>(out[i]);
        *reinterpret_cast<P*>(bf16_output + idx) = bf16_pack;
    }

    constexpr int threads_per_group = MXFP4_GROUP_SIZE / PACK_SIZE;
    int group_id                    = threadIdx.x / threads_per_group;
    int lane_in_group               = threadIdx.x % threads_per_group;
    int num_groups                  = hidden_dim / MXFP4_GROUP_SIZE;

    if constexpr(HADAMARD32)
    {
        uint8_t packed[PACK_SIZE / 2];
        uint8_t scale_e8m0;
        ar_mxfp4_hadamard32_quant<T, PACK_SIZE>(out, lane_in_group, packed, scale_e8m0);
        if(active)
        {
            int byte_idx = tidx * (hidden_dim / 2) + (threadIdx.x * PACK_SIZE) / 2;
#pragma unroll
            for(int i = 0; i < PACK_SIZE / 2; ++i)
                output[byte_idx + i] = packed[i];
            if(lane_in_group == 0)
                scale_out[tidx * num_groups + group_id] = scale_e8m0;
        }
        return;
    }

    auto fn = [](float a, float b) { return a > b ? a : b; };
    float local_max = 0.0f;
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        float v   = upcast_s(out[i]);
        local_max = fn(local_max, fabsf(v));
    }
    for(int stride = threads_per_group / 2; stride > 0; stride >>= 1)
    {
        float other = __shfl_xor(local_max, stride, threads_per_group);
        local_max   = fn(local_max, other);
    }

    uint8_t scale_e8m0 = ar_mxfp4_scale_e8m0(local_max);
    float quant_scale  = ar_mxfp4_quant_scale(scale_e8m0);

    if(active)
    {
        int byte_idx = tidx * (hidden_dim / 2) + (threadIdx.x * PACK_SIZE) / 2;
#pragma unroll
        for(int i = 0; i < PACK_SIZE; i += 2)
        {
            uint8_t lo = ar_mxfp4_encode(upcast_s(out[i]) * quant_scale);
            uint8_t hi = ar_mxfp4_encode(upcast_s(out[i + 1]) * quant_scale);
            output[byte_idx + i / 2] = lo | (hi << 4);
        }
    }

    if(lane_in_group == 0 && active)
        scale_out[tidx * num_groups + group_id] = scale_e8m0;
}

template <typename P, typename A, typename T, typename OutT, int PACK_SIZE, bool GEMMA_NORM = false>
__device__ __forceinline__ void ar_fusion_epilogue(A& in,
                                                   P& weight,
                                                   int hidden_dim,
                                                   float eps,
                                                   int idx,
                                                   int tidx,
                                                   int block_size,
                                                   OutT* __restrict__ output,
                                                   float* __restrict__ scale_out,
                                                   bool active            = true,
                                                   T* __restrict__ bf16_output = nullptr)
{
    if constexpr(std::is_same_v<T, OutT>)
    {
        P out;
        ar_fusion_epilogue_rms_norm<P, A, P, T, PACK_SIZE, 32, GEMMA_NORM>(
            out, in, weight, eps, hidden_dim, block_size);
        if(active)
            *reinterpret_cast<P*>(output + idx) = out;
    }
    else
    {
        float FP8_UPBOUND = opus::cast<opus::fp32_t>(opus::numeric_limits<opus::fp8_t>::max());
        using OP          = opus::vector_t<OutT, PACK_SIZE>;
        OP out_quant;
        A out;
        ar_fusion_epilogue_rms_norm<P, A, A, float, PACK_SIZE, 32, GEMMA_NORM>(
            out, in, weight, eps, hidden_dim, block_size);
        // Optionally write the pre-quantization bf16/fp16 normed output so
        // v32 DSA models (e.g. GLM-5.2) whose indexer GEMMs run in bf16 can
        // reuse the same normed activation while attention QKV keeps per-token
        // FP8. Zero-overhead when not requested (branch on the pointer).
        if(bf16_output != nullptr && active)
        {
            P bf16_pack;
#pragma unroll
            for(int i = 0; i < PACK_SIZE; ++i)
                bf16_pack[i] = downcast_s<T>(out[i]);
            *reinterpret_cast<P*>(bf16_output + idx) = bf16_pack;
        }
        float amax  = ar_fusion_epilogue_reduce_abs_max<A, PACK_SIZE>(out, block_size);
        float scale = amax == 0.f ? 1.f : amax / FP8_UPBOUND;
        out_quant   = packQuant<opus::fp32_t, PACK_SIZE>(out, scale);
        if(active)
            *reinterpret_cast<OP*>(output + idx) = out_quant;
        if(threadIdx.x == 0)
            scale_out[tidx] = scale;
    }
}

// Per-group FP8 quantization epilogue.
// group_size is in elements (e.g. 128). Each group of group_size/PACK_SIZE
// consecutive threads computes its own abs-max and scale independently.
// scale_out layout:
//   transpose_scale == false: (M, hidden_dim / group_size), row-major
//                             scale_out[tidx * num_groups + group_id]
//   transpose_scale == true : (hidden_dim / group_size, M) column-major,
//                             i.e. (num_groups, M) stored row-major then viewed
//                             as (M, num_groups) by the consumer; needs the
//                             total token count `m` to stride between groups:
//                             scale_out[group_id * m + tidx]
// The column-major layout matches what gemm_a8w8_blockscale_preshuffle expects.
template <typename P, typename A, typename T, typename OutT, int PACK_SIZE, bool GEMMA_NORM = false, bool TRANSPOSE_SCALE = false>
__device__ __forceinline__ void ar_fusion_epilogue_per_group(
    A& in,
    P& weight,
    int hidden_dim,
    float eps,
    int idx,
    int tidx,
    int block_size,
    int group_size,
    OutT* __restrict__ output,
    float* __restrict__ scale_out,
    bool active            = true,
    T* __restrict__ bf16_output = nullptr,
    int m                  = 0)
{
    static_assert(!std::is_same_v<T, OutT>, "per-group quant requires FP8 output");
    float FP8_UPBOUND = opus::cast<opus::fp32_t>(opus::numeric_limits<opus::fp8_t>::max());
    using OP          = opus::vector_t<OutT, PACK_SIZE>;
    A out;

    // Phase 1: RMSNorm (full block reduction, same as per-token)
    ar_fusion_epilogue_rms_norm<P, A, A, float, PACK_SIZE, 32, GEMMA_NORM>(
        out, in, weight, eps, hidden_dim, block_size);

    // Optionally write the pre-quantization bf16 normed output so GDN-style
    // layers that also need an unquantized view (e.g. Qwen3.5 in_proj_ba)
    // can skip the extra separate per-group quant kernel entirely.
    if(bf16_output != nullptr && active)
    {
        P bf16_pack;
#pragma unroll
        for(int i = 0; i < PACK_SIZE; ++i)
            bf16_pack[i] = downcast_s<T>(out[i]);
        *reinterpret_cast<P*>(bf16_output + idx) = bf16_pack;
    }

    // Phase 2: Per-group abs-max reduction and quantization
    int threads_per_group = group_size / PACK_SIZE;
    int group_id          = threadIdx.x / threads_per_group;
    int lane_in_group     = threadIdx.x % threads_per_group;
    int num_groups        = hidden_dim / group_size;

    // Local abs-max across this thread's pack
    auto fn   = [](float a, float b) { return a > b ? a : b; };
    float local_max = -1.f;
#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        float v   = upcast_s(out[i]);
        local_max = fn(local_max, std::abs(v));
    }

    // Sub-group reduction: reduce across threads_per_group threads
    // Using shfl_xor with progressively smaller strides
    for(int stride = threads_per_group / 2; stride > 0; stride >>= 1)
    {
        float other = __shfl_xor(local_max, stride, threads_per_group);
        local_max   = fn(local_max, other);
    }

    // Now local_max holds the group-wide abs-max for all threads in this group
    float scale = local_max == 0.f ? 1.f : local_max / FP8_UPBOUND;

    // Quantize with per-group scale
    OP out_quant = packQuant<opus::fp32_t, PACK_SIZE>(out, scale);
    if(active)
        *reinterpret_cast<OP*>(output + idx) = out_quant;

    // Write per-group scale: one float per group per token. TRANSPOSE_SCALE is
    // a compile-time switch so only the chosen index expression is emitted
    // (column-major (num_groups, M) for the blockscale-preshuffle GEMM, vs the
    // default row-major (M, num_groups)).
    if(lane_in_group == 0 && active)
    {
        if constexpr(TRANSPOSE_SCALE)
            scale_out[group_id * m + tidx] = scale;
        else
            scale_out[tidx * num_groups + group_id] = scale;
    }
}

template <typename T, typename OutT, int ngpus, bool GEMMA_NORM = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_1stage(RankData* _dp,
                                   RankSignals sg,
                                   Signal* self_sg,
                                   int rank,
                                   T* __restrict__ residual_inp,
                                   T* __restrict__ residual_out,
                                   OutT* __restrict__ output,
                                   T* __restrict__ weight,
                                   float* __restrict__ scale_out,
                                   int size,
                                   int input_hidden_dim,
                                   int hidden_dim,
                                   int out_hidden_dim,
                                   float eps,
                                   T* __restrict__ bf16_output = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    int out_block_size      = out_hidden_dim / pack_size;
    bool active             = (int)threadIdx.x < block_size;
    bool active_tail        = (int)threadIdx.x >= block_size && (int)threadIdx.x < out_block_size;
    using P                 = typename opus::vector_t<T, pack_size>;
    using OP                = typename opus::vector_t<OutT, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int token_num           = size / hidden_dim;
    int access_id_in_token  = threadIdx.x * pack_size;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int input_idx    = tidx * input_hidden_dim + access_id_in_token;
        int residual_idx = tidx * hidden_dim + access_id_in_token;
        int out_idx      = tidx * out_hidden_dim + access_id_in_token;

        A acc{};
        P vec{};
        P weight_p{};
        if(active)
        {
            vec = ptrs[0][input_idx / pack_size];
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] = upcast_s(vec[v]);
            }

#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = ptrs[r][input_idx / pack_size];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                {
                    acc[v] += upcast_s(vec[v]);
                }
            }

            // Round allreduce result to bf16 and back to f32 before adding residual,
            // matching the numerical behavior of the unfused (allreduce -> bf16 -> add residual) path.
            // Without this, the extra f32 mantissa bits cause 1-ULP divergence that compounds across layers.
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] = upcast_s(downcast_s<T>(acc[v]));
            }

            P res = *reinterpret_cast<P*>(residual_inp + residual_idx);

#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] += upcast_s(res[v]);
            }

#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                vec[v] = downcast_s<T>(acc[v]);
            }

            *reinterpret_cast<P*>(residual_out + residual_idx) = vec;
            weight_p = *reinterpret_cast<P*>(weight + access_id_in_token);
        }
        // padded threads participate in reduction with zero acc but skip output writes
        int padded_block_size = (int)blockDim.x;
        ar_fusion_epilogue<P, A, T, OutT, pack_size, GEMMA_NORM>(
            acc,
            weight_p,
            hidden_dim,
            eps,
            out_idx,
            tidx,
            padded_block_size,
            output,
            scale_out,
            active,
            bf16_output);
        if(active_tail)
        {
            OP zero_pack{};
            *reinterpret_cast<OP*>(output + out_idx) = zero_pack;
        }
    }
    // Pair start_sync with a final barrier before any rank can reuse the
    // registered input buffer or this block's signal slot for the next fused
    // collective. Without it, a faster rank may advance while a peer is still
    // reading the previous invocation, causing silent cross-request corruption.
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// Per-group quant variant of the 1-stage fused allreduce+rmsnorm kernel.
// scale_out shape: (m, hidden_dim / group_size) instead of (m, 1).
template <typename T, typename OutT, int ngpus, bool GEMMA_NORM = false, bool TRANSPOSE_SCALE = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_1stage_per_group(RankData* _dp,
                                             RankSignals sg,
                                             Signal* self_sg,
                                             int rank,
                                             T* __restrict__ residual_inp,
                                             T* __restrict__ residual_out,
                                             OutT* __restrict__ output,
                                             T* __restrict__ weight,
                                             float* __restrict__ scale_out,
                                             int size,
                                             int hidden_dim,
                                             int group_size,
                                             float eps,
                                             T* __restrict__ bf16_output)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    bool active             = (int)threadIdx.x < block_size;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int token_num           = size / hidden_dim;
    int access_id_in_token  = threadIdx.x * pack_size;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int idx = tidx * hidden_dim + access_id_in_token;

        A acc{};
        P vec{};
        P weight_p{};
        if(active)
        {
            vec = ptrs[0][idx / pack_size];
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);

#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = ptrs[r][idx / pack_size];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                    acc[v] += upcast_s(vec[v]);
            }

#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(downcast_s<T>(acc[v]));

            P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] += upcast_s(res[v]);

#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v]);

            *reinterpret_cast<P*>(residual_out + idx) = vec;
            weight_p = *reinterpret_cast<P*>(weight + access_id_in_token);
        }
        int padded_block_size = (int)blockDim.x;
        // token_num == m == size / hidden_dim; the grid-stride loop reuses it as
        // the row count needed by the TRANSPOSE_SCALE (column-major) scale store.
        ar_fusion_epilogue_per_group<P, A, T, OutT, pack_size, GEMMA_NORM, TRANSPOSE_SCALE>(
            acc, weight_p, hidden_dim, eps, idx, tidx, padded_block_size,
            group_size, output, scale_out, active, bf16_output, token_num);
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// Calls launch(TRANSPOSE_SCALE tag, GEMMA_NORM tag) with the two runtime flags
// of the per-group quant launchers turned into compile-time constants.
template <typename Launch>
inline void per_group_launch_flags(Launch&& launch, bool transpose_scale, bool gemma_norm)
{
    auto by_gemma = [&](auto ts_tag) {
        if(gemma_norm)
            launch(ts_tag, std::true_type{});
        else
            launch(ts_tag, std::false_type{});
    };
    if(transpose_scale)
        by_gemma(std::true_type{});
    else
        by_gemma(std::false_type{});
}

template <typename T, typename OutT, int NGPUS>
void allreduce_fusion_kernel_1stage_per_group_launcher(
    RankData* _dp, RankSignals sg, Signal* self_sg, int rank,
    T* residual_inp, T* residual_out, OutT* output, T* weight,
    float* scale_out, int size, int hidden_dim, int group_size,
    float eps, hipStream_t stream, T* bf16_output = nullptr,
    bool transpose_scale = false, bool gemma_norm = false)
{
    auto pack_size  = 16 / sizeof(T);
    int block_size  = hidden_dim / pack_size;
    int padded_size = (block_size + 31) / 32 * 32;
    int m           = size / hidden_dim;
    dim3 block(padded_size);
    // Grid-stride launch: cap blocks at kMaxBlocks so m > kMaxBlocks still works
    // (the kernel loops `for(tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)`).
    dim3 grid(std::min(m, kMaxBlocks));
    // TRANSPOSE_SCALE and GEMMA_NORM picked once at the host so the scale-store
    // index math and the (1 + w) weight are resolved at compile time.
    auto launch = [&](auto ts_tag, auto gn_tag) {
        constexpr bool TRANSPOSE_SCALE = decltype(ts_tag)::value;
        constexpr bool GEMMA_NORM      = decltype(gn_tag)::value;
        allreduce_fusion_kernel_1stage_per_group<T, OutT, NGPUS, GEMMA_NORM, TRANSPOSE_SCALE>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank,
                                         residual_inp, residual_out,
                                         output, weight, scale_out,
                                         size, hidden_dim, group_size, eps,
                                         bf16_output);
    };
    per_group_launch_flags(launch, transpose_scale, gemma_norm);
}

template <typename T, int ngpus, bool GEMMA_NORM = false, bool HADAMARD32 = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_1stage_mxfp4(RankData* _dp,
                                         RankSignals sg,
                                         Signal* self_sg,
                                         int rank,
                                         T* __restrict__ residual_inp,
                                         T* __restrict__ residual_out,
                                         uint8_t* __restrict__ output,
                                         T* __restrict__ weight,
                                         uint8_t* __restrict__ scale_out,
                                         int size,
                                         int hidden_dim,
                                         float eps,
                                         T* __restrict__ bf16_output)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    bool active             = (int)threadIdx.x < block_size;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int token_num           = size / hidden_dim;
    int access_id_in_token  = threadIdx.x * pack_size;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    start_sync<ngpus>(sg, self_sg, rank);
    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int idx = tidx * hidden_dim + access_id_in_token;

        A acc{};
        P vec{};
        P weight_p{};
        if(active)
        {
            vec = ptrs[0][idx / pack_size];
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);
#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = ptrs[r][idx / pack_size];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                    acc[v] += upcast_s(vec[v]);
            }
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(downcast_s<T>(acc[v]));
            P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] += upcast_s(res[v]);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v]);
            *reinterpret_cast<P*>(residual_out + idx) = vec;
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);
            weight_p = *reinterpret_cast<P*>(weight + access_id_in_token);
        }
        int padded_block_size = (int)blockDim.x;
        ar_fusion_epilogue_mxfp4<P, A, T, pack_size, GEMMA_NORM, HADAMARD32>(
            acc, weight_p, hidden_dim, eps, idx, tidx, padded_block_size,
            output, scale_out, active, bf16_output);
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

template <typename T, int NGPUS, bool GEMMA_NORM = false, bool HADAMARD32 = false>
void allreduce_fusion_kernel_1stage_mxfp4_launcher(
    RankData* _dp, RankSignals sg, Signal* self_sg, int rank,
    T* residual_inp, T* residual_out, uint8_t* output, T* weight,
    uint8_t* scale_out, int size, int hidden_dim, float eps,
    hipStream_t stream, T* bf16_output = nullptr)
{
    auto pack_size  = 16 / sizeof(T);
    int block_size  = hidden_dim / pack_size;
    int padded_size = (block_size + 31) / 32 * 32;
    int m           = size / hidden_dim;
    dim3 block(padded_size);
    dim3 grid(std::min(m, kMaxBlocks));
    allreduce_fusion_kernel_1stage_mxfp4<T, NGPUS, GEMMA_NORM, HADAMARD32>
        <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank,
                                     residual_inp, residual_out,
                                     output, weight, scale_out,
                                     size, hidden_dim, eps,
                                     bf16_output);
}

// 2-stage variant of the MXFP4 fused AR+RMSNorm+quant kernel.
// Stage 1: reduce-scatter via shared memory (warp_id picks peer, warp 0 sums)
//          and writes the rounded bf16/fp16 reduction back to every peer's tmp.
// Stage 2: each block reads tmps[rank] (now holding the full all-reduced
//          tensor), adds the residual, RMSNorms, and runs the MXFP4 epilogue.
//
// Compared to the 1-stage variant this:
//   * supports m > kMaxBlocks via grid-stride looping in stage 2,
//   * keeps the stage-1 numerics identical to the per-group 2-stage kernel
//     (sum in fp32, downcast to T before storing in tmp), which matches the
//     unfused (allreduce -> RMSNorm -> dynamic_mxfp4_quant) reference.
template <typename T, int ngpus, bool GEMMA_NORM = false, bool HADAMARD32 = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_2stage_mxfp4(RankData* _dp,
                                         RankSignals sg,
                                         Signal* self_sg,
                                         int rank,
                                         T* __restrict__ residual_inp,
                                         T* __restrict__ residual_out,
                                         uint8_t* __restrict__ output,
                                         T* __restrict__ weight,
                                         uint8_t* __restrict__ scale_out,
                                         int size,
                                         int hidden_dim,
                                         float eps,
                                         T* __restrict__ bf16_output = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    int tnum_gpu            = block_size / ngpus;
    int padded_block_size   = (int)blockDim.x;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    extern __shared__ char smem_buf[];
    P* tmp_smem = reinterpret_cast<P*>(smem_buf);
    bool stage_active = (int)threadIdx.x < block_size;
    int warp_id       = threadIdx.x / tnum_gpu;
    int lane_id       = threadIdx.x % tnum_gpu;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    A acc;
    start_sync<ngpus>(sg, self_sg, rank);

    int size_pack = size / pack_size;
    for(int idx_pack = (blockIdx.x * ngpus + rank) * tnum_gpu + lane_id;
        idx_pack < size_pack;
        idx_pack += gridDim.x * ngpus * tnum_gpu)
    {
        P vec{};
        if(stage_active)
            vec = ptrs[warp_id][idx_pack];
        tmp_smem[threadIdx.x] = vec;
        __syncthreads();
        if(warp_id == 0 && (int)threadIdx.x < tnum_gpu)
        {
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);
#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = tmp_smem[r * tnum_gpu + lane_id];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                    acc[v] += upcast_s(vec[v]);
            }
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v]);
            tmp_smem[lane_id] = vec;
        }
        __syncthreads();
        if(stage_active)
        {
            vec                    = tmp_smem[lane_id];
            tmps[warp_id][idx_pack] = vec;
        }
        __syncthreads();
    }

    int access_id_in_token = threadIdx.x * pack_size;
    bool active            = (int)threadIdx.x < block_size;
    P weight_p{};
    if(active)
        weight_p = *reinterpret_cast<P*>(weight + access_id_in_token);
    end_sync<ngpus>(sg, self_sg, rank);
    int token_num = size / hidden_dim;
    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int idx = tidx * hidden_dim + access_id_in_token;
        A acc{};
        if(active)
        {
            P vec = tmps[rank][idx / pack_size];
            P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] += res[v];
            *reinterpret_cast<P*>(residual_out + idx) = vec;
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);
        }
        ar_fusion_epilogue_mxfp4<P, A, T, pack_size, GEMMA_NORM, HADAMARD32>(
            acc, weight_p, hidden_dim, eps, idx, tidx, padded_block_size,
            output, scale_out, active, bf16_output);
    }
}

template <typename T, int NGPUS, bool GEMMA_NORM = false, bool HADAMARD32 = false>
void allreduce_fusion_kernel_2stage_mxfp4_launcher(
    RankData* _dp, RankSignals sg, Signal* self_sg, int rank,
    T* residual_inp, T* residual_out, uint8_t* output, T* weight,
    uint8_t* scale_out, int size, int hidden_dim, float eps,
    hipStream_t stream, T* bf16_output = nullptr)
{
    constexpr int PACK_SIZE = 16 / sizeof(T);
    int BLOCK_SIZE          = hidden_dim / PACK_SIZE;
    int token_num           = size / hidden_dim;
    if(BLOCK_SIZE % NGPUS != 0)
        throw std::runtime_error(
            "2-stage MXFP4 fused kernel requires hidden_dim/PACK_SIZE divisible by "
            "world_size (warp-per-peer reduce-scatter). Got block_size=" +
            std::to_string(BLOCK_SIZE) + " ngpus=" + std::to_string(NGPUS));
    int padded_block_size = (BLOCK_SIZE + 31) / 32 * 32;
    dim3 threadsPerBlock(padded_block_size);
    token_num = std::min(token_num, kMaxBlocks);
    dim3 numBlocks(token_num);
    size_t smem_size = padded_block_size * sizeof(typename opus::vector_t<T, PACK_SIZE>);
    allreduce_fusion_kernel_2stage_mxfp4<T, NGPUS, GEMMA_NORM, HADAMARD32>
        <<<numBlocks, threadsPerBlock, smem_size, stream>>>(
            _dp, sg, self_sg, rank,
            residual_inp, residual_out, output, weight, scale_out,
            size, hidden_dim, eps, bf16_output);
}

template <typename T, typename OutT, int NGPUS, bool GEMMA_NORM = false>
void allreduce_fusion_kernel_1stage_launcher(RankData* _dp,
                                             RankSignals sg,
                                             Signal* self_sg,
                                             int rank,
                                             T* residual_inp,
                                             T* residual_out,
                                             OutT* output,
                                             T* weight,
                                             float* scale_out,
                                             int size,
                                             int input_hidden_dim,
                                             int hidden_dim,
                                             int out_hidden_dim,
                                             float eps,
                                             hipStream_t stream,
                                             T* bf16_output = nullptr)
{
    constexpr int PACK_SIZE  = 16 / sizeof(T);
    constexpr int WARP_SIZE  = 32;
    int BLOCK_SIZE           = hidden_dim / PACK_SIZE;
    int OUT_BLOCK_SIZE       = out_hidden_dim / PACK_SIZE;
    // pad to next multiple of WARP_SIZE for correct block reduction
    int LAUNCH_THREADS       = ((OUT_BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
    dim3 threadsPerBlock(LAUNCH_THREADS);
    int token_num            = size / hidden_dim;
    dim3 numBlocks(std::min(token_num, kMaxBlocks));
    allreduce_fusion_kernel_1stage<T, OutT, NGPUS, GEMMA_NORM>
        <<<numBlocks, threadsPerBlock, 0, stream>>>(_dp,
                                                    sg,
                                                    self_sg,
                                                    rank,
                                                    residual_inp,
                                                    residual_out,
                                                    output,
                                                    weight,
                                                    scale_out,
                                                    size,
                                                    input_hidden_dim,
                                                    hidden_dim,
                                                    out_hidden_dim,
                                                    eps,
                                                    bf16_output);
}

template <typename T, int PACK_SIZE>
__device__ __forceinline__ typename opus::vector_t<T, PACK_SIZE>
apply_neox_rope_pack_shuffle(
    typename opus::vector_t<T, PACK_SIZE> x,
    const T* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ position_ids,
    int token_id,
    int access_id_in_head,
    int rotary_dim)
{
    using P = typename opus::vector_t<T, PACK_SIZE>;
    const int embed_dim = rotary_dim / 2;
    const int64_t pos_id = position_ids[token_id];
    const T* cache_ptr   = cos_sin_cache + pos_id * (int64_t)rotary_dim;
    T* cos_ptr     = const_cast<T*>(cache_ptr);
    T* sin_ptr     = const_cast<T*>(cache_ptr + embed_dim);

    P cos_vec;
    P sin_vec;
    if (access_id_in_head < rotary_dim) {
        if (access_id_in_head < embed_dim) {
            cos_vec = *reinterpret_cast<P*>(&cos_ptr[access_id_in_head]);
            sin_vec = *reinterpret_cast<P*>(&sin_ptr[access_id_in_head]);
        } else {
            cos_vec = *reinterpret_cast<P*>(&cos_ptr[access_id_in_head - embed_dim]);
            sin_vec = *reinterpret_cast<P*>(&sin_ptr[access_id_in_head - embed_dim]);
        }
    }

    const int partner_delta = embed_dim / PACK_SIZE;
    P y;

#pragma unroll
    for(int i = 0; i < PACK_SIZE; ++i)
    {
        const int dim = access_id_in_head + i;
        if(dim < rotary_dim)
        {
            const float self = static_cast<float>(x[i]);
            const float peer_xor = __shfl_xor(self, partner_delta, 32);
            const float peer_up = __shfl_up(self, partner_delta, 32);
            const float c = static_cast<float>(cos_vec[i]);
            const float s = static_cast<float>(sin_vec[i]);
            y[i] = dim < embed_dim ? downcast_s<T>(self * c - peer_xor * s)
                                   : downcast_s<T>(self * c + peer_up * s);
        }
        else
        {
            y[i] = x[i];
        }
    }
    return y;
}

template <typename T, int ngpus, int WARP_SIZE, bool FUSE_ROPE>
__global__ void __launch_bounds__(1024, 1)
    qknorm_allreduce_fusion_kernel_2stage(RankData* _dp,
                                          RankSignals sg,
                                          Signal* self_sg,
                                          int rank,
                                          T* __restrict__ qkv_in,
                                          T* __restrict__ q_w,
                                          T* __restrict__ k_w,
                                          T* __restrict__ q_out,
                                          T* __restrict__ k_out,
                                          T* __restrict__ v_out,
                                          int token_num,
                                          int hidden_dim_q,
                                          int hidden_dim_k,
                                          int hidden_dim_v,
                                          float eps,
                                          const T* __restrict__ cos_sin_cache,
                                          const int64_t* __restrict__ position_ids,
                                          int head_dim,
                                          int rotary_dim)
{
    constexpr int pack_size = 16 / sizeof(T);
    int hidden_dim_qk       = hidden_dim_q + hidden_dim_k;
    int hidden_dim          = hidden_dim_q + hidden_dim_k + hidden_dim_v;
    bool is_q               = (int)threadIdx.x * pack_size < hidden_dim_q;
    bool is_qk              = (int)threadIdx.x * pack_size < hidden_dim_qk;
    bool is_q_t0            = threadIdx.x == 0;
    bool is_k_t0            = threadIdx.x == (hidden_dim_q / pack_size);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    int access_id_in_token  = threadIdx.x * pack_size;
    int wid                 = threadIdx.x / WARP_SIZE;

    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    start_sync<ngpus>(sg, self_sg, rank);

    __shared__ float smem[32];

    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int idx = tidx * hidden_dim + access_id_in_token;
        P vec = ptrs[rank][idx / pack_size];
        A acc;

        if (is_qk) {
            float sum2 = 0.0f;
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] = upcast_s(vec[v]);
                sum2 += acc[v] * acc[v];
            }
            sum2 = warpReduce<AddFunctor, float, WARP_SIZE>(sum2);
            if (threadIdx.x % WARP_SIZE == 0)
                smem[wid] = sum2;
        }
        __syncthreads();

        if (is_qk) {
            P var_vec{};
            float sum2 = 0.0f;
            if (is_q_t0) {
                for (int i = 0; i < hidden_dim_q / WARP_SIZE / pack_size; ++i)
                    sum2 += smem[i];
                sum2 /= (float)hidden_dim_q;
                *reinterpret_cast<float*>(&var_vec) = sum2;
                tmps[rank][tidx * 2 + 0] = var_vec;
            } else if (is_k_t0) {
                for (int i = hidden_dim_q / WARP_SIZE / pack_size;
                     i < hidden_dim_qk / WARP_SIZE / pack_size; ++i)
                    sum2 += smem[i];
                sum2 /= (float)hidden_dim_k;
                *reinterpret_cast<float*>(&var_vec) = sum2;
                tmps[rank][tidx * 2 + 1] = var_vec;
            }
        } else {
            *reinterpret_cast<P*>(&v_out[tidx * hidden_dim_v +
                                        access_id_in_token - hidden_dim_qk]) = vec;
        }
        __syncthreads();
    }

    end_sync<ngpus>(sg, self_sg, rank);

    for(int tidx = blockIdx.x; tidx < token_num; tidx += gridDim.x)
    {
        int idx = tidx * hidden_dim + access_id_in_token;
        P vec;
        A acc;

        if (is_qk) {
            vec = ptrs[rank][idx / pack_size];
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);

            float sum2 = 0.0f;
            if (is_q_t0) {
                // Sum in rank order so every rank gets the same denominator.
                sum2 = *reinterpret_cast<float*>(&tmps[0][tidx * 2 + 0]);
#pragma unroll
                for(int r = 1; r < ngpus; ++r)
                {
                    auto peer_vec = tmps[r][tidx * 2 + 0];
                    sum2 += *reinterpret_cast<float*>(&peer_vec);
                }
                smem[0] = sum2;
            } else if (is_k_t0) {
                // Sum in rank order so every rank gets the same denominator.
                sum2 = *reinterpret_cast<float*>(&tmps[0][tidx * 2 + 1]);
#pragma unroll
                for(int r = 1; r < ngpus; ++r)
                {
                    auto peer_vec = tmps[r][tidx * 2 + 1];
                    sum2 += *reinterpret_cast<float*>(&peer_vec);
                }
                smem[1] = sum2;
            }
        }
        __syncthreads();

        if (is_q) {
            P weight_p = *reinterpret_cast<P*>(&q_w[access_id_in_token]);
            float denom = rsqrtf(smem[0] / ngpus + eps);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v] * denom * weight_p[v]);
            if constexpr (FUSE_ROPE) {
                const int access_id_in_head = access_id_in_token % head_dim;
                vec = apply_neox_rope_pack_shuffle<T, pack_size>(
                    vec,
                    cos_sin_cache,
                    position_ids,
                    tidx,
                    access_id_in_head,
                    rotary_dim);
            }
            *reinterpret_cast<P*>(&q_out[tidx * hidden_dim_q + access_id_in_token]) = vec;
        } else if (is_qk) {
            const int k_access = access_id_in_token - hidden_dim_q;
            P weight_p = *reinterpret_cast<P*>(&k_w[k_access]);
            float denom = rsqrtf(smem[1] / ngpus + eps);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v] * denom * weight_p[v]);
            if constexpr (FUSE_ROPE) {
                const int access_id_in_head = k_access % head_dim;
                vec = apply_neox_rope_pack_shuffle<T, pack_size>(
                    vec,
                    cos_sin_cache,
                    position_ids,
                    tidx,
                    access_id_in_head,
                    rotary_dim);
            }
            *reinterpret_cast<P*>(&k_out[tidx * hidden_dim_k + k_access]) = vec;
        }
        __syncthreads();
    }
}

template <typename T, int NGPUS, bool FUSE_ROPE>
void qknorm_allreduce_fusion_kernel_2stage_launcher(RankData* _dp,
                                             RankSignals sg,
                                             Signal* self_sg,
                                             int rank,
                                             T* qkv_in,
                                             T* q_w,
                                             T* k_w,
                                             T* q_out,
                                             T* k_out,
                                             T* v_out,
                                             int token_num,
                                             int hidden_dim_q,
                                             int hidden_dim_k,
                                             int hidden_dim_v,
                                             float eps,
                                             const T* cos_sin_cache,
                                             const int64_t* position_ids,
                                             int head_dim,
                                             int rotary_dim,
                                             hipStream_t stream)
{
    constexpr int PACK_SIZE      = 16 / sizeof(T);
    constexpr int WARP_SIZE      = 32;
    constexpr int WARP_WORK_SIZE = WARP_SIZE * PACK_SIZE;
    int hidden_dim               = hidden_dim_q + hidden_dim_k + hidden_dim_v;
    int BLOCK_SIZE               = hidden_dim / PACK_SIZE;
    bool valid = (hidden_dim_q % WARP_WORK_SIZE == 0) && (hidden_dim_k % WARP_WORK_SIZE == 0) && (hidden_dim_v % WARP_WORK_SIZE == 0);
    if (!valid)
        throw std::runtime_error(
            "Invalid qk hidden dim layout for qknorm_allreduce_fusion_kernel_2stage kernel");
    if constexpr(FUSE_ROPE)
    {
        if(cos_sin_cache == nullptr || position_ids == nullptr)
            throw std::runtime_error("qknorm_allreduce rope fusion requires cos_sin_cache and position_ids");
        if(head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0)
            throw std::runtime_error("Invalid head_dim/rotary_dim for qknorm_allreduce rope fusion");
        if(hidden_dim_q % head_dim != 0 || hidden_dim_k % head_dim != 0)
            throw std::runtime_error("q/k hidden dims must be multiples of head_dim for rope fusion");
        if(rotary_dim % (2 * PACK_SIZE) != 0)
            throw std::runtime_error("rotary_dim/2 must be divisible by PACK_SIZE for rope shuffle fusion");
        if(head_dim / PACK_SIZE > WARP_SIZE)
            throw std::runtime_error("rope shuffle fusion requires one head to fit within one warp");
    }
    dim3 threadsPerBlock(BLOCK_SIZE);
    int grid_blocks = std::min(token_num, kMaxBlocks);
    dim3 numBlocks(grid_blocks);
    qknorm_allreduce_fusion_kernel_2stage<T, NGPUS, WARP_SIZE, FUSE_ROPE>
        <<<numBlocks, threadsPerBlock, 0, stream>>>(_dp,
                                                    sg,
                                                    self_sg,
                                                    rank,
                                                    qkv_in,
                                                    q_w,
                                                    k_w,
                                                    q_out,
                                                    k_out,
                                                    v_out,
                                                    token_num,
                                                    hidden_dim_q,
                                                    hidden_dim_k,
                                                    hidden_dim_v,
                                                    eps,
                                                    cos_sin_cache,
                                                    position_ids,
                                                    head_dim,
                                                    rotary_dim);
}

template <typename T, typename OutT, int ngpus, bool GEMMA_NORM = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_2stage(RankData* _dp,
                                   RankSignals sg,
                                   Signal* self_sg,
                                   int rank,
                                   T* __restrict__ residual_inp,
                                   T* __restrict__ residual_out,
                                   OutT* __restrict__ output,
                                   T* __restrict__ weight,
                                   float* __restrict__ scale_out,
                                   int size,
                                   int hidden_dim,
                                   float eps,
                                   T* __restrict__ bf16_output = nullptr,
                                   int norm_rows      = std::numeric_limits<int>::max(),
                                   bool skip_residual = false)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    int tnum_gpu            = block_size / ngpus;
    using P                 = typename opus::vector_t<T, pack_size>;
    using OP                = opus::vector_t<OutT, 16 / sizeof(T)>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    extern __shared__ char smem_buf[];
    P* tmp_smem = reinterpret_cast<P*>(smem_buf);
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    A acc;
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = ((blockIdx.x * ngpus + rank) * tnum_gpu + lane_id) * pack_size; idx < size;
        idx += gridDim.x * ngpus * tnum_gpu * pack_size)
    {
        P vec                 = ptrs[warp_id][idx / pack_size];
        tmp_smem[threadIdx.x] = vec;
        __syncthreads();
        if(warp_id == 0)
        {
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] = upcast_s(vec[v]);
            }
#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = tmp_smem[r * tnum_gpu + lane_id];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                {
                    acc[v] += upcast_s(vec[v]);
                }
            }
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                vec[v] = downcast_s<T>(acc[v]);
            }
            tmp_smem[lane_id] = vec;
        }
        __syncthreads();
        vec                            = tmp_smem[lane_id];
        tmps[warp_id][idx / pack_size] = vec;
        __syncthreads();
    }

    int access_id_in_token = threadIdx.x * pack_size;
    P weight_p             = *reinterpret_cast<P*>(weight + access_id_in_token);
    end_sync<ngpus>(sg, self_sg, rank);
    for(int idx = blockIdx.x * hidden_dim + access_id_in_token, tidx = blockIdx.x; idx < size;
        idx += gridDim.x * hidden_dim, tidx += gridDim.x)
    {
        P vec = tmps[rank][idx / pack_size];
        // Add the residual in fp32 and normalize that sum, as the 1-stage kernel
        // does; only residual_out is rounded to T.
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
        {
            acc[v] = upcast_s(vec[v]);
        }
        if(!skip_residual)
        {
            P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                acc[v] += upcast_s(res[v]);
            }
        }
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
        {
            vec[v] = downcast_s<T>(acc[v]);
        }
        *reinterpret_cast<P*>(residual_out + idx) = vec;
        if(tidx >= norm_rows)
            continue;
        ar_fusion_epilogue<P, A, T, OutT, pack_size, GEMMA_NORM>(
            acc, weight_p, hidden_dim, eps, idx, tidx, block_size, output, scale_out,
            /*active=*/true, bf16_output);
    }
}

template <typename T, typename OutT, int NGPUS, bool GEMMA_NORM = false>
void allreduce_fusion_kernel_2stage_launcher(RankData* _dp,
                                             RankSignals sg,
                                             Signal* self_sg,
                                             int rank,
                                             T* residual_inp,
                                             T* residual_out,
                                             OutT* output,
                                             T* weight,
                                             float* scale_out,
                                             int size,
                                             int hidden_dim,
                                             float eps,
                                             hipStream_t stream,
                                             T* bf16_output     = nullptr,
                                             int num_norm_rows  = -1,
                                             bool skip_residual = false)
{
    constexpr int PACK_SIZE = 16 / sizeof(T);
    int BLOCK_SIZE          = hidden_dim / PACK_SIZE;
    int token_num           = size / hidden_dim;
    // num_norm_rows < 0 normalizes every row.
    int norm_rows = (num_norm_rows < 0 || num_norm_rows > token_num) ? token_num : num_norm_rows;
    dim3 threadsPerBlock(BLOCK_SIZE);
    token_num = std::min(token_num, kMaxBlocks);
    dim3 numBlocks(token_num);
    size_t smem_size = BLOCK_SIZE * sizeof(typename opus::vector_t<T, PACK_SIZE>);
    allreduce_fusion_kernel_2stage<T, OutT, NGPUS, GEMMA_NORM>
        <<<numBlocks, threadsPerBlock, smem_size, stream>>>(_dp,
                                                            sg,
                                                            self_sg,
                                                            rank,
                                                            residual_inp,
                                                            residual_out,
                                                            output,
                                                            weight,
                                                            scale_out,
                                                            size,
                                                            hidden_dim,
                                                            eps,
                                                            bf16_output,
                                                            norm_rows,
                                                            skip_residual);
}

// Per-group quant variant of the 2-stage kernel.
template <typename T, typename OutT, int ngpus, bool GEMMA_NORM = false, bool TRANSPOSE_SCALE = false>
__global__ void __launch_bounds__(1024, 1)
    allreduce_fusion_kernel_2stage_per_group(RankData* _dp,
                                             RankSignals sg,
                                             Signal* self_sg,
                                             int rank,
                                             T* __restrict__ residual_inp,
                                             T* __restrict__ residual_out,
                                             OutT* __restrict__ output,
                                             T* __restrict__ weight,
                                             float* __restrict__ scale_out,
                                             int size,
                                             int hidden_dim,
                                             int group_size,
                                             float eps,
                                             T* __restrict__ bf16_output = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    int tnum_gpu            = block_size / ngpus;
    int m                   = size / hidden_dim;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    extern __shared__ char smem_buf[];
    P* tmp_smem = reinterpret_cast<P*>(smem_buf);
    int warp_id = threadIdx.x / tnum_gpu;
    int lane_id = threadIdx.x % tnum_gpu;
    const P* ptrs[ngpus];
    P* tmps[ngpus];
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        ptrs[i] = (const P*)_dp->ptrs[i];
        tmps[i] = get_tmp_buf<P>(sg.signals[i]);
    }
    A acc;
    start_sync<ngpus>(sg, self_sg, rank);

    for(int idx = ((blockIdx.x * ngpus + rank) * tnum_gpu + lane_id) * pack_size; idx < size;
        idx += gridDim.x * ngpus * tnum_gpu * pack_size)
    {
        P vec                 = ptrs[warp_id][idx / pack_size];
        tmp_smem[threadIdx.x] = vec;
        __syncthreads();
        if(warp_id == 0)
        {
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                acc[v] = upcast_s(vec[v]);
#pragma unroll
            for(int r = 1; r < ngpus; ++r)
            {
                vec = tmp_smem[r * tnum_gpu + lane_id];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                    acc[v] += upcast_s(vec[v]);
            }
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
                vec[v] = downcast_s<T>(acc[v]);
            tmp_smem[lane_id] = vec;
        }
        __syncthreads();
        vec                            = tmp_smem[lane_id];
        tmps[warp_id][idx / pack_size] = vec;
        __syncthreads();
    }

    int access_id_in_token = threadIdx.x * pack_size;
    P weight_p             = *reinterpret_cast<P*>(weight + access_id_in_token);
    end_sync<ngpus>(sg, self_sg, rank);
    for(int idx = blockIdx.x * hidden_dim + access_id_in_token, tidx = blockIdx.x; idx < size;
        idx += gridDim.x * hidden_dim, tidx += gridDim.x)
    {
        P vec = tmps[rank][idx / pack_size];
        P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
            vec[v] += res[v];
        *reinterpret_cast<P*>(residual_out + idx) = vec;
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
            acc[v] = upcast_s(vec[v]);
        ar_fusion_epilogue_per_group<P, A, T, OutT, pack_size, GEMMA_NORM, TRANSPOSE_SCALE>(
            acc, weight_p, hidden_dim, eps, idx, tidx, block_size,
            group_size, output, scale_out, /*active=*/true, bf16_output,
            m);
    }
}

template <typename T, typename OutT, int NGPUS>
void allreduce_fusion_kernel_2stage_per_group_launcher(
    RankData* _dp, RankSignals sg, Signal* self_sg, int rank,
    T* residual_inp, T* residual_out, OutT* output, T* weight,
    float* scale_out, int size, int hidden_dim, int group_size,
    float eps, hipStream_t stream, T* bf16_output = nullptr,
    bool transpose_scale = false, bool gemma_norm = false)
{
    constexpr int PACK_SIZE = 16 / sizeof(T);
    int BLOCK_SIZE          = hidden_dim / PACK_SIZE;
    int token_num           = size / hidden_dim;
    dim3 threadsPerBlock(BLOCK_SIZE);
    token_num = std::min(token_num, kMaxBlocks);
    dim3 numBlocks(token_num);
    size_t smem_size = BLOCK_SIZE * sizeof(typename opus::vector_t<T, PACK_SIZE>);
    auto launch = [&](auto ts_tag, auto gn_tag) {
        constexpr bool TRANSPOSE_SCALE = decltype(ts_tag)::value;
        constexpr bool GEMMA_NORM      = decltype(gn_tag)::value;
        allreduce_fusion_kernel_2stage_per_group<T, OutT, NGPUS, GEMMA_NORM, TRANSPOSE_SCALE>
            <<<numBlocks, threadsPerBlock, smem_size, stream>>>(
                _dp, sg, self_sg, rank,
                residual_inp, residual_out, output, weight, scale_out,
                size, hidden_dim, group_size, eps, bf16_output);
    };
    per_group_launch_flags(launch, transpose_scale, gemma_norm);
}

template <typename T, typename OutT, bool GEMMA_NORM = false>
__global__ void __launch_bounds__(1024, 1)
    local_device_load_rmsnorm_quant_naive(RankSignals sg,
                                          int rank,
                                          T* __restrict__ residual_inp,
                                          T* __restrict__ residual_out,
                                          OutT* __restrict__ output,
                                          T* __restrict__ weight,
                                          float* __restrict__ scale_out,
                                          int size,
                                          int hidden_dim,
                                          float eps,
                                          T* __restrict__ bf16_output = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    P* tmps                 = get_tmp_buf<P>(sg.signals[rank]);
    int access_id_in_token  = threadIdx.x * pack_size;
    P weight_p              = *reinterpret_cast<P*>(weight + access_id_in_token);
    int idx                 = blockIdx.x * hidden_dim + access_id_in_token;
    int tidx                = blockIdx.x;
    {
        A acc;
        P vec = tmps[idx / pack_size];
        P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
        {
            vec[v] += res[v];
        }
        *reinterpret_cast<P*>(residual_out + idx) = vec;
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
        {
            acc[v] = upcast_s(vec[v]);
        }
        ar_fusion_epilogue<P, A, T, OutT, pack_size, GEMMA_NORM>(
            acc, weight_p, hidden_dim, eps, idx, tidx, block_size, output, scale_out,
            /*active=*/true, bf16_output);
    }
}

// Per-group quant variant of the naive local device load kernel.
template <typename T, typename OutT, bool GEMMA_NORM = false, bool TRANSPOSE_SCALE = false>
__global__ void __launch_bounds__(1024, 1)
    local_device_load_rmsnorm_quant_per_group_naive(RankSignals sg,
                                                    int rank,
                                                    T* __restrict__ residual_inp,
                                                    T* __restrict__ residual_out,
                                                    OutT* __restrict__ output,
                                                    T* __restrict__ weight,
                                                    float* __restrict__ scale_out,
                                                    int size,
                                                    int hidden_dim,
                                                    int group_size,
                                                    float eps,
                                                    T* __restrict__ bf16_output = nullptr)
{
    constexpr int pack_size = 16 / sizeof(T);
    int block_size          = hidden_dim / pack_size;
    int m                   = size / hidden_dim;
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    P* tmps                 = get_tmp_buf<P>(sg.signals[rank]);
    int access_id_in_token  = threadIdx.x * pack_size;
    P weight_p              = *reinterpret_cast<P*>(weight + access_id_in_token);
    int idx                 = blockIdx.x * hidden_dim + access_id_in_token;
    int tidx                = blockIdx.x;
    {
        A acc;
        P vec = tmps[idx / pack_size];
        P res = *reinterpret_cast<P*>(residual_inp + idx);
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
            vec[v] += res[v];
        *reinterpret_cast<P*>(residual_out + idx) = vec;
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
            acc[v] = upcast_s(vec[v]);
        ar_fusion_epilogue_per_group<P, A, T, OutT, pack_size, GEMMA_NORM, TRANSPOSE_SCALE>(
            acc, weight_p, hidden_dim, eps, idx, tidx, block_size,
            group_size, output, scale_out, /*active=*/true, bf16_output,
            m);
    }
}

template <typename T, typename OutT, int NGPUS>
void allreduce_fusion_kernel_split_per_group_launcher(RankData* _dp,
                                                      RankSignals sg,
                                                      Signal* self_sg,
                                                      int rank,
                                                      T* residual_inp,
                                                      T* residual_out,
                                                      OutT* output,
                                                      T* weight,
                                                      float* scale_out,
                                                      int size,
                                                      int hidden_dim,
                                                      int group_size,
                                                      float eps,
                                                      hipStream_t stream,
                                                      T* bf16_output = nullptr,
                                                      bool transpose_scale = false,
                                                      bool gemma_norm      = false)
{
    // step 1: reduce-scatter + allgather cross device store (same as per-token)
    dim3 block(512);
    int block_num = ((size / NGPUS) + 512 - 1) / 512;
    dim3 grid(std::min(block_num, 80));
    int m = size / hidden_dim;
    switch(NGPUS)
    {
    case 8:
        reduce_scatter_cross_device_store<T, 8>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    case 4:
        reduce_scatter_cross_device_store<T, 4>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    case 2:
        reduce_scatter_cross_device_store<T, 2>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    default:
        throw std::runtime_error("unsupported NGPUS=" + std::to_string(NGPUS));
    }
    // step 2: local device load + rmsnorm + per-group quant (+ optional bf16 mirror)
    constexpr int PACK_SIZE = 16 / sizeof(T);
    int BLOCK_SIZE          = hidden_dim / PACK_SIZE;
    int nblocks             = size / hidden_dim;
    dim3 threadsPerBlock(BLOCK_SIZE);
    dim3 numBlocks(nblocks);
    auto launch = [&](auto ts_tag, auto gn_tag) {
        constexpr bool TRANSPOSE_SCALE = decltype(ts_tag)::value;
        constexpr bool GEMMA_NORM      = decltype(gn_tag)::value;
        local_device_load_rmsnorm_quant_per_group_naive<T, OutT, GEMMA_NORM, TRANSPOSE_SCALE>
            <<<numBlocks, threadsPerBlock, 0, stream>>>(
                sg, rank, residual_inp, residual_out, output, weight, scale_out,
                size, hidden_dim, group_size, eps, bf16_output);
    };
    per_group_launch_flags(launch, transpose_scale, gemma_norm);
}

template <typename T, typename OutT, int NGPUS, bool GEMMA_NORM = false>
void allreduce_fusion_kernel_split_launcher(RankData* _dp,
                                            RankSignals sg,
                                            Signal* self_sg,
                                            int rank,
                                            T* residual_inp,
                                            T* residual_out,
                                            OutT* output,
                                            T* weight,
                                            float* scale_out,
                                            int size,
                                            int hidden_dim,
                                            float eps,
                                            hipStream_t stream,
                                            T* bf16_output = nullptr)
{
    // step 1, run reduce-scatter + allgather cross device save
    dim3 block(512);
    int block_num = ((size / NGPUS) + 512 - 1) / 512;
    dim3 grid(std::min(block_num, 80));
    int m = size / hidden_dim;
    switch(NGPUS)
    {
    case 8:
        reduce_scatter_cross_device_store<T, 8>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    case 4:
        reduce_scatter_cross_device_store<T, 4>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    case 2:
        reduce_scatter_cross_device_store<T, 2>
            <<<grid, block, 0, stream>>>(_dp, sg, self_sg, rank, m, hidden_dim, hidden_dim);
        break;
    default: throw std::runtime_error("fused allreduce rmsnorm: unsupported NGPUS=" + std::to_string(NGPUS));
    }
    // step 2, run allgather local device load + rmsnorm + quant
    constexpr int PACK_SIZE = 16 / sizeof(T);
    int BLOCK_SIZE          = hidden_dim / PACK_SIZE;
    int nblocks             = size / hidden_dim;
    dim3 threadsPerBlock(BLOCK_SIZE);
    dim3 numBlocks(nblocks);
    local_device_load_rmsnorm_quant_naive<T, OutT, GEMMA_NORM>
        <<<numBlocks, threadsPerBlock, 0, stream>>>(
            sg, rank, residual_inp, residual_out, output, weight, scale_out, size, hidden_dim, eps,
            bf16_output);
}

// Stage 2 for split AR+MHC(post) is launched via optimized mhc_post kernels on the
// IPC tmp buffer (see launch_mhc_post_raw in fused_ar_mhc_post.cu).

template <typename T, int NGPUS>
void allreduce_mhc_post_split_launcher(RankData* _dp,
                                       RankSignals sg,
                                       Signal* self_sg,
                                       int rank,
                                       T* next_residual,
                                       T* residual,
                                       float* post_layer_mix,
                                       float* comb_res_mix,
                                       int m,
                                       int input_hidden_dim,
                                       int hidden_size,
                                       int residual_stride,
                                       hipStream_t stream)
{
    const int size = m * input_hidden_dim;
    dim3 block(512);
    int block_num = ((size / NGPUS) + 512 - 1) / 512;
    dim3 grid(std::min(block_num, kMaxBlocks));
    switch(NGPUS)
    {
    case 8:
        reduce_scatter_cross_device_store<T, 8><<<grid, block, 0, stream>>>(
            _dp, sg, self_sg, rank, m, hidden_size, input_hidden_dim);
        break;
    case 4:
        reduce_scatter_cross_device_store<T, 4><<<grid, block, 0, stream>>>(
            _dp, sg, self_sg, rank, m, hidden_size, input_hidden_dim);
        break;
    case 2:
        reduce_scatter_cross_device_store<T, 2><<<grid, block, 0, stream>>>(
            _dp, sg, self_sg, rank, m, hidden_size, input_hidden_dim);
        break;
    default:
        throw std::runtime_error("AR+MHC post split epilogue: unsupported NGPUS=" +
                                 std::to_string(NGPUS));
    }
}

using IPC_KEY = std::array<uint8_t, sizeof(hipIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(hipIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(hipIpcMemHandle_t));

// Large-M AR+MHC(post) epilogue: reduce input across ranks and write next_residual
// directly. This mirrors mhc_post's math but avoids materializing layer_input.
template <typename T, int ngpus, int hc_mult, bool two_way>
__global__ void __launch_bounds__(1024, 1) allreduce_mhc_post_large_m_kernel(
    RankData* _dp,
    RankSignals sg,
    Signal* self_sg,
    int rank,
    T* __restrict__ next_residual,
    T* __restrict__ residual,
    float* __restrict__ post_layer_mix,
    float* __restrict__ comb_res_mix,
    int m,
    int input_hidden_dim,
    int hidden_size,
    int residual_stride)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P                 = typename opus::vector_t<T, pack_size>;
    using A                 = typename opus::vector_t<opus::fp32_t, pack_size>;
    static_assert(hc_mult == 4, "AR+MHC post epilogue currently supports hc_mult=4");

    const int n_packs = hidden_size / pack_size;
    const int lane    = two_way ? (threadIdx.x % n_packs) : threadIdx.x;
    const int group   = two_way ? (threadIdx.x / n_packs) : 0;
    __shared__ P s_reduced[512];
    const P* ptrs[ngpus];
#pragma unroll
    for(int r = 0; r < ngpus; ++r)
    {
        ptrs[r] = reinterpret_cast<const P*>(_dp->ptrs[r]);
    }

    start_sync<ngpus>(sg, self_sg, rank);
    for(int row = blockIdx.x; row < m; row += gridDim.x)
    {
        P reduced_pack;
        if constexpr(two_way)
        {
            if(group == 0)
            {
                const int input_pack_idx = row * (input_hidden_dim / pack_size) + lane;
                s_reduced[lane]          = packed_reduce<P, ngpus, A>(ptrs, input_pack_idx);
            }
            __syncthreads();
            reduced_pack = s_reduced[lane];
        }
        else
        {
            const int input_pack_idx = row * (input_hidden_dim / pack_size) + lane;
            reduced_pack             = packed_reduce<P, ngpus, A>(ptrs, input_pack_idx);
        }
        A reduced;
#pragma unroll
        for(int v = 0; v < pack_size; ++v)
            reduced[v] = upcast_s(reduced_pack[v]);

#pragma unroll
        for(int iter = 0; iter < (two_way ? 2 : hc_mult); ++iter)
        {
            const int out_h = two_way ? (iter * 2 + group) : iter;
            A out;
            const float post_v = post_layer_mix[row * hc_mult + out_h];
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                out[v] = reduced[v] * post_v;
            }

#pragma unroll
            for(int in_h = 0; in_h < hc_mult; ++in_h)
            {
                const float comb_v = comb_res_mix[row * hc_mult * hc_mult + in_h * hc_mult + out_h];
                const int residual_pack_idx =
                    (row * residual_stride + in_h * hidden_size) / pack_size + lane;
                P residual_pack = reinterpret_cast<P*>(residual)[residual_pack_idx];
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                {
                    out[v] += upcast_s(residual_pack[v]) * comb_v;
                }
            }

            P out_pack = downcast<P>(out);
            const int out_pack_idx =
                (row * residual_stride + out_h * hidden_size) / pack_size + lane;
            reinterpret_cast<P*>(next_residual)[out_pack_idx] = out_pack;
        }
        if constexpr(two_way)
            __syncthreads();
    }
    end_sync<ngpus, true>(sg, self_sg, rank);
}

// ===========================================================================
// LL / LL128 low-latency small-message all-reduce (gfx9 POC kernels)
// ===========================================================================
// Two flag-in-data, zero-GPU-barrier all-reduce kernels for small messages:
//   * ar_ll_gfx9       — LL, 16B lines carrying 8B payload + epoch flags.
//   * ar_ll128_unroll2 — LL128, 128B/16-lane lines, 15 payload words + 1 flag.
// Both stage into a per-rank scratch that peers write into and the owner polls
// (spinning on a per-epoch flag), then reduce in fp32. The scratch is the
// meta/Signal buffer's kLLScratchBytes region between the Signal and the tmp
// buffer, already IPC-exchanged at construction. A peer's scratch base is
// therefore (char*)sg_.signals[peer] + sizeof(Signal). The per-epoch flag +
// double-buffered banks keep scratch reuse safe across CUDA-graph replay.

// 16-byte LL line: two (4B data, 4B flag) pairs carrying 8B of payload.
union LLPackedMsg
{
    struct
    {
        uint32_t data0;
        uint32_t flag0;
        uint32_t data1;
        uint32_t flag1;
    };
    uint4 raw;
};
static_assert(sizeof(LLPackedMsg) == 16, "LLPackedMsg must be exactly 16 bytes");

// gfx9 16B single-transaction store/load: a 16B vector via nontemporal
// store/load lowers to a single global_store/load_dwordx4 (nt).
using llx_v4u = __attribute__((__vector_size__(4 * sizeof(unsigned int)))) unsigned int;

DINLINE void ll_store_b128(uint32_t* dst, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3)
{
    union
    {
        llx_v4u  v;
        uint32_t w[4];
    } u;
    u.w[0] = a0;
    u.w[1] = a1;
    u.w[2] = a2;
    u.w[3] = a3;
    __builtin_nontemporal_store(u.v, reinterpret_cast<llx_v4u*>(dst));
    asm volatile("" ::: "memory");
}

template <typename T>
DINLINE void remote_store_b128(uint32_t* dst, opus::vector_t<T, 16 / sizeof(T)> data)
{
  union
  {
    llx_v4u v;
    T w[16 / sizeof(T)];
  } u;
#pragma unroll
  for (int i = 0; i < 16 / sizeof(T); ++i)
  {
    u.w[i] = data[i];
  }
  __builtin_nontemporal_store(u.v, reinterpret_cast<llx_v4u*>(dst));
  asm volatile("" ::: "memory");
}

template <typename T>
DINLINE void remote_load_b128(const uint32_t* src, opus::vector_t<T, 16 / sizeof(T)>& data)
{
  asm volatile("" ::: "memory");
  union
  {
    llx_v4u v;
    T w[16 / sizeof(T)];
  } u;
  u.v = __builtin_nontemporal_load(reinterpret_cast<llx_v4u*>(const_cast<uint32_t*>(src)));
#pragma unroll
  for (int i = 0; i < 16 / sizeof(T); ++i)
  {
    data[i] = u.w[i];
  }
}

DINLINE void ll_load_b128(
    const uint32_t* src, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    asm volatile("" ::: "memory");
    union
    {
        llx_v4u  v;
        uint32_t w[4];
    } u;
    u.v = __builtin_nontemporal_load(reinterpret_cast<llx_v4u*>(const_cast<uint32_t*>(src)));
    o0  = u.w[0];
    o1  = u.w[1];
    o2  = u.w[2];
    o3  = u.w[3];
}

// d = d + a for one 8B payload (two 4B words), rounded to T per element so the
// published value matches what a separate elementwise add would have produced.
template <typename T>
DINLINE void ll_add_payload(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1)
{
    constexpr int LP = 8 / sizeof(T);
    using PL         = typename opus::vector_t<T, LP>;
    const uint32_t dw[2] = {d0, d1};
    const uint32_t aw[2] = {a0, a1};
    PL pd = *reinterpret_cast<const PL*>(dw);
    PL pa = *reinterpret_cast<const PL*>(aw);
#pragma unroll
    for(int j = 0; j < LP; ++j)
        pd[j] = downcast_s<T>(upcast_s(pd[j]) + upcast_s(pa[j]));
    uint32_t rw[2];
    __builtin_memcpy(rw, &pd, 8);
    d0 = rw[0];
    d1 = rw[1];
}

// out = a + b over 16B packs. Stages the summed input into the registered
// buffer for all-reduce paths that read peer inputs over IPC.
template <typename T>
__global__ void __launch_bounds__(256) ar_add_inputs(
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ out, size_t nPacks)
{
    constexpr int N = 16 / sizeof(T);
    using P         = opus::vector_t<T, N>;
    for(size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nPacks;
        i += (size_t)gridDim.x * blockDim.x)
    {
        P va = reinterpret_cast<const P*>(a)[i];
        packed_assign_add<T, N>(va, reinterpret_cast<const P*>(b)[i]);
        reinterpret_cast<P*>(out)[i] = va;
    }
}

// LL flat all-reduce. 1D grid over 8-byte packets.
//
// Phase 1 (publish): rank writes its full sendbuff into every peer's scratch at
// slot[rank], as LL lines carrying the epoch flag.
// Phase 2 (reduce): rank polls its own scratch slots for the other ranks
// (waiting on the flag), sums them with its own sendbuff (fp32 accumulation),
// and writes recvbuff. Self is read directly from sendbuff.
//
// Graph-safe device epoch: each block owns a persistent device flag
// block_flags[blockIdx.x] that the kernel itself bumps. Scratch is
// double-buffered (bank = epoch & 1); the per-epoch flag disambiguates stale
// lines, so no clearing is needed and it survives CUDA-graph replay.
//
// HAS_ADDEND: reduce (sendbuff + addend) instead of sendbuff. The addend is only
// read locally, so it needs no IPC registration.
template <typename T, int ngpus, int BLOCK_SIZE = 256, bool HAS_ADDEND = false>
__global__ void __launch_bounds__(BLOCK_SIZE) ar_ll_gfx9(
    T* const* __restrict__ peer_scratch, // ngpus scratch bases (device table)
    T* __restrict__ recvbuff,
    const T* __restrict__ sendbuff,
    size_t nPk,          // number of 8-byte packets = bytes / 8
    int rank,
    uint32_t* __restrict__ block_flags, // device array[gridDim.x], persisted
    size_t slotStridePk = kLLPocSlotCapPk, // per-rank slot capacity in packets
    const T* __restrict__ addend = nullptr)
{
    constexpr int LP = 8 / sizeof(T); // elements per 8-byte payload
    using PL         = typename opus::vector_t<T, LP>;
    using AL         = typename opus::vector_t<opus::fp32_t, LP>;
    const size_t slot = slotStridePk;

    __shared__ uint32_t s_flag;
    if(threadIdx.x == 0)
    {
        uint32_t f = block_flags[blockIdx.x] + 1u;
        if(f == 0u)
            f = 1u; // flag is never 0 (0 == cleared scratch)
        s_flag = f;
    }
    __syncthreads();
    const uint32_t flag        = s_flag;
    const size_t   bankOffPkts = (size_t)(flag & 1u) * (size_t)ngpus * slot;

    const size_t gtid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    const uint32_t* in  = reinterpret_cast<const uint32_t*>(sendbuff);
    const uint32_t* add = reinterpret_cast<const uint32_t*>(addend);

    // Phase 1: publish my payload into every peer's slot[rank].
    for(size_t pk = gtid; pk < nPk; pk += stride)
    {
        uint32_t d0 = in[2 * pk];
        uint32_t d1 = in[2 * pk + 1];
        if constexpr(HAS_ADDEND)
            ll_add_payload<T>(d0, d1, add[2 * pk], add[2 * pk + 1]);
#pragma unroll
        for(int r = 1; r < ngpus; ++r)
        {
            int          peer = (rank + r) % ngpus;
            LLPackedMsg* dst  = reinterpret_cast<LLPackedMsg*>(peer_scratch[peer]) +
                               bankOffPkts + (size_t)rank * slot;
            ll_store_b128(reinterpret_cast<uint32_t*>(&dst[pk]), d0, flag, d1, flag);
        }
    }

    // Phase 2: poll my slots for the other ranks, reduce with my own data.
    LLPackedMsg* myBase =
        reinterpret_cast<LLPackedMsg*>(peer_scratch[rank]) + bankOffPkts;
    for(size_t pk = gtid; pk < nPk; pk += stride)
    {
        PL selfv;
        if constexpr(HAS_ADDEND)
        {
            uint32_t sw[2] = {in[2 * pk], in[2 * pk + 1]};
            ll_add_payload<T>(sw[0], sw[1], add[2 * pk], add[2 * pk + 1]);
            selfv = *reinterpret_cast<const PL*>(sw);
        }
        else
        {
            selfv = *reinterpret_cast<const PL*>(&in[2 * pk]);
        }
        AL acc;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            acc[j] = upcast_s(selfv[j]);

        uint32_t load_reg[ngpus - 1][4];
        volatile LLPackedMsg* src[ngpus - 1];
#pragma unroll
        for (int i = 1; i < ngpus; ++i)
        {
          int peer = (i - 1) + (i - 1 >= rank);
          src[i - 1] = myBase + (size_t)peer * slot;
        }
        bool still_loop;
        do
        {
          still_loop = false;
#pragma unroll
          for (int i = 0; i < ngpus - 1; ++i)
          {
            ll_load_b128(
                reinterpret_cast<const uint32_t*>(const_cast<LLPackedMsg*>(&src[i][pk])),
                load_reg[i][0], load_reg[i][1], load_reg[i][2], load_reg[i][3]
            );
          }
#pragma unroll
          for (int i = 0; i < ngpus - 1; ++i)
          {
            still_loop = still_loop || load_reg[i][1] != flag;
            still_loop = still_loop || load_reg[i][3] != flag;
          }
        } while (still_loop);
#pragma unroll
        for (int i = 0; i < ngpus - 1; ++i)
        {
          const uint32_t w[2] = {load_reg[i][0], load_reg[i][2]};
          PL pv = *reinterpret_cast<const PL*>(w);
#pragma unroll
          for (int j = 0; j < LP; ++j)
          {
            // Insert the local value at its rank, not before all peers.
            if(i == 0 && rank != 0)
                acc[j] = upcast_s(pv[j]);
            else
                acc[j] += upcast_s(pv[j]);
            if(i + 1 == rank)
                acc[j] += upcast_s(selfv[j]);
          }
        }

        PL ov;
#pragma unroll
        for(int j = 0; j < LP; ++j)
            ov[j] = downcast_s<T>(acc[j]);
        reinterpret_cast<PL*>(recvbuff)[pk] = ov;
    }

    if(threadIdx.x == 0)
        block_flags[blockIdx.x] = flag;
}

// ---------------------------------------------------------------------------
// LL128: 128B / 16-lane lines, 15 payload words + 1 flag word. Same
// double-buffered scratch model as ar_ll_gfx9 above; only the line geometry
// (128B / 16 lanes) and the paired-b128 access pattern differ.
// ---------------------------------------------------------------------------

constexpr int    kLL128MaxBlocks = 80;
constexpr int    kLL128LineElems = 16;
constexpr int    kLL128DataElems = 15;
constexpr int    kLL128FlagElem  = 15;
constexpr int    kLL128Lanes     = 16;

struct LLLine128
{
    uint64_t w[kLL128LineElems];
};
static_assert(sizeof(LLLine128) == 128, "LLLine128 must be exactly 128 bytes");

__host__ __device__ __forceinline__ size_t ll128NumLines(size_t nWords)
{
    return (nWords + (size_t)kLL128DataElems - 1) / (size_t)kLL128DataElems;
}

// Add two 8B payload words element-wise in fp32 (matches ar_ll_gfx9 accumulate).
template <typename T>
DINLINE uint64_t ll128_add_word(uint64_t a, uint64_t b)
{
    constexpr int LP = 8 / sizeof(T);
    using PL         = typename opus::vector_t<T, LP>;
    PL pa = *reinterpret_cast<const PL*>(&a);
    PL pb = *reinterpret_cast<const PL*>(&b);
    PL pr;
#pragma unroll
    for(int j = 0; j < LP; ++j)
        pr[j] = downcast_s<T>(upcast_s(pa[j]) + upcast_s(pb[j]));
    uint64_t r;
    __builtin_memcpy(&r, &pr, 8);
    return r;
}

// Per-block epoch (graph-safe).
DINLINE uint32_t ll128EpochBegin(const uint32_t* __restrict__ epochDev,
                                 int flatBlockId,
                                 uint32_t& s_flag)
{
    if(threadIdx.x == 0)
    {
        uint32_t f = epochDev[flatBlockId] + 1u;
        if(f == 0u)
            f = 2u; // skip 0 sentinel; preserve bank parity
        s_flag = f;
    }
    __syncthreads();
    return s_flag;
}

DINLINE void ll128EpochEnd(uint32_t* __restrict__ epochDev,
                           int flatBlockId,
                           int total,
                           int epochLen,
                           uint32_t flag)
{
    if(threadIdx.x == 0)
    {
        for(int e = flatBlockId; e < epochLen; e += total)
            epochDev[e] = flag;
    }
}
template <typename T>
__device__ void ll128_store_b128(opus::vector_t<T, 16 / sizeof(T)> data, uint32_t* dst)
{
  union
  {
    llx_v4u v;
    opus::vector_t<T, 16 / sizeof(T)> vec;
  } u;
  u.vec = data;
  __builtin_nontemporal_store(u.v, reinterpret_cast<llx_v4u*>(dst));
  asm volatile("" ::: "memory");
}

template <typename T>
__device__ void ll128_load_b128(opus::vector_t<T, 16 / sizeof(T)>& data, uint32_t* src)
{
  asm volatile("" ::: "memory");
  union
  {
    llx_v4u v;
    opus::vector_t<T, 16 / sizeof(T)> vec;
  } u;
  u.v = __builtin_nontemporal_load(reinterpret_cast<llx_v4u*>(const_cast<uint32_t*>(src)));
  data = u.vec;
}

DINLINE void ll128_check_flag(uint32_t& flag0, uint32_t& flag1, uint32_t* src)
{
  asm volatile("" ::: "memory");
  union
  {
    llx_v4u v;
    uint32_t w[4];
  } u;
  u.v = __builtin_nontemporal_load(reinterpret_cast<llx_v4u*>(const_cast<uint32_t*>(src)));
  flag0 = u.w[2];
  flag1 = u.w[3];
}

template <typename T, bool HAS_ADDEND>
__device__ __forceinline__ opus::vector_t<T, 16 / sizeof(T)>
ll128_load_pack(const T* hbm_buffer, const T* addend, int pack_index)
{
  using P = opus::vector_t<T, 16 / sizeof(T)>;
  P v = *(reinterpret_cast<const P*>(hbm_buffer) + pack_index);
  if constexpr (HAS_ADDEND)
  {
    P a = *(reinterpret_cast<const P*>(addend) + pack_index);
    packed_assign_add<T, 16 / sizeof(T)>(v, a);
  }
  return v;
}

template <typename T, bool HAS_ADDEND = false>
__device__ void loadDataFromHBMToReg(
    int group_index, int lane_index, int total_group, int last_group_pack_num, uint32_t flag,
    const T* hbm_buffer, opus::vector_t<T, 16 / sizeof(T)> (&dst_reg)[2],
    const T* addend = nullptr
)
{
  constexpr int pack_per_group = 15;
  if (group_index != total_group - 1)
  {
    dst_reg[0] = ll128_load_pack<T, HAS_ADDEND>(
        hbm_buffer, addend, group_index * pack_per_group + lane_index);
    if (lane_index < 7)
    {
      dst_reg[1] = ll128_load_pack<T, HAS_ADDEND>(
          hbm_buffer, addend, group_index * pack_per_group + lane_index + 8);
    }
    else
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = flag;
      }
    }
  }
  else // last group
  {
    if (lane_index < last_group_pack_num)
    {
      dst_reg[0] = ll128_load_pack<T, HAS_ADDEND>(
          hbm_buffer, addend, group_index * pack_per_group + lane_index);
    }
    else
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[0]) + i) = 0;
      }
    }

    if (lane_index < last_group_pack_num - 8)
    {
      dst_reg[1] = ll128_load_pack<T, HAS_ADDEND>(
          hbm_buffer, addend, group_index * pack_per_group + 8 + lane_index);
    }
    else if (lane_index == 7)
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = flag;
      }
    }
    else
    {
#pragma unroll
      for (int i = 0; i < 4; ++i)
      {
        *(reinterpret_cast<uint32_t*>(&dst_reg[1]) + i) = 0;
      }
    }
  }

  if (lane_index == 7)
  {
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
      dst_reg[1][i] = dst_reg[0][4 + i];
      dst_reg[0][4 + i] = dst_reg[1][4 + i];
    }
  }
}

#define LL128_MAX_BLOCK_NUM 192

// LL128 unroll2 1-shot all-reduce. 2B dtype only (fp16 / bf16). 8-lane groups,
// 15-pack lines. Internally resets the per-block epoch up to LL128_MAX_BLOCK_NUM.
// HAS_ADDEND: reduce (input + addend) instead of input; addend is read locally.
template <typename T, int ngpus, int block_size, bool HAS_ADDEND = false>
__global__ void __launch_bounds__(block_size) ar_ll128_unroll2(
    const T* __restrict__ input, T* __restrict__ output,
    T* const* __restrict__ peer_scratch, uint32_t* __restrict__ graph_safe_flag,
    int self_rank, int size, const T* __restrict__ addend = nullptr
)
{
  constexpr int pack_size = 16 / sizeof(T);
  using P = opus::vector_t<T, pack_size>;
  using A = opus::vector_t<opus::fp32_t, pack_size>;

  constexpr int group_per_block = block_size / 8;
  constexpr int pack_per_group = 15;
  constexpr int bytes_per_group = 240;
  int total_bytes = size * sizeof(T);
  int total_pack = total_bytes / 16;
  int total_group = (total_bytes + bytes_per_group - 1) / bytes_per_group;
  int lane_id = threadIdx.x % 8;
  int group_id = threadIdx.x / 8;
  int g_index = blockIdx.x * group_per_block + group_id;
  int stride = gridDim.x * group_per_block;
  int last_group_pack_num = total_pack % 15 == 0 ? 15 : total_pack % 15;

  __shared__ uint32_t s_flag;
  const uint32_t flag = ll128EpochBegin(graph_safe_flag, blockIdx.x, s_flag);
  int bank_offset = (flag & 1u) * ngpus * kLL128SlotStride;

  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    loadDataFromHBMToReg<T, HAS_ADDEND>(
        idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg, addend);
#pragma unroll
    for (int i = 1; i < ngpus; ++i)
    {
      int peer = (self_rank + i) % ngpus;
      uint32_t* scratch_dst = reinterpret_cast<uint32_t*>(peer_scratch[peer])
                              + bank_offset
                              + self_rank * kLL128SlotStride
                              + idx * 8 * 2 * 4 + lane_id * 4;
      ll128_store_b128<T>(inp_reg[0], scratch_dst);
      ll128_store_b128<T>(inp_reg[1], scratch_dst + 8 * 4);
    }
  }

  uint32_t* self_scratch = reinterpret_cast<uint32_t*>(peer_scratch[self_rank]) + bank_offset;
  for (int idx = g_index; idx < total_group; idx += stride)
  {
    P inp_reg[2];
    loadDataFromHBMToReg<T, HAS_ADDEND>(
        idx, lane_id, total_group, last_group_pack_num, flag, input, inp_reg, addend);
    A reduce_rslt_f32[2];
#pragma unroll
    for (int i = 0; i < pack_size; ++i)
    {
      reduce_rslt_f32[0][i] = upcast_s(inp_reg[0][i]);
      reduce_rslt_f32[1][i] = upcast_s(inp_reg[1][i]);
    }
    uint32_t* scratch_base[ngpus - 1];
    uint32_t* scratch_flag_addr[2][ngpus - 1];
#pragma unroll
    for (int i = 1; i < ngpus; ++i)
    {
      int peer = (i - 1) + (i - 1 >= self_rank);
      scratch_base[i - 1] = self_scratch + peer * kLL128SlotStride + idx * 8 * 2 * 4;
      scratch_flag_addr[0][i - 1] = scratch_base[i - 1] + 7 * 4;
      scratch_flag_addr[1][i - 1] = scratch_flag_addr[0][i - 1] + 8 * 4;
    }
    uint32_t s_f[2][2 * (ngpus - 1)];
    bool still_loop;
    do
    {
      still_loop = false;
#pragma unroll
      for (int i = 0; i < ngpus - 1; ++i)
      {
        ll128_check_flag(s_f[0][2 * i], s_f[0][2 * i + 1], scratch_flag_addr[0][i]);
      }
#pragma unroll
      for (int i = 0; i < ngpus - 1; ++i)
      {
        still_loop = still_loop || s_f[0][2 * i] != flag;
        still_loop = still_loop || s_f[0][2 * i + 1] != flag;
      }
    } while (still_loop);
    P reduce_elem[ngpus - 1];
#pragma unroll
    for (int i = 0; i < ngpus - 1; ++i)
    {
      ll128_load_b128<T>(reduce_elem[i], scratch_base[i] + lane_id * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        if(i == 0 && self_rank != 0)
            reduce_rslt_f32[0][j] = upcast_s(reduce_elem[i][j]);
        else
            reduce_rslt_f32[0][j] += upcast_s(reduce_elem[i][j]);
        if(i + 1 == self_rank)
            reduce_rslt_f32[0][j] += upcast_s(inp_reg[0][j]);
      }
    }

    do
    {
      still_loop = false;
#pragma unroll
      for (int i = 0; i < ngpus - 1; ++i)
      {
        ll128_check_flag(s_f[1][2 * i], s_f[1][2 * i + 1], scratch_flag_addr[1][i]);
      }
#pragma unroll
      for (int i = 0; i < ngpus - 1; ++i)
      {
        still_loop = still_loop || s_f[1][2 * i] != flag;
        still_loop = still_loop || s_f[1][2 * i + 1] != flag;
      }
    } while (still_loop);
#pragma unroll
    for (int i = 0; i < ngpus - 1; ++i)
    {
      ll128_load_b128<T>(reduce_elem[i], scratch_base[i] + lane_id * 4 + 8 * 4);
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        if(i == 0 && self_rank != 0)
            reduce_rslt_f32[1][j] = upcast_s(reduce_elem[i][j]);
        else
            reduce_rslt_f32[1][j] += upcast_s(reduce_elem[i][j]);
        if(i + 1 == self_rank)
            reduce_rslt_f32[1][j] += upcast_s(inp_reg[1][j]);
      }
    }

    // write output
    P reduce_rslt[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
#pragma unroll
      for (int j = 0; j < pack_size; ++j)
      {
        reduce_rslt[i][j] = downcast_s<T>(reduce_rslt_f32[i][j]);
      }
    }
    if (lane_id == 7)
    {
#pragma unroll
      for (int i = 0; i < pack_size / 2; ++i)
      {
        reduce_rslt[0][pack_size / 2 + i] = reduce_rslt[1][i];
      }
    }
    bool is_last_group = (idx == total_group - 1);
    if (!is_last_group || lane_id < last_group_pack_num)
    {
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id) = reduce_rslt[0];
    }
    if (lane_id != 7 && (!is_last_group || lane_id + 8 < last_group_pack_num))
    {
      *(reinterpret_cast<P*>(output) + idx * pack_per_group + lane_id + 8) = reduce_rslt[1];
    }
  }
  ll128EpochEnd(graph_safe_flag, blockIdx.x, gridDim.x, LL128_MAX_BLOCK_NUM, flag);
}

// ===========================================================================
// Lamport all-reduce: one-shot and two-shot wave split (2-byte dtypes, wave64)
// ===========================================================================
// Push-only, barrier-free all-reduce. Every rank writes its data straight into
// its peers' inboxes (a separate uncached IPC buffer, see initLamport) and only
// polls its own. The data is its own signal: an inbox starts as the 0xffff
// sentinel (NaN in bf16 and fp16), real data never carries it
// (lamportCanonicalize turns 0xffff into 0x7fff, also NaN), so a 16B slot has
// arrived once none of its half-words is 0xffff. Half-words are checked one by
// one, so a slot that lands in pieces is fine.
//
// Inbox: [kLamportBuffers][ngpus source ranks][positions] of 16B, with
// kLamportMaxPacks positions for the one-shot and lamportTwoShotMaxPart(ngpus)
// for each two-shot inbox. A rank only ever writes slot[its rank] of a peer's
// inbox, so every position has one writer and one reader. The own slot is
// never written.
//
// Rounds: every block has a rank-local round counter c in {0, 1, 2}; round c
// uses buffer c and, at its end, re-arms buffer (c+2)%3 to the sentinel. No
// rank finishes round c without every peer's round c data, so ranks are at
// most one round apart, every peer's round c-1 data has been read when buffer
// (c+2)%3 is re-armed, nobody writes it again before round c+2, and the kernel
// boundary orders the re-arm before this rank's next sends. Every lane of a
// launched block re-arms, even past the message: a position used last round
// but not in this one would otherwise keep stale data. A block always covers
// the same kLamportWaveSize positions, so a block id's counter is the same on
// every rank whatever the message size, and a launch is one round (no
// grid-stride loop), which caps the message (see the run functions). A launch
// may have more blocks than the GPU holds at once (up to 1024 at TP2 for a 2MB
// two-shot); that is fine, as a block only waits for the blocks of the same id
// on the other ranks, never for another block of its own launch.
//
// Sums run in fp32 in rank order 0..ngpus-1 and round once, so every rank gets
// the same bits.
//
// Wave split: a block is ngpus waves over the same kLamportWaveSize positions;
// wave w talks to rank (rank + w) % ngpus only, so wave 0 is this rank, each
// lane waits for one cross-GPU store instead of ngpus - 1, and a wave whose
// data has arrived stops polling.
// ===========================================================================
constexpr int kLamportBuffers   = 3;
constexpr int kLamportMaxPacks  = 512 * 80; // positions per inbox slot (640KB of 2-byte data)
constexpr int kLamportWaveSize  = 64;       // positions per block, one per lane of a wave64
constexpr int kLamportMaxBlocks = kLamportMaxPacks / kLamportWaveSize;

// Largest two-shot message: the largest the dispatch takes (2MB at TP2, see
// CustomAllreduce::lamportKernel); TP4 / TP8 stop at 1MB there, the rest is
// for the forced kernel in the tuning sweeps. The inboxes are sized from it,
// so raising a dispatch cap past it means raising it too. The one-shot keeps
// kLamportMaxPacks positions (640KB).
constexpr int64_t kLamportTwoShotMaxBytes = 2ll << 20;

// two-shot positions per chunk, i.e. per rank, of the largest message
inline constexpr int64_t lamportTwoShotMaxPart(int ngpus)
{
    return kLamportTwoShotMaxBytes / 16 / ngpus;
}

// two-shot round counters, one per block of the largest message
inline constexpr int64_t lamportTwoShotMaxBlocks(int ngpus)
{
    return lamportTwoShotMaxPart(ngpus) / kLamportWaveSize;
}

// The one-shot inbox: [kLamportBuffers][ngpus][kLamportMaxPacks] of 16B.
inline constexpr int64_t lamportInboxBytes(int ngpus)
{
    return (int64_t)kLamportBuffers * ngpus * kLamportMaxPacks * 16;
}

// One two-shot inbox: [kLamportBuffers][ngpus][lamportTwoShotMaxPart(ngpus)]
// of 16B, 3 * kLamportTwoShotMaxBytes = 6MB for any ngpus.
inline constexpr int64_t lamportTwoShotInboxBytes(int ngpus)
{
    return (int64_t)kLamportBuffers * ngpus * lamportTwoShotMaxPart(ngpus) * 16;
}

// The fused RMSNorm two-shot's partials: [ngpus source ranks][kLamportMaxBlocks] of
// {epoch, sum of squares}, 8B each.
inline constexpr int64_t lamportPartialBytes(int ngpus)
{
    return (int64_t)ngpus * kLamportMaxBlocks * 8;
}

// A rank's lamport IPC buffer: the one-shot inbox, then the two-shot
// reduce-scatter inbox and all-gather inbox (TP2 / TP4 / TP8: 15.75 / 19.5 /
// 27MB), then the fused RMSNorm two-shot's partials (10 / 20 / 40KB).
inline constexpr int64_t lamportBufferBytes(int ngpus)
{
    return lamportInboxBytes(ngpus) + 2 * lamportTwoShotInboxBytes(ngpus) +
           lamportPartialBytes(ngpus);
}

struct __align__(16) LamportPeers
{
    void* ptrs[8];
};

// bit 15 of every half-word of w that is the 0xffff sentinel
DINLINE uint32_t lamportSentinelMask(uint32_t w)
{
    uint32_t x   = ~w;                                    // w_h == 0xffff <=> x_h == 0
    uint32_t tmp = ((x & 0x7fff7fff) + 0x7fff7fff) | x;   // bit 15 = (x_h != 0), no carry out
    return (tmp & 0x80008000) ^ 0x80008000;
}

// 0xffff -> 0x7fff, both NaN, so real data never looks like the sentinel
DINLINE uint32_t lamportCanonicalize(uint32_t w) { return w ^ lamportSentinelMask(w); }

// The wave64's sum, the same bits in every lane: an inclusive DPP scan read at lane 63.
// DPP controls 0x111-0x118 are row_shr:1/2/4/8, 0x142 / 0x143 row_bcast:15 / row_bcast:31.
DINLINE float lamportWaveSum(float v)
{
#if defined(__gfx942__) || defined(__gfx950__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x142, 0xa, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x143, 0xc, 0xf, false));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 63));
#else
    __builtin_trap();
#endif
}

// The fused kernels' next epoch, skipping 0 and 0xffffffff, the slots' values at init.
DINLINE uint32_t lamportNextEpoch(uint32_t epoch) { return epoch >= 0xfffffffeu ? 1u : epoch + 1; }

// The fused one-shot's XCD-local rows: one row per XCD, up to kLamportXcdRowBlocks blocks each.
// kLamportXcds is the assumed dispatch stride (probed at init): b and b + kLamportXcds share one.
constexpr int kLamportXcds         = 8;
constexpr int kLamportXcdRowBlocks = 16;

// Each block's XCD (hwreg XCC_ID), to check the round-robin dispatch the fused one-shot's
// XCD-local rows rely on.
template <int = 0>
__global__ void lamportXccProbe(uint32_t* xcc)
{
#if defined(__gfx942__) || defined(__gfx950__)
    // HW_REG_XCC_ID bits [3:0].
    if(threadIdx.x == 0)
        xcc[blockIdx.x] = __builtin_amdgcn_s_getreg((20) | (3 << 11)) & 0xf;
#else
    __builtin_trap();
#endif
}

// Spin on one 16B inbox slot until none of its half-words is the sentinel.
template <typename V>
DINLINE V lamportPollSlot(const V* slot_ptr)
{
    V slot_val;
    uint32_t wait_mask;
    do
    {
        // without the memory clobber the load is hoisted out of the loop
        asm volatile("" ::: "memory");
        slot_val  = __builtin_nontemporal_load(slot_ptr);
        wait_mask = 0;
#pragma unroll
        for(int j = 0; j < 4; ++j)
            wait_mask |= lamportSentinelMask(slot_val[j]);
    } while(wait_mask != 0);
    return slot_val;
}

// Pack idx of input, or with ADD of input + other: each element added in
// fp32 and rounded to T, the bits of materializing input + other first (as
// torch adds 2-byte floats), so the all-reduce of the sum keeps the bits of
// all_reduce(input + other).
template <bool ADD, typename T, typename P>
DINLINE P lamportLoadPack(const P* __restrict__ input, const P* __restrict__ other, int64_t idx)
{
    P x = input[idx];
    if constexpr(ADD)
    {
        constexpr int n = sizeof(P) / sizeof(T);
        const P y       = other[idx];
#pragma unroll
        for(int j = 0; j < n; ++j)
            x[j] = downcast_s<T>(upcast_s(x[j]) + upcast_s(y[j]));
    }
    return x;
}

/*
 * One-shot: wave w loads the block's packs, pushes them into slot[rank] of the
 * inbox of rank peer = (rank + w) % ngpus, polls slot[peer] of its own inbox
 * and puts what it got into LDS by source rank. Wave 0 puts its own packs
 * there. After one __syncthreads wave 0 sums in rank order and writes the
 * output while the other waves re-arm their slot.
 */
template <typename T, int ngpus, bool ADD = false>
__global__ void __launch_bounds__(ngpus * kLamportWaveSize, 1) lamportAllReduceWaveSplit(
    const T* __restrict__ input,
    const T* __restrict__ other, // ADD: all-reduce input + other, else unused
    T* __restrict__ result,
    LamportPeers peers,
    uint32_t* __restrict__ round_counter, // [kLamportMaxBlocks], rank-local
    int rank,
    int num_packs) // 16B packs in the message
{
    static_assert(sizeof(T) == 2, "sentinel 0xffff is only defined for 2-byte dtypes");
    constexpr int pack_size        = 16 / sizeof(T);
    constexpr int64_t buffer_packs = (int64_t)ngpus * kLamportMaxPacks;
    using P        = typename opus::vector_t<T, pack_size>;
    using A        = typename opus::vector_t<opus::fp32_t, pack_size>;
    using ui32x4_t = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
    union pack
    {
        P data;
        ui32x4_t i;
    };

    __shared__ uint32_t s_round;
    __shared__ P s_data[ngpus][kLamportWaveSize]; // by source rank
    if(threadIdx.x == 0)
        s_round = round_counter[blockIdx.x];
    __syncthreads();
    const uint32_t round = s_round;
    const uint32_t rearm = (round + 2) % kLamportBuffers;

    // wave-uniform, so the branches below are scalar and the pointers SGPRs
    const int wave_id    = __builtin_amdgcn_readfirstlane(threadIdx.x / kLamportWaveSize);
    const int lane_id    = threadIdx.x % kLamportWaveSize;
    const int peer       = (rank + wave_id) % ngpus;
    const int pack_id    = blockIdx.x * kLamportWaveSize + lane_id;
    const bool is_active = pack_id < num_packs;

    ui32x4_t* self_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[rank]);
    ui32x4_t* peer_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[peer]);

    if(is_active)
    {
        // every wave loads the same packs, the repeats mostly hit the cache
        pack pack_val;
        pack_val.data = lamportLoadPack<ADD, T>(
            reinterpret_cast<const P*>(input), reinterpret_cast<const P*>(other), pack_id);
#pragma unroll
        for(int j = 0; j < 4; ++j)
            pack_val.i[j] = lamportCanonicalize(pack_val.i[j]);

        if(wave_id != 0)
        {
            __builtin_nontemporal_store(
                pack_val.i,
                peer_inbox + round * buffer_packs + rank * kLamportMaxPacks + pack_id);
            pack_val.i = lamportPollSlot(self_inbox + round * buffer_packs +
                                         peer * kLamportMaxPacks + pack_id);
        }
        s_data[peer][lane_id] = pack_val.data;
    }
    __syncthreads();

    if(wave_id != 0)
    {
        // re-arm slot[peer] of last round's buffer, on every lane
        const ui32x4_t sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        __builtin_nontemporal_store(
            sentinel, self_inbox + rearm * buffer_packs + peer * kLamportMaxPacks + pack_id);
    }
    else if(is_active)
    {
        A acc;
#pragma unroll
        for(int i = 0; i < ngpus; ++i)
        {
            const P rank_data = s_data[i][lane_id];
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] = i == 0 ? upcast_s(rank_data[j]) : acc[j] + upcast_s(rank_data[j]);
        }
        P out_val;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            out_val[j] = downcast_s<T>(acc[j]);
        *(reinterpret_cast<P*>(result) + pack_id) = out_val;
    }

    if(threadIdx.x == 0)
        round_counter[blockIdx.x] = (round + 1) % kLamportBuffers;
}

/*
 * One-shot all-reduce fused with the residual add and RMSNorm after it. The push,
 * poll and re-arm are lamportAllReduceWaveSplit's verbatim, so it shares that
 * kernel's inboxes and round counters. A row is a whole number of blocks, at most
 * kLamportWaveSize (one wave adds the partials), all resident at once: each block posts
 * its partial sum of squares to its slot, tagged with the launch's epoch, and waits for
 * the row's other slots, so every block normalizes its own packs from registers. The
 * partials are added in block order, the same bits on every rank. `ticket` is {epoch,
 * blocks arrived}; the last block to arrive starts the next epoch. XCD: blocks b and
 * b + kLamportXcds share an XCD and so its L2 (round-robin dispatch, probed once at init),
 * so physical block b serves block b / kLamportXcds of row b % kLamportXcds and the
 * handoff stays in that L2: the partial is stored at workgroup scope and each poll
 * invalidates the CU's L1 before a plain load, as workgroup-scope atomic loads hang. Were
 * the dispatch otherwise, the poll would hang rather than read a stale partial. The grid
 * is kLamportXcds * blocks_per_row, rows <= kLamportXcds. GEMMA_NORM scales by
 * (1 + weight).
 */
template <typename T, int ngpus, bool XCD, bool GEMMA_NORM>
__global__ void __launch_bounds__(ngpus * kLamportWaveSize, 1) lamportAllReduceRMSNormWaveSplit(
    const T* __restrict__ input,
    const T* __restrict__ residual,
    const T* __restrict__ weight,
    T* __restrict__ out,
    T* __restrict__ residual_out,
    LamportPeers peers,
    uint32_t* __restrict__ round_counter, // [kLamportMaxBlocks], rank-local
    uint64_t* __restrict__ sumsq_slot,    // {epoch, partial} per block; XCD: per XCD and block
    uint64_t* __restrict__ ticket,        // {epoch, blocks arrived}, rank-local
    int rank,
    int row_packs, // 16B packs per row, a multiple of kLamportWaveSize
    int rows,
    float eps)
{
#if defined(__gfx942__) || defined(__gfx950__)
    static_assert(sizeof(T) == 2, "sentinel 0xffff is only defined for 2-byte dtypes");
    constexpr int pack_size        = 16 / sizeof(T);
    constexpr int64_t buffer_packs = (int64_t)ngpus * kLamportMaxPacks;
    constexpr int slot_scope       = XCD ? __HIP_MEMORY_SCOPE_WORKGROUP : __HIP_MEMORY_SCOPE_AGENT;
    using P        = typename opus::vector_t<T, pack_size>;
    using A        = typename opus::vector_t<opus::fp32_t, pack_size>;
    using ui32x4_t = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
    union pack
    {
        P data;
        ui32x4_t i;
    };

    const int blocks_per_row = row_packs / kLamportWaveSize;
    const int row            = XCD ? blockIdx.x % kLamportXcds : blockIdx.x / blocks_per_row;
    if(XCD && row >= rows)
        return;
    const int blk       = XCD ? row * blocks_per_row + blockIdx.x / kLamportXcds : blockIdx.x;
    uint64_t* row_slots = sumsq_slot + row * (XCD ? kLamportXcdRowBlocks : blocks_per_row);

    __shared__ uint32_t s_round;
    __shared__ P s_data[ngpus][kLamportWaveSize]; // by source rank
    if(threadIdx.x == 0)
        s_round = round_counter[blk];
    __syncthreads();
    const uint32_t round = s_round;
    const uint32_t rearm = (round + 2) % kLamportBuffers;

    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x / kLamportWaveSize);
    const int lane_id = threadIdx.x % kLamportWaveSize;
    const int peer    = (rank + wave_id) % ngpus;
    const int pack_id = blk * kLamportWaveSize + lane_id;

    ui32x4_t* self_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[rank]);
    ui32x4_t* peer_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[peer]);

    // wave 0 takes its ticket and loads its residual and weight under the exchange
    uint64_t tk = 0;
    P res, w;
    if(wave_id == 0)
    {
        if(lane_id == 0)
            tk = __hip_atomic_fetch_add(ticket, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        res = *(reinterpret_cast<const P*>(residual) + pack_id);
        w   = *(reinterpret_cast<const P*>(weight) + pack_id % row_packs);
    }

    {
        // every wave loads the same packs, the repeats mostly hit the cache
        pack pack_val;
        pack_val.data = *(reinterpret_cast<const P*>(input) + pack_id);
#pragma unroll
        for(int j = 0; j < 4; ++j)
            pack_val.i[j] = lamportCanonicalize(pack_val.i[j]);

        if(wave_id != 0)
        {
            __builtin_nontemporal_store(
                pack_val.i,
                peer_inbox + round * buffer_packs + rank * kLamportMaxPacks + pack_id);
            pack_val.i = lamportPollSlot(self_inbox + round * buffer_packs +
                                         peer * kLamportMaxPacks + pack_id);
        }
        s_data[peer][lane_id] = pack_val.data;
    }
    __syncthreads();

    if(threadIdx.x == 0)
        round_counter[blk] = (round + 1) % kLamportBuffers;
    if(wave_id != 0)
    {
        // re-arm slot[peer] of last round's buffer, on every lane
        const ui32x4_t sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        __builtin_nontemporal_store(
            sentinel, self_inbox + rearm * buffer_packs + peer * kLamportMaxPacks + pack_id);
        return;
    }

    A acc;
#pragma unroll
    for(int i = 0; i < ngpus; ++i)
    {
        const P rank_data = s_data[i][lane_id];
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            acc[j] = i == 0 ? upcast_s(rank_data[j]) : acc[j] + upcast_s(rank_data[j]);
    }
    P pre;
    float sq = 0.f;
#pragma unroll
    for(int j = 0; j < pack_size; ++j)
    {
        // round the reduced value first, as all-reduce then add_rmsnorm does
        pre[j] = downcast_s<T>(upcast_s(downcast_s<T>(acc[j])) + upcast_s(res[j]));
        const float r = upcast_s(pre[j]);
        sq += r * r;
    }
    *(reinterpret_cast<P*>(residual_out) + pack_id) = pre;
    sq = lamportWaveSum(sq);

    const uint32_t epoch = __builtin_amdgcn_readfirstlane((uint32_t)(tk >> 32));
    if(lane_id == 0)
    {
        if((uint32_t)tk == (XCD ? (uint32_t)(rows * blocks_per_row) : gridDim.x) - 1)
            __hip_atomic_store(ticket,
                               (uint64_t)lamportNextEpoch(epoch) << 32,
                               __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(row_slots + blk % blocks_per_row,
                           (uint64_t)epoch << 32 | __float_as_uint(sq),
                           __ATOMIC_RELAXED,
                           slot_scope);
    }
    float total = 0.f;
    if(lane_id < blocks_per_row)
    {
        uint64_t v;
        do
        {
            if constexpr(XCD)
            {
                asm volatile("buffer_inv sc0" ::: "memory");
                v = *reinterpret_cast<volatile uint64_t*>(row_slots + lane_id);
            }
            else
                v = __hip_atomic_load(row_slots + lane_id, __ATOMIC_RELAXED, slot_scope);
        } while((uint32_t)(v >> 32) != epoch);
        total = __uint_as_float((uint32_t)v);
    }
    total = lamportWaveSum(total);
    const float rstd = rsqrtf(total / (float)(row_packs * pack_size) + eps);
    P o;
#pragma unroll
    for(int j = 0; j < pack_size; ++j)
    {
        float wj = upcast_s(w[j]);
        if constexpr(GEMMA_NORM)
            wj += 1.0f;
        o[j] = downcast_s<T>(upcast_s(pre[j]) * rstd * wj);
    }
    *(reinterpret_cast<P*>(out) + pack_id) = o;
#else
    __builtin_trap();
#endif
}

/*
 * Two-shot: the message is ngpus chunks of `part` packs, chunk j is reduced on
 * rank j. Position t = kLamportWaveSize * blockIdx.x + lane, t < part, stands
 * for pack j * part + t of every chunk j, on every rank.
 *   reduce-scatter: wave w loads pack t of chunk peer = (rank + w) % ngpus,
 *     pushes it into slot[rank] of peer's rs inbox and polls slot[peer] of its
 *     own, where peer put its copy of this rank's chunk. Wave 0 loads this
 *     rank's chunk. All of it goes to LDS by source rank, one __syncthreads.
 *   all-gather: every wave sums the LDS entries in rank order itself (same
 *     bits in every wave, no second sync). Wave 0 writes this rank's chunk of
 *     the output; wave w pushes the sum into slot[rank] of peer's ag inbox,
 *     polls slot[peer] of its own and writes peer's chunk.
 * peers.ptrs[i] is rank i's rs inbox, its ag inbox follows. Both inboxes use
 * the block's one round counter. Ranks stay at most one round apart: nobody
 * finishes round c without every peer's round c ag data. A rank may still be
 * waiting for round c-1 ag data while a peer is in round c, but by then it has
 * sent everything of round c-1, so the peer's re-arm at the end of round c is
 * still safe.
 */
template <typename T, int ngpus, bool ADD = false>
__global__ void __launch_bounds__(ngpus * kLamportWaveSize, 1) lamportAllReduceTwoShotWaveSplit(
    const T* __restrict__ input,
    const T* __restrict__ other, // ADD: all-reduce input + other, else unused
    T* __restrict__ result,
    LamportPeers peers,
    uint32_t* __restrict__ round_counter, // [lamportTwoShotMaxBlocks(ngpus)], rank-local
    int rank,
    int part) // packs per chunk, the message is ngpus * part packs
{
    static_assert(sizeof(T) == 2, "sentinel 0xffff is only defined for 2-byte dtypes");
    constexpr int pack_size = 16 / sizeof(T);
    // positions per inbox slot; packs from one buffer to the next, and from
    // the rs inbox to the ag inbox
    constexpr int64_t max_part     = lamportTwoShotMaxPart(ngpus);
    constexpr int64_t buffer_packs = ngpus * max_part;
    constexpr int64_t inbox_packs  = kLamportBuffers * buffer_packs;
    using P        = typename opus::vector_t<T, pack_size>;
    using A        = typename opus::vector_t<opus::fp32_t, pack_size>;
    using ui32x4_t = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
    union pack
    {
        P data;
        ui32x4_t i;
    };

    __shared__ uint32_t s_round;
    __shared__ P s_data[ngpus][kLamportWaveSize]; // by source rank
    if(threadIdx.x == 0)
        s_round = round_counter[blockIdx.x];
    __syncthreads();
    const uint32_t round = s_round;
    const uint32_t rearm = (round + 2) % kLamportBuffers;

    const int wave_id    = __builtin_amdgcn_readfirstlane(threadIdx.x / kLamportWaveSize);
    const int lane_id    = threadIdx.x % kLamportWaveSize;
    const int peer       = (rank + wave_id) % ngpus;
    const int pos        = blockIdx.x * kLamportWaveSize + lane_id;
    const bool is_active = pos < part;

    ui32x4_t* self_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[rank]);
    ui32x4_t* peer_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[peer]);
    // this round's slot written in peer's inbox, and the one polled in mine
    const int64_t send_off = round * buffer_packs + rank * max_part + pos;
    const int64_t recv_off = round * buffer_packs + peer * max_part + pos;

    // reduce-scatter
    if(is_active)
    {
        pack pack_val;
        pack_val.data = lamportLoadPack<ADD, T>(reinterpret_cast<const P*>(input),
                                                reinterpret_cast<const P*>(other),
                                                (int64_t)peer * part + pos);
#pragma unroll
        for(int j = 0; j < 4; ++j)
            pack_val.i[j] = lamportCanonicalize(pack_val.i[j]);

        if(wave_id != 0)
        {
            __builtin_nontemporal_store(pack_val.i, peer_inbox + send_off);
            pack_val.i = lamportPollSlot(self_inbox + recv_off);
        }
        s_data[peer][lane_id] = pack_val.data;
    }
    __syncthreads();

    // all-gather
    if(is_active)
    {
        A acc;
#pragma unroll
        for(int i = 0; i < ngpus; ++i)
        {
            const P rank_data = s_data[i][lane_id];
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] = i == 0 ? upcast_s(rank_data[j]) : acc[j] + upcast_s(rank_data[j]);
        }
        pack sum_val;
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            sum_val.data[j] = downcast_s<T>(acc[j]);
        // peers would take a 0xffff sum for "not arrived"; this rank's output
        // uses the same canonical bits
#pragma unroll
        for(int j = 0; j < 4; ++j)
            sum_val.i[j] = lamportCanonicalize(sum_val.i[j]);

        if(wave_id == 0)
        {
            *(reinterpret_cast<P*>(result) + (int64_t)rank * part + pos) = sum_val.data;
        }
        else
        {
            __builtin_nontemporal_store(sum_val.i, peer_inbox + inbox_packs + send_off);
            sum_val.i = lamportPollSlot(self_inbox + inbox_packs + recv_off);
            *(reinterpret_cast<P*>(result) + (int64_t)peer * part + pos) = sum_val.data;
        }
    }

    if(wave_id != 0)
    {
        // re-arm slot[peer] of last round's buffer in both inboxes, on every lane
        const ui32x4_t sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        const int64_t rearm_off = rearm * buffer_packs + peer * max_part + pos;
        __builtin_nontemporal_store(sentinel, self_inbox + rearm_off);
        __builtin_nontemporal_store(sentinel, self_inbox + inbox_packs + rearm_off);
    }

    if(threadIdx.x == 0)
        round_counter[blockIdx.x] = (round + 1) % kLamportBuffers;
}

/*
 * Two-shot all-reduce fused with the residual add and RMSNorm after it, for chunks of whole
 * rows of at most kLamportWaveSize blocks (one wave adds a row's partials).
 * lamportAllReduceTwoShotWaveSplit's exchange; as the residual is the same on every
 * rank, every rank normalizes every row itself. After the reduce-scatter each block also
 * takes the sum of squares of its packs of this rank's chunk and, with the all-gather data,
 * stores it tagged with the launch's epoch into every rank's partials; a block then reads
 * its row's partials, which arrive with the data, and adds them in block order (the same
 * bits on every rank). Ranks share the epoch as they run the same launches, and a rank only
 * overwrites a partial after the next reduce-scatter, so after every peer read it.
 * GEMMA_NORM scales by (1 + weight).
 */
template <typename T, int ngpus, bool GEMMA_NORM>
__global__ void __launch_bounds__(ngpus * kLamportWaveSize, 1)
    lamportAllReduceRMSNormTwoShotWaveSplit(const T* __restrict__ input,
                                            const T* __restrict__ residual,
                                            const T* __restrict__ weight,
                                            T* __restrict__ out,
                                            T* __restrict__ residual_out,
                                            LamportPeers peers,
                                            LamportPeers partial_peers,
                                            uint32_t* __restrict__ round_counter,
                                            uint64_t* __restrict__ ticket,
                                            int rank,
                                            int part,      // packs per chunk, whole rows
                                            int row_packs, // a multiple of kLamportWaveSize
                                            float eps)
{
#if defined(__gfx942__) || defined(__gfx950__)
    static_assert(sizeof(T) == 2, "sentinel 0xffff is only defined for 2-byte dtypes");
    constexpr int pack_size        = 16 / sizeof(T);
    constexpr int64_t max_part     = lamportTwoShotMaxPart(ngpus);
    constexpr int64_t buffer_packs = ngpus * max_part;
    constexpr int64_t inbox_packs  = kLamportBuffers * buffer_packs;
    using P        = typename opus::vector_t<T, pack_size>;
    using A        = typename opus::vector_t<opus::fp32_t, pack_size>;
    using ui32x4_t = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
    union pack
    {
        P data;
        ui32x4_t i;
    };

    __shared__ uint32_t s_round, s_epoch;
    __shared__ P s_data[ngpus][kLamportWaveSize]; // by source rank
    if(threadIdx.x == 0)
        s_round = round_counter[blockIdx.x];
    __syncthreads();
    const uint32_t round = s_round;
    const uint32_t rearm = (round + 2) % kLamportBuffers;

    const int wave_id        = __builtin_amdgcn_readfirstlane(threadIdx.x / kLamportWaveSize);
    const int lane_id        = threadIdx.x % kLamportWaveSize;
    const int peer           = (rank + wave_id) % ngpus;
    const int pos            = blockIdx.x * kLamportWaveSize + lane_id;
    const int blocks_per_row = row_packs / kLamportWaveSize;
    const int row_block0     = blockIdx.x / blocks_per_row * blocks_per_row;

    ui32x4_t* self_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[rank]);
    ui32x4_t* peer_inbox = reinterpret_cast<ui32x4_t*>(peers.ptrs[peer]);
    const int64_t send_off = round * buffer_packs + rank * max_part + pos;
    const int64_t recv_off = round * buffer_packs + peer * max_part + pos;
    const int64_t at       = (int64_t)peer * part + pos;

    // the ticket, residual and weight load under the exchange
    uint64_t tk = 0;
    if(threadIdx.x == 0)
        tk = __hip_atomic_fetch_add(ticket, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const P res     = *(reinterpret_cast<const P*>(residual) + at);
    const P res_own = *(reinterpret_cast<const P*>(residual) + (int64_t)rank * part + pos);
    const P w       = *(reinterpret_cast<const P*>(weight) + pos % row_packs);

    // reduce-scatter
    {
        pack pack_val;
        pack_val.data = *(reinterpret_cast<const P*>(input) + at);
#pragma unroll
        for(int j = 0; j < 4; ++j)
            pack_val.i[j] = lamportCanonicalize(pack_val.i[j]);
        if(wave_id != 0)
        {
            __builtin_nontemporal_store(pack_val.i, peer_inbox + send_off);
            pack_val.i = lamportPollSlot(self_inbox + recv_off);
        }
        s_data[peer][lane_id] = pack_val.data;
    }
    if(threadIdx.x == 0)
        s_epoch = (uint32_t)(tk >> 32);
    __syncthreads();
    const uint32_t epoch = s_epoch;

    // all-gather of this rank's chunk sum
    pack sum_val;
    {
        A acc;
#pragma unroll
        for(int i = 0; i < ngpus; ++i)
        {
            const P rank_data = s_data[i][lane_id];
#pragma unroll
            for(int j = 0; j < pack_size; ++j)
                acc[j] = i == 0 ? upcast_s(rank_data[j]) : acc[j] + upcast_s(rank_data[j]);
        }
#pragma unroll
        for(int j = 0; j < pack_size; ++j)
            sum_val.data[j] = downcast_s<T>(acc[j]);
#pragma unroll
        for(int j = 0; j < 4; ++j)
            sum_val.i[j] = lamportCanonicalize(sum_val.i[j]);
    }
    // this block's partial of this rank's chunk, the same bits in every wave
    float sq_own = 0.f;
#pragma unroll
    for(int j = 0; j < pack_size; ++j)
    {
        const float r = upcast_s(downcast_s<T>(upcast_s(sum_val.data[j]) + upcast_s(res_own[j])));
        sq_own += r * r;
    }
    sq_own = lamportWaveSum(sq_own);
    if(lane_id == 0)
        __hip_atomic_store(reinterpret_cast<uint64_t*>(partial_peers.ptrs[peer]) +
                               (int64_t)rank * kLamportMaxBlocks + blockIdx.x,
                           (uint64_t)epoch << 32 | __float_as_uint(sq_own),
                           __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    if(wave_id != 0)
    {
        __builtin_nontemporal_store(sum_val.i, peer_inbox + inbox_packs + send_off);
        sum_val.i = lamportPollSlot(self_inbox + inbox_packs + recv_off);
        // re-arm slot[peer] of last round's buffer in both inboxes, on every lane
        const ui32x4_t sentinel{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
        const int64_t rearm_off = rearm * buffer_packs + peer * max_part + pos;
        __builtin_nontemporal_store(sentinel, self_inbox + rearm_off);
        __builtin_nontemporal_store(sentinel, self_inbox + inbox_packs + rearm_off);
    }
    else if(lane_id == 0)
    {
        round_counter[blockIdx.x] = (round + 1) % kLamportBuffers;
        if((uint32_t)tk == gridDim.x - 1)
            __hip_atomic_store(ticket,
                               (uint64_t)lamportNextEpoch(epoch) << 32,
                               __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
    }

    // chunk peer's packs: residual add, then the row's rstd from its owner's partials
    P pre;
#pragma unroll
    for(int j = 0; j < pack_size; ++j)
        pre[j] = downcast_s<T>(upcast_s(sum_val.data[j]) + upcast_s(res[j]));
    *(reinterpret_cast<P*>(residual_out) + at) = pre;
    float total = 0.f;
    if(lane_id < blocks_per_row)
    {
        const uint64_t* slot = reinterpret_cast<const uint64_t*>(partial_peers.ptrs[rank]) +
                               (int64_t)peer * kLamportMaxBlocks + row_block0 + lane_id;
        uint64_t v;
        do
            v = __hip_atomic_load(slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        while((uint32_t)(v >> 32) != epoch);
        total = __uint_as_float((uint32_t)v);
    }
    total = lamportWaveSum(total);
    const float rstd = rsqrtf(total / (float)(row_packs * pack_size) + eps);
    P o;
#pragma unroll
    for(int j = 0; j < pack_size; ++j)
    {
        float wj = upcast_s(w[j]);
        if constexpr(GEMMA_NORM)
            wj += 1.0f;
        o[j] = downcast_s<T>(upcast_s(pre[j]) * rstd * wj);
    }
    *(reinterpret_cast<P*>(out) + at) = o;
#else
    __builtin_trap();
#endif
}

// What CustomAllreduce::allreduce() runs for a message; none keeps the
// original dispatch (LL / LL128 / 1-stage / 2-stage).
// It also names the fused RMSNorm kernels (lamportAllReduceRMSNormKernel).
enum class LamportKernel : int
{
    none     = 0,
    one_shot = 1, // lamportAllReduceWaveSplit
    two_shot = 2, // lamportAllReduceTwoShotWaveSplit
};

// Device state of the lamport path, owned by CustomAllreduce (initLamport).
// The one-shot and the two-shot have their own inboxes and round counters.
struct LamportState
{
    LamportPeers one_shot_peers{};        // every rank's one-shot inbox
    LamportPeers two_shot_peers{};        // every rank's rs inbox, its ag inbox follows
    uint32_t* d_one_shot_round = nullptr; // [kLamportMaxBlocks], rank-local
    uint32_t* d_two_shot_round = nullptr; // [lamportTwoShotMaxBlocks(world_size)], rank-local
    LamportPeers partial_peers{};         // every rank's fused RMSNorm two-shot partials
    uint64_t* d_rms_slots      = nullptr; // [kLamportMaxBlocks], the fused one-shot's partials
    uint64_t* d_rms_xcd_slots  = nullptr; // the same, [kLamportXcds][kLamportXcdRowBlocks]
    uint64_t* d_rms_ticket     = nullptr; // {epoch, blocks arrived} of the fused kernels
    int num_cus                = 0;       // a fused kernel's blocks must all be resident
    bool xcd_round_robin       = false;   // b and b + kLamportXcds share an XCD (probed at init)
    int rank                   = 0;
    int world_size             = 0;

    ~LamportState()
    {
        for(void* p : {(void*)d_one_shot_round,
                       (void*)d_two_shot_round,
                       (void*)d_rms_slots,
                       (void*)d_rms_xcd_slots,
                       (void*)d_rms_ticket})
            if(p)
                (void)hipFree(p);
    }

    // largest message of one launch, in bytes
    static constexpr int64_t oneShotMaxBytes() { return (int64_t)kLamportMaxPacks * 16; }
    static constexpr int64_t twoShotMaxBytes() { return kLamportTwoShotMaxBytes; }

    // the message must be whole 16B packs, at most oneShotMaxBytes()
    // other: all-reduce input + other (same numel), nullptr for input alone
    template <typename T>
    void runOneShot(
        hipStream_t stream, const T* input, T* output, int64_t numel, const T* other = nullptr)
    {
        const int64_t bytes     = numel * (int64_t)sizeof(T);
        const int64_t num_packs = bytes / 16;
        if(bytes % 16 != 0 || num_packs > kLamportMaxPacks)
            throw std::runtime_error("lamport one-shot: " + std::to_string(bytes) +
                                     "B is not whole 16B packs within " +
                                     std::to_string(oneShotMaxBytes()) + "B");
        if(num_packs == 0)
            return;
        const int num_blocks = (int)((num_packs + kLamportWaveSize - 1) / kLamportWaveSize);
        launch<T>(true, stream, input, other, output, num_blocks, (int)num_packs);
    }

    // the message must split into world_size chunks of whole 16B packs, at
    // most twoShotMaxBytes()
    template <typename T>
    void runTwoShot(
        hipStream_t stream, const T* input, T* output, int64_t numel, const T* other = nullptr)
    {
        const int64_t bytes = numel * (int64_t)sizeof(T);
        const int64_t part  = bytes / 16 / world_size;
        if(bytes % (16 * world_size) != 0 || part > lamportTwoShotMaxPart(world_size))
            throw std::runtime_error("lamport two-shot: " + std::to_string(bytes) +
                                     "B is not " + std::to_string(world_size) +
                                     " chunks of whole 16B packs within " +
                                     std::to_string(twoShotMaxBytes()) + "B");
        if(part == 0)
            return;
        const int num_blocks = (int)((part + kLamportWaveSize - 1) / kLamportWaveSize);
        launch<T>(false, stream, input, other, output, num_blocks, (int)part);
    }

    // The fused one-shot's XCD-local shape: up to kLamportXcds rows of up to
    // kLamportXcdRowBlocks blocks each.
    static bool rmsNormXcdShape(int64_t rows, int64_t row_packs)
    {
        return rows <= kLamportXcds && row_packs <= kLamportXcdRowBlocks * kLamportWaveSize;
    }

    // A fused kernel's blocks must all be resident and fit its round counters and partials.
    int64_t rmsNormMaxBlocks() const { return std::min(num_cus, kLamportMaxBlocks); }

    // Which fused kernel runs numel 2-byte elements in rows of hidden, or none. A row is 1 to
    // kLamportWaveSize blocks of kLamportWaveSize packs (hidden a multiple of 512 up to 32768;
    // one wave adds a row's partials), every block resident. The pick depends on the shape,
    // the group and the CU count, never on the XCD probe, so every rank picks the same:
    //   one-shot  up to kLamportXcds rows of up to kLamportXcdRowBlocks blocks (hidden 8192),
    //             one row per XCD in the XCD-local layout; otherwise up to 64KB (TP2 128KB),
    //             lamportKernel's one-shot range borrowed as is
    //   two-shot  past those, rows that split evenly over the ranks, up to 2MB
    //   one-shot  past the two-shot, as far as its blocks fit; at TP8 only up to 160KB unless
    //             hidden > 16384, where the production route has no fused kernel. Past 160KB at
    //             TP8 below hidden 16384 it loses to the route (up to +43%)
    // The production route against today's (the gfx9 cap at 0), MI350X (SPX), CUDA graphs, bf16,
    // TP2 / 4 / 8, hidden 1024-18432, 1-128 rows, 3 runs: 762 of 1110 shapes take a kernel,
    // -2.6..-65.6% (median -15.6%), none slower; the others keep today's route. On gfx9
    // should_lamport_ar_rms takes the hidden sizes in _LAMPORT_GFX9_RMS_HIDDEN, interpolating
    // between the measured ones.
    LamportKernel rmsNormKernel(int64_t numel, int64_t hidden) const
    {
        const int64_t row_packs = hidden * 2 / 16;
        if(hidden <= 0 || numel <= 0 || numel % hidden != 0 || hidden * 2 % 16 != 0 ||
           row_packs % kLamportWaveSize != 0 || row_packs > kLamportWaveSize * kLamportWaveSize)
            return LamportKernel::none;
        const int64_t rows  = numel / hidden;
        const int64_t bytes = numel * 2;
        const int64_t part  = bytes / 16 / world_size;
        if((rmsNormXcdShape(rows, row_packs) || bytes <= (world_size == 2 ? 128 : 64) * 1024) &&
           bytes / 16 / kLamportWaveSize <= rmsNormMaxBlocks())
            return LamportKernel::one_shot;
        if(rows % world_size == 0 && part <= lamportTwoShotMaxPart(world_size) &&
           part / kLamportWaveSize <= rmsNormMaxBlocks())
            return LamportKernel::two_shot;
        if((world_size != 8 || bytes <= 160 * 1024 || hidden > 16384) &&
           bytes / 16 / kLamportWaveSize <= rmsNormMaxBlocks())
            return LamportKernel::one_shot;
        return LamportKernel::none;
    }

    // one-shot all-reduce + residual add + RMSNorm over rows of `hidden`; a row must be 1 to
    // kLamportWaveSize blocks of kLamportWaveSize 16B packs, every block resident
    template <typename T>
    void runOneShotRMSNorm(hipStream_t stream,
                           const T* input,
                           const T* residual,
                           const T* weight,
                           T* out,
                           T* residual_out,
                           int64_t numel,
                           int64_t hidden,
                           float eps,
                           bool gemma_norm)
    {
        const int64_t bytes     = numel * (int64_t)sizeof(T);
        const int64_t num_packs = bytes / 16;
        const int64_t row_bytes = hidden * (int64_t)sizeof(T);
        const int64_t row_packs = row_bytes / 16;
        const int64_t rows      = hidden > 0 ? numel / hidden : 0;
        if(hidden <= 0 || numel % hidden != 0 || row_bytes % 16 != 0 ||
           row_packs % kLamportWaveSize != 0 || row_packs > kLamportWaveSize * kLamportWaveSize ||
           num_packs / kLamportWaveSize > rmsNormMaxBlocks())
            throw std::runtime_error("lamport one-shot rmsnorm: " + std::to_string(bytes) +
                                     "B in rows of " + std::to_string(row_bytes) +
                                     "B needs rows of 1 to " + std::to_string(kLamportWaveSize) +
                                     " blocks of " + std::to_string(kLamportWaveSize) +
                                     " packs, at most " + std::to_string(rmsNormMaxBlocks()) +
                                     " blocks");
        if(num_packs == 0)
            return;
        const bool xcd       = xcd_round_robin && rmsNormXcdShape(rows, row_packs) &&
                               row_packs / kLamportWaveSize <= num_cus / kLamportXcds;
        const int num_blocks = (int)(xcd ? kLamportXcds * (row_packs / kLamportWaveSize)
                                         : num_packs / kLamportWaveSize);
#define LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL(NGPUS, XCD, GEMMA)                                      \
    lamportAllReduceRMSNormWaveSplit<T, NGPUS, XCD, GEMMA>                                         \
        <<<num_blocks, NGPUS * kLamportWaveSize, 0, stream>>>(input,                               \
                                                              residual,                            \
                                                              weight,                              \
                                                              out,                                 \
                                                              residual_out,                        \
                                                              one_shot_peers,                      \
                                                              d_one_shot_round,                    \
                                                              XCD ? d_rms_xcd_slots : d_rms_slots, \
                                                              d_rms_ticket,                        \
                                                              rank,                                \
                                                              (int)row_packs,                      \
                                                              (int)rows,                           \
                                                              eps)
#define LAUNCH_LAMPORT_RMS_ONE_SHOT(NGPUS)                              \
    case NGPUS:                                                         \
        if(xcd)                                                         \
        {                                                               \
            if(gemma_norm)                                              \
                LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL(NGPUS, true, true);  \
            else                                                        \
                LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL(NGPUS, true, false); \
        }                                                               \
        else if(gemma_norm)                                             \
            LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL(NGPUS, false, true);     \
        else                                                            \
            LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL(NGPUS, false, false);    \
        break;
        switch(world_size)
        {
            LAUNCH_LAMPORT_RMS_ONE_SHOT(2)
            LAUNCH_LAMPORT_RMS_ONE_SHOT(4)
            LAUNCH_LAMPORT_RMS_ONE_SHOT(8)
        default:
            throw std::runtime_error("lamport all-reduce supports 2, 4 or 8 ranks, not " +
                                     std::to_string(world_size));
        }
#undef LAUNCH_LAMPORT_RMS_ONE_SHOT
#undef LAUNCH_LAMPORT_RMS_ONE_SHOT_KERNEL
    }

    // two-shot all-reduce + residual add + RMSNorm; each rank's chunk must be whole rows of 1
    // to kLamportWaveSize blocks of kLamportWaveSize packs, every block resident
    template <typename T>
    void runTwoShotRMSNorm(hipStream_t stream,
                           const T* input,
                           const T* residual,
                           const T* weight,
                           T* out,
                           T* residual_out,
                           int64_t numel,
                           int64_t hidden,
                           float eps,
                           bool gemma_norm)
    {
        const int64_t bytes     = numel * (int64_t)sizeof(T);
        const int64_t row_bytes = hidden * (int64_t)sizeof(T);
        const int64_t row_packs = row_bytes / 16;
        const int64_t part      = bytes / 16 / world_size;
        if(hidden <= 0 || row_bytes % 16 != 0 || row_packs % kLamportWaveSize != 0 ||
           row_packs > kLamportWaveSize * kLamportWaveSize || bytes % (16 * world_size) != 0 ||
           part % row_packs != 0 || part > lamportTwoShotMaxPart(world_size) ||
           part / kLamportWaveSize > rmsNormMaxBlocks())
            throw std::runtime_error("lamport two-shot rmsnorm: " + std::to_string(bytes) +
                                     "B in rows of " + std::to_string(row_bytes) + "B needs " +
                                     std::to_string(world_size) + " chunks of whole rows of 1 to " +
                                     std::to_string(kLamportWaveSize) + " blocks, at most " +
                                     std::to_string(rmsNormMaxBlocks()) + " blocks");
        if(part == 0)
            return;
        const int num_blocks = (int)(part / kLamportWaveSize);
#define LAUNCH_LAMPORT_RMS_TWO_SHOT_KERNEL(NGPUS, GEMMA)                        \
    lamportAllReduceRMSNormTwoShotWaveSplit<T, NGPUS, GEMMA>                    \
        <<<num_blocks, NGPUS * kLamportWaveSize, 0, stream>>>(input,            \
                                                              residual,         \
                                                              weight,           \
                                                              out,              \
                                                              residual_out,     \
                                                              two_shot_peers,   \
                                                              partial_peers,    \
                                                              d_two_shot_round, \
                                                              d_rms_ticket,     \
                                                              rank,             \
                                                              (int)part,        \
                                                              (int)row_packs,   \
                                                              eps)
#define LAUNCH_LAMPORT_RMS_TWO_SHOT(NGPUS)                    \
    case NGPUS:                                               \
        if(gemma_norm)                                        \
            LAUNCH_LAMPORT_RMS_TWO_SHOT_KERNEL(NGPUS, true);  \
        else                                                  \
            LAUNCH_LAMPORT_RMS_TWO_SHOT_KERNEL(NGPUS, false); \
        break;
        switch(world_size)
        {
            LAUNCH_LAMPORT_RMS_TWO_SHOT(2)
            LAUNCH_LAMPORT_RMS_TWO_SHOT(4)
            LAUNCH_LAMPORT_RMS_TWO_SHOT(8)
        default:
            throw std::runtime_error("lamport all-reduce supports 2, 4 or 8 ranks, not " +
                                     std::to_string(world_size));
        }
#undef LAUNCH_LAMPORT_RMS_TWO_SHOT
#undef LAUNCH_LAMPORT_RMS_TWO_SHOT_KERNEL
    }

    private:
    template <typename T>
    void launch(bool is_one_shot,
                hipStream_t stream,
                const T* input,
                const T* other,
                T* output,
                int num_blocks,
                int count)
    {
#define LAUNCH_LAMPORT_KERNELS(NGPUS, ADD)                                            \
    if(is_one_shot)                                                                   \
        lamportAllReduceWaveSplit<T, NGPUS, ADD>                                      \
            <<<num_blocks, NGPUS * kLamportWaveSize, 0, stream>>>(                    \
                input, other, output, one_shot_peers, d_one_shot_round, rank, count); \
    else                                                                              \
        lamportAllReduceTwoShotWaveSplit<T, NGPUS, ADD>                               \
            <<<num_blocks, NGPUS * kLamportWaveSize, 0, stream>>>(                    \
                input, other, output, two_shot_peers, d_two_shot_round, rank, count);
#define LAUNCH_LAMPORT(NGPUS)                    \
    case NGPUS:                                  \
        if(other != nullptr)                     \
        {                                        \
            LAUNCH_LAMPORT_KERNELS(NGPUS, true)  \
        }                                        \
        else                                     \
        {                                        \
            LAUNCH_LAMPORT_KERNELS(NGPUS, false) \
        }                                        \
        break;

        switch(world_size)
        {
            LAUNCH_LAMPORT(2)
            LAUNCH_LAMPORT(4)
            LAUNCH_LAMPORT(8)
        default:
            throw std::runtime_error("lamport all-reduce supports 2, 4 or 8 ranks, not " +
                                     std::to_string(world_size));
        }
#undef LAUNCH_LAMPORT
#undef LAUNCH_LAMPORT_KERNELS
    }
};

class CustomAllreduce
{
    public:
    int rank_;
    int world_size_;
    bool full_nvlink_;
    bool is_gfx950_ = false;

    // below are device pointers
    RankSignals sg_;
    std::unordered_map<void*, RankData*> input_buffer;
    std::unordered_map<void*, RankData*> output_buffers_;
    Signal* self_sg_;

    // stores the registered device pointers from all ranks
    RankData *d_rank_data_base_, *d_rank_data_end_;
    std::vector<void*> graph_unreg_input_buffers_;
    std::vector<void*> graph_unreg_output_buffers_;
    // a map from IPC handles to opened IPC pointers
    std::map<IPC_KEY, char*> ipc_handles_;

    // LL / LL128 fast-path staging (the meta buffer's kLLScratchBytes region,
    // already IPC-exchanged via sg_). Device table of per-rank scratch bases,
    // computed in the constructor from sg_.signals[]; no second IPC exchange.
    //   [0, world_size_)              -> LL   scratch bases (signals[i]+sizeof(Signal))
    //   [world_size_, 2*world_size_)  -> LL128 scratch bases (+ kLLPocRegionBytes)
    void**    d_ll_scratch_peers_    = nullptr;
    // Rank-local per-block epoch arrays (not exchanged). Allocated at init time
    // (not during graph capture) so the LL kernels are graph-capture safe.
    uint32_t* d_ll_poc_block_flags_  = nullptr; // array[kMaxBlocks]
    uint32_t* d_ll128_unroll2_epoch_ = nullptr; // array[LL128_MAX_BLOCK_NUM]

    // Lamport path of allreduce() (initLamport); null keeps the original dispatch.
    std::unique_ptr<LamportState> lamport_;

    template <typename T>
    T* local_tmp_reduced_ptr() const
    {
        return reinterpret_cast<T*>(reinterpret_cast<char*>(self_sg_ + 1) + kLLScratchBytes);
    }

    /**
     * meta is a pointer to device metadata and temporary buffer for allreduce.
     *
     * The Signal struct and the LL / LL128 scratch (kLLScratchBytes) precede
     * the temporary buffer, see get_tmp_buf.
     *
     * note: this class does not own any device memory. Any required buffers
     * are passed in from the constructor
     */
    CustomAllreduce(Signal* meta,
                    void* rank_data,
                    size_t rank_data_sz,
                    const hipIpcMemHandle_t* handles,
                    const std::vector<int64_t>& offsets,
                    int rank,
                    bool fully_connected = true)
        : rank_(rank),
          world_size_(offsets.size()),
          full_nvlink_(fully_connected),
          self_sg_(meta),
          d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
          d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData))
    {
        for(int i = 0; i < world_size_; i++)
        {
            Signal* rank_sg;
            if(i != rank_)
            {
                char* handle = open_ipc_handle(&handles[i]);
                handle += offsets[i];
                rank_sg = (Signal*)handle;
            }
            else
            {
                rank_sg = self_sg_;
            }
            sg_.signals[i] = rank_sg;
        }
        hipDevice_t dev;
        hipDeviceProp_t dev_prop;
        HIP_CALL(hipGetDevice(&dev));
        HIP_CALL(hipGetDeviceProperties(&dev_prop, dev));
        is_gfx950_ = std::string(dev_prop.gcnArchName).find("gfx950") != std::string::npos;
        init_ll_fast_path_();
    }

    // LL / LL128 fast-path init. Builds the device scratch-base table from the
    // already-exchanged sg_.signals[] (peer scratch = post-Signal region of each
    // peer's meta buffer) and allocates the rank-local per-block epoch arrays.
    // Runs at construction (never during graph capture) so replays never malloc.
    void init_ll_fast_path_()
    {
        std::vector<void*> peers(2 * world_size_);
        for(int i = 0; i < world_size_; ++i)
        {
            char* base =
                reinterpret_cast<char*>(const_cast<Signal*>(sg_.signals[i])) + sizeof(Signal);
            peers[i]               = base;                       // LL scratch base
            peers[world_size_ + i] = base + kLLPocRegionBytes;   // LL128 scratch base
        }
        HIP_CALL(hipMalloc(&d_ll_scratch_peers_, sizeof(void*) * 2 * world_size_));
        HIP_CALL(hipMemcpy(d_ll_scratch_peers_, peers.data(),
                           sizeof(void*) * 2 * world_size_, hipMemcpyHostToDevice));

        HIP_CALL(hipMalloc((void**)&d_ll_poc_block_flags_, sizeof(uint32_t) * kMaxBlocks));
        HIP_CALL(hipMemset(d_ll_poc_block_flags_, 0, sizeof(uint32_t) * kMaxBlocks));

        HIP_CALL(hipMalloc((void**)&d_ll128_unroll2_epoch_,
                           sizeof(uint32_t) * LL128_MAX_BLOCK_NUM));
        HIP_CALL(hipMemset(d_ll128_unroll2_epoch_, 0,
                           sizeof(uint32_t) * LL128_MAX_BLOCK_NUM));
    }

    char* open_ipc_handle(const void* ipc_handle)
    {
        auto [it, new_handle] = ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
        if(new_handle)
        {
            char* ipc_ptr;
            HIP_CALL(hipIpcOpenMemHandle((void**)&ipc_ptr,
                                         *((const hipIpcMemHandle_t*)ipc_handle),
                                         hipIpcMemLazyEnablePeerAccess));
            it->second = ipc_ptr;
        }
        return it->second;
    }

    std::pair<std::vector<uint8_t>, std::vector<int64_t>> get_graph_buffer_ipc_meta()
    {
        auto num_input_buffers  = graph_unreg_input_buffers_.size();
        auto num_output_buffers = graph_unreg_output_buffers_.size();
        auto num_buffers        = num_input_buffers + num_output_buffers;
        auto handle_sz          = sizeof(hipIpcMemHandle_t);
        std::vector<uint8_t> handles(handle_sz * num_buffers, 0);
        std::vector<int64_t> offsets(num_buffers);
        for(int i = 0; i < num_input_buffers; i++)
        {
            auto ptr = graph_unreg_input_buffers_[i];
            void* base_ptr;
            // note: must share the base address of each allocation, or we get wrong
            // address
            if(hipPointerGetAttribute(&base_ptr,
#ifdef USE_ROCM
                                      HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
#else
                                      CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
#endif
                                      (hipDeviceptr_t)ptr) != CUDA_SUCCESS)
                throw std::runtime_error("failed to get pointer attr");
            HIP_CALL(hipIpcGetMemHandle((hipIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
            offsets[i] = ((char*)ptr) - ((char*)base_ptr);
        }

        // Process output buffers
        for(int i = 0; i < num_output_buffers; i++)
        {
            auto ptr = graph_unreg_output_buffers_[i];
            void* base_ptr;
            if(hipPointerGetAttribute(&base_ptr,
#ifdef USE_ROCM
                                      HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
#else
                                      CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
#endif
                                      (hipDeviceptr_t)ptr) != CUDA_SUCCESS)
                throw std::runtime_error("failed to get pointer attr for output");
            HIP_CALL(hipIpcGetMemHandle(
                (hipIpcMemHandle_t*)&handles[(num_input_buffers + i) * handle_sz], base_ptr));
            offsets[num_input_buffers + i] = ((char*)ptr) - ((char*)base_ptr);
        }

        return std::make_pair(handles, offsets);
    }

    void check_rank_data_capacity(size_t num = 1)
    {
        if(d_rank_data_base_ + num > d_rank_data_end_)
            throw std::runtime_error("Rank data buffer is overflowed by " +
                                     std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
    }

    void register_input_buffer(const hipIpcMemHandle_t* ipc_handles,
                               const int64_t* offsets,
                               void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&ipc_handles[i]);
                handle += offsets[i];
                data.ptrs[i] = handle;
            }
            else
            {
                data.ptrs[i] = self;
            }
        }
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        input_buffer[self] = d_data;
    }

    void register_output_buffer(const hipIpcMemHandle_t* ipc_handles,
                                const int64_t* offsets,
                                void* self)
    {
        check_rank_data_capacity();
        RankData data;
        for(int i = 0; i < world_size_; i++)
        {
            if(i != rank_)
            {
                char* handle = open_ipc_handle((void*)&ipc_handles[i]);
                handle += offsets[i];
                data.ptrs[i] = handle;
            }
            else
            {
                data.ptrs[i] = self;
            }
        }
        auto d_data = d_rank_data_base_++;
        HIP_CALL(hipMemcpy(d_data, &data, sizeof(RankData), hipMemcpyHostToDevice));
        output_buffers_[self] = d_data;
    }

    RankData* get_buffer_RD(hipStream_t stream, void* input)
    {
        RankData* ptrs;
        auto it = input_buffer.find(input);
        if(it != input_buffer.end())
        {
            ptrs = it->second;
        }
        else
        {
            hipStreamCaptureStatus status;
            HIP_CALL(hipStreamIsCapturing(stream, &status));
            if(status == hipStreamCaptureStatusActive)
            {
                // Inputs grow up and outputs grow down; guard so they cannot alias.
                check_rank_data_capacity(graph_unreg_input_buffers_.size() +
                                         graph_unreg_output_buffers_.size() + 1);
                ptrs = d_rank_data_base_ + graph_unreg_input_buffers_.size();
                graph_unreg_input_buffers_.push_back(input);
            }
            else
            {
                throw std::runtime_error("buffer address " +
                                         std::to_string(reinterpret_cast<uint64_t>(input)) +
                                         " is not registered!");
            }
        }

        return ptrs;
    }

    RankData* get_output_buffer_RD(hipStream_t stream, void* output)
    {
        RankData* ptrs;
        auto it = output_buffers_.find(output);
        if(it != output_buffers_.end())
        {
            ptrs = it->second;
        }
        else
        {
            hipStreamCaptureStatus status;
            HIP_CALL(hipStreamIsCapturing(stream, &status));
            if(status == hipStreamCaptureStatusActive)
            {
                // Reserve top-down: the input count still grows during capture.
                check_rank_data_capacity(graph_unreg_input_buffers_.size() +
                                         graph_unreg_output_buffers_.size() + 1);
                ptrs = d_rank_data_end_ - 1 - graph_unreg_output_buffers_.size();
                graph_unreg_output_buffers_.push_back(output);
            }
            else
            {
                throw std::runtime_error("output buffer address " +
                                         std::to_string(reinterpret_cast<uint64_t>(output)) +
                                         " is not registered!");
            }
        }

        return ptrs;
    }

    // note: when registering graph buffers, we intentionally choose to not
    // deduplicate the addresses. That means if the allocator reuses some
    // addresses, they will be registered again. This is to account for the remote
    // possibility of different allocation patterns between ranks. For example,
    // rank 1 may get the same input address for the second allreduce, but rank 2
    // got a different address. IPC handles have internal reference counting
    // mechanism so overhead should be small.
    void register_graph_buffers(const void* const* handles_per_rank,
                                const int64_t* const* offsets_per_rank)
    {
        auto num_input_buffers  = graph_unreg_input_buffers_.size();
        auto num_output_buffers = graph_unreg_output_buffers_.size();
        auto total_buffers      = num_input_buffers + num_output_buffers;
        check_rank_data_capacity(total_buffers);
        std::vector<RankData> rank_data(total_buffers);

        // Register input buffers
        for(int i = 0; i < num_input_buffers; i++)
        {
            auto self_ptr = graph_unreg_input_buffers_[i];
            auto& rd      = rank_data[i];
            for(int j = 0; j < world_size_; j++)
            {
                if(j != rank_)
                {
                    auto* ipc_handle_ptr =
                        (const hipIpcMemHandle_t*)handles_per_rank[j] + i;
                    char* handle = open_ipc_handle(ipc_handle_ptr);
                    handle += offsets_per_rank[j][i];
                    rd.ptrs[j] = handle;
                }
                else
                {
                    rd.ptrs[j] = self_ptr;
                }
            }
        }
        // Register output buffers
        for(int i = 0; i < num_output_buffers; i++)
        {
            auto self_ptr = graph_unreg_output_buffers_[i];
            auto& rd      = rank_data[num_input_buffers + i];  // staging only
            for(int j = 0; j < world_size_; j++)
            {
                if(j != rank_)
                {
                    auto* ipc_handle_ptr =
                        (const hipIpcMemHandle_t*)handles_per_rank[j] + num_input_buffers + i;
                    char* handle = open_ipc_handle(ipc_handle_ptr);
                    handle += offsets_per_rank[j][num_input_buffers + i];
                    rd.ptrs[j] = handle;
                }
                else
                {
                    rd.ptrs[j] = self_ptr;
                }
            }
        }

        if(num_input_buffers > 0)
        {
            HIP_CALL(hipMemcpy(d_rank_data_base_,
                               rank_data.data(),
                               sizeof(RankData) * num_input_buffers,
                               hipMemcpyHostToDevice));
        }
        for(int i = 0; i < num_output_buffers; i++)
        {
            HIP_CALL(hipMemcpy(d_rank_data_end_ - 1 - i,
                               &rank_data[num_input_buffers + i],
                               sizeof(RankData),
                               hipMemcpyHostToDevice));
        }
        d_rank_data_base_ += num_input_buffers;
        d_rank_data_end_ -= num_output_buffers;
        graph_unreg_input_buffers_.clear();
        graph_unreg_output_buffers_.clear();
    }

    /*
     * call all reduce fp8 kernel
     * case size in single gpu: (128, 8192)
     * support 8 gpu only
     * should make ngpus as template param
     * should quant scale match hidden_dim when hidden_dim less than 128?
     * */
    template <typename T>
    void runFp8QuantKernel(hipStream_t stream, T* input, T* output, int size)
    {
        RankData* ptrs = get_buffer_RD(stream, input);
        // 32 block 512 thread or 64 block 256 thread
#define DISPATHC_UNIT(pack_size, quant_scale, ngpus)                                \
    do                                                                              \
    {                                                                               \
    case ngpus: {                                                                   \
        allReduceQuantFp8<T, quant_scale, pack_size, ngpus>                         \
            <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size); \
        return;                                                                     \
    }                                                                               \
    } while(0)

#define DISPATCH_CALL(pack_size, block_size, quant_scale)                                     \
    do                                                                                        \
    {                                                                                         \
        block.x = block_size;                                                                 \
        grid.x  = min((16384 / block_size), (single_device_size / (pack_size * block_size))); \
        size /= pack_size;                                                                    \
        switch(world_size_)                                                                   \
        {                                                                                     \
            DISPATHC_UNIT(pack_size, quant_scale, 2);                                         \
            DISPATHC_UNIT(pack_size, quant_scale, 4);                                         \
            DISPATHC_UNIT(pack_size, quant_scale, 6);                                         \
            DISPATHC_UNIT(pack_size, quant_scale, 8);                                         \
        }                                                                                     \
    } while(0)

        int single_device_size          = size / world_size_;
        constexpr int max_thread_num    = 512;
        constexpr int max_pack_size     = 8;
        constexpr int max_elem_perblock = max_thread_num * max_pack_size;
        dim3 grid, block;
        if(single_device_size % 128 == 0)
        {
            DISPATCH_CALL(8, 256, 128);
        }
        else if(single_device_size % 64 == 0)
        {
            DISPATCH_CALL(8, 256, 64);
        }
        else if(single_device_size % 32 == 0)
        {
            DISPATCH_CALL(8, 256, 32);
        }
        else if(single_device_size % 16 == 0)
        {
            DISPATCH_CALL(8, 256, 16);
        }
        else // 512
        {
            DISPATCH_CALL(8, 256, 8);
        }
    }

    /**
     * This is the result after careful grid search. Using 36 blocks give the best
     * or close to the best runtime on the devices I tried: A100, A10, A30, T4,
     * V100. You'll notice that NCCL kernels also only take a small amount of SMs.
     * Not quite sure the underlying reason, but my guess is that too many SMs
     * will cause contention on NVLink bus.
     */

    // -----------------------------------------------------------------------
    // LL / LL128 small-message fast paths (gfx9 POC). Staging scratch is the
    // meta buffer's kLLScratchBytes region (peer bases in d_ll_scratch_peers_,
    // built at construction from sg_.signals[]); no separate alloc / IPC
    // exchange. The caller must keep the message within the LL / LL128 caps
    // (kLLPocSlotCapPk / kLL128PocCapBytes) so it fits that region.
    // -----------------------------------------------------------------------
    template <typename T>
    void allreduce_ll_poc(hipStream_t stream, const T* input, T* output,
                          int numel, int threads_per_block = 256,
                          const T* addend = nullptr)
    {
        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 8 != 0)
            throw std::runtime_error(
                "allreduce_ll_poc: byte count must be a multiple of 8");
        const size_t nPk     = bytes >> 3;
        const size_t slotCap = kLLPocSlotCapPk;
        if(nPk > slotCap)
            throw std::runtime_error(
                "allreduce_ll_poc: packet count exceeds scratch slot capacity");

        int blocks = std::min<int>(
            kMaxBlocks, (int)((nPk + threads_per_block - 1) / threads_per_block));
        if(blocks < 1)
            blocks = 1;

        T* const* peers = reinterpret_cast<T* const*>(d_ll_scratch_peers_);

#define LAUNCH_LL_POC(NGPUS, BS)                                             \
    if(addend)                                                               \
        ar_ll_gfx9<T, NGPUS, BS, true><<<blocks, BS, 0, stream>>>(           \
            peers, output, input, nPk, rank_, d_ll_poc_block_flags_, slotCap, \
            addend);                                                         \
    else                                                                     \
        ar_ll_gfx9<T, NGPUS, BS><<<blocks, BS, 0, stream>>>(                 \
            peers, output, input, nPk, rank_, d_ll_poc_block_flags_, slotCap)

#define DISPATCH_LL_POC_BS(NGPUS)                                            \
    switch(threads_per_block)                                               \
    {                                                                        \
    case 256: LAUNCH_LL_POC(NGPUS, 256); break;                             \
    case 512: LAUNCH_LL_POC(NGPUS, 512); break;                             \
    case 1024: LAUNCH_LL_POC(NGPUS, 1024); break;                           \
    default:                                                                 \
        throw std::invalid_argument(                                        \
            "allreduce_ll_poc: threads_per_block must be 256, 512 or 1024"); \
    }

        switch(world_size_)
        {
        case 2: DISPATCH_LL_POC_BS(2); break;
        case 4: DISPATCH_LL_POC_BS(4); break;
        case 8: DISPATCH_LL_POC_BS(8); break;
        default:
            throw std::runtime_error(
                "allreduce_ll_poc only supports world_size in (2,4,8). Actual = " +
                std::to_string(world_size_));
        }

#undef DISPATCH_LL_POC_BS
#undef LAUNCH_LL_POC
    }

    // LL128 unroll2 1-shot all-reduce. 2-byte dtype only (fp16 / bf16). The
    // scratch uses a fixed per-rank stride sized for kLL128PocCapBytes, so it
    // spans 2 * ngpus * kLL128SlotStride words of the LL scratch region.
    template <typename T>
    void allreduce_ll128_unroll2(hipStream_t stream, const T* input, T* output,
                                 int numel, int threads_per_block = 512,
                                 const T* addend = nullptr)
    {
        static_assert(sizeof(T) == 2,
                      "allreduce_ll128_unroll2 only supports 2-byte dtypes");
        const size_t bytes = (size_t)numel * sizeof(T);
        if(bytes % 16 != 0)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: byte count must be a multiple of 16");
        if(bytes > kLL128PocCapBytes)
            throw std::runtime_error(
                "allreduce_ll128_unroll2: message " + std::to_string(bytes) +
                "B exceeds LL128 fast-path cap " +
                std::to_string(kLL128PocCapBytes) + "B");

        constexpr int bytesPerGroup = 240; // 15 packs * 16B
        const int     totalGroup = (int)((bytes + bytesPerGroup - 1) / bytesPerGroup);

        T* const* peers =
            reinterpret_cast<T* const*>(d_ll_scratch_peers_ + world_size_);

#define LAUNCH_LL128_UNROLL2(NGPUS, BS)                                          \
    do                                                                          \
    {                                                                           \
        constexpr int groupsPerBlock = (BS) / 8;                                \
        int           blocks         = std::min<int>(                           \
            LL128_MAX_BLOCK_NUM, (totalGroup + groupsPerBlock - 1) / groupsPerBlock); \
        if(blocks < 1)                                                          \
            blocks = 1;                                                         \
        if(addend)                                                              \
            ar_ll128_unroll2<T, NGPUS, BS, true><<<blocks, (BS), 0, stream>>>(  \
                input, output, peers, d_ll128_unroll2_epoch_, rank_, numel,     \
                addend);                                                        \
        else                                                                    \
            ar_ll128_unroll2<T, NGPUS, BS><<<blocks, (BS), 0, stream>>>(        \
                input, output, peers, d_ll128_unroll2_epoch_, rank_, numel);    \
    } while(0)

#define DISPATCH_LL128_UNROLL2_BS(NGPUS)                                        \
    switch(threads_per_block)                                                   \
    {                                                                           \
    case 256: LAUNCH_LL128_UNROLL2(NGPUS, 256); break;                          \
    case 512: LAUNCH_LL128_UNROLL2(NGPUS, 512); break;                          \
    case 1024: LAUNCH_LL128_UNROLL2(NGPUS, 1024); break;                        \
    default:                                                                    \
        throw std::invalid_argument(                                            \
            "allreduce_ll128_unroll2: threads_per_block must be 256, 512 or "   \
            "1024");                                                            \
    }

        switch(world_size_)
        {
        case 2: DISPATCH_LL128_UNROLL2_BS(2); break;
        case 4: DISPATCH_LL128_UNROLL2_BS(4); break;
        case 8: DISPATCH_LL128_UNROLL2_BS(8); break;
        default:
            throw std::runtime_error(
                "allreduce_ll128_unroll2 only supports world_size in (2,4,8). "
                "Actual = " +
                std::to_string(world_size_));
        }

#undef DISPATCH_LL128_UNROLL2_BS
#undef LAUNCH_LL128_UNROLL2
    }

    // LL / LL128 fast path of allreduce for 2-byte dtypes (use_new, output not
    // broadcast). Sets the block size of the chosen kernel, both 0 for none.
    // numel notation a*b mirrors the (tokens, hidden) bench shapes.
    //
    // gfx950 caps are measured against the 1-/2-stage kernels (bf16/fp16,
    // TP2/4/8, registered and eager inputs). With an addend, LL / LL128 fuse
    // the add while 2-stage needs a separate staging add, so they win to larger
    // sizes. Unaligned sizes (bytes not divisible by world_size * 16) can only
    // use 1-stage or the slower naive 2-stage kernel, so they get larger caps.
    void select_ll_path(size_t nbytes, bool has_addend, int& ll_bs, int& ll128_bs) const
    {
        const size_t numel = nbytes / 2;
        ll_bs              = 0;
        ll128_bs           = 0;
        if(is_gfx950_)
        {
            const bool aligned = nbytes % (world_size_ * 16) == 0;
            size_t ll_cap_kb = 0, ll128_cap_kb = 0;
            if(world_size_ == 2)
            {
                ll_cap_kb    = has_addend ? 80 : (aligned ? 64 : 72);
                ll128_cap_kb = has_addend ? (aligned ? 208 : 384) : (aligned ? 0 : 96);
            }
            else if(world_size_ == 4)
                ll_cap_kb = has_addend ? (aligned ? 64 : 112) : (aligned ? 40 : 56);
            else if(world_size_ == 8)
                ll_cap_kb = has_addend ? (aligned ? 56 : 96) : (aligned ? 32 : 48);
            if(nbytes <= ll_cap_kb * 1024)
                ll_bs = 256;
            else if(nbytes <= ll128_cap_kb * 1024)
                ll128_bs = numel <= 16 * 8192 ? 256 : 512;
        }
        else if(world_size_ == 8)
        {
            if(numel <= 4 * 8192)
                ll_bs = 256;
        }
        else if(world_size_ == 4)
        {
            if(numel <= 4 * 7168)
                ll_bs = 256;
            else if(numel <= 4 * 8192)
                ll128_bs = 256;
        }
        else if(world_size_ == 2)
        {
            if(numel <= 4 * 8192)
                ll_bs = 256;
            else if(numel <= 16 * 8192)
                ll128_bs = 256;
            else if(numel <= 64 * 7168)
                ll128_bs = 512;
        }
    }

    // 1-/2-stage crossover of the use_new kernels, shared by allreduce and
    // allreduce_residual. Neither is set when the peers are not fully connected.
    void select_ar_stage(size_t bytes, bool& call_1stage, bool& call_2stage) const
    {
        // gfx950 (bf16/fp16/fp32, TP2/4/8, with and without residual, broadcast
        // and non-broadcast, 2KB to 16MB): 2-stage beats 1-stage at every
        // aligned size. Unaligned sizes run the naive 2-stage kernel, which only
        // wins from 104KB at TP4 and 256KB at TP8, and at every size at TP2.
        if(is_gfx950_ &&
           (world_size_ == 2 || ((world_size_ == 4 || world_size_ == 8) && full_nvlink_)))
        {
            size_t max_1stage_bytes = 0;
            if(bytes % (world_size_ * 16) != 0)
                max_1stage_bytes = world_size_ == 4 ? 104 * 1024 : world_size_ == 8 ? 256 * 1024 : 0;
            // 2-stage needs at least one pack per rank, else it launches 0 blocks.
            call_1stage = bytes < max_1stage_bytes || bytes / 16 < (size_t)world_size_;
            call_2stage = !call_1stage;
            return;
        }
        call_1stage =
            world_size_ == 2 || (full_nvlink_ && ((world_size_ <= 4 && bytes < 160 * 1024) ||
                                                  (world_size_ <= 8 && bytes < 80 * 1024)));
        call_2stage = !call_1stage && full_nvlink_;
    }

    // Whether allreduce (use_new, no addend) runs a one-shot kernel: lamport
    // one-shot, LL, LL128 or 1-stage. elem_size is sizeof(T).
    bool runs_one_shot(size_t nbytes, int elem_size, bool is_broadcast_reg_outptr) const
    {
        const LamportKernel lamport_kernel = lamportDispatch(nbytes / elem_size, elem_size, true);
        if(lamport_kernel != LamportKernel::none)
            return lamport_kernel == LamportKernel::one_shot;
        if(elem_size == 2 && !is_broadcast_reg_outptr)
        {
            int ll_bs, ll128_bs;
            select_ll_path(nbytes, false, ll_bs, ll128_bs);
            if(ll_bs || ll128_bs)
                return true;
        }
        bool call_1stage, call_2stage;
        select_ar_stage(nbytes, call_1stage, call_2stage);
        return call_1stage;
    }

    // Write-mode switch, shared by allreduce and allreduce_residual.
    bool select_ar_write_mode(size_t bytes) const
    {
        // Cached: get_gpu_arch() re-queries the driver on every call.
        static const bool is_gfx942 = get_gpu_arch() == "gfx942";
        return world_size_ == 8 && bytes > 512 * 4096 * 2 && is_gfx942;
    }

    // -----------------------------------------------------------------------
    // Lamport path of allreduce(). self_ptr is this rank's buffer of
    // lamportBufferBytes(world_size_) bytes (uncached), handles/offsets every
    // rank's IPC handle for theirs. The buffer is filled with the sentinel
    // here, so the caller must barrier across ranks after this returns and
    // before the first all-reduce: otherwise a fast peer's first round could be
    // wiped by this memset. Must run outside graph capture.
    // -----------------------------------------------------------------------
    void initLamport(void* self_ptr, const hipIpcMemHandle_t* handles, const int64_t* offsets)
    {
        if(lamport_)
            throw std::runtime_error("initLamport: already initialized");
        if(world_size_ != 2 && world_size_ != 4 && world_size_ != 8)
            throw std::invalid_argument("initLamport: world size must be 2, 4 or 8");
        auto state        = std::make_unique<LamportState>();
        state->rank       = rank_;
        state->world_size = world_size_;
        for(int i = 0; i < world_size_; i++)
        {
            char* base = i == rank_ ? static_cast<char*>(self_ptr)
                                    : open_ipc_handle(&handles[i]) + offsets[i];
            state->one_shot_peers.ptrs[i] = base;
            state->two_shot_peers.ptrs[i] = base + lamportInboxBytes(world_size_);
            state->partial_peers.ptrs[i] =
                base + lamportInboxBytes(world_size_) + 2 * lamportTwoShotInboxBytes(world_size_);
        }
        HIP_CALL(hipMemset(self_ptr, 0xff, lamportBufferBytes(world_size_)));
        HIP_CALL(hipMalloc((void**)&state->d_one_shot_round, sizeof(uint32_t) * kLamportMaxBlocks));
        HIP_CALL(hipMemset(state->d_one_shot_round, 0, sizeof(uint32_t) * kLamportMaxBlocks));
        const size_t two_shot_round_bytes = sizeof(uint32_t) * lamportTwoShotMaxBlocks(world_size_);
        HIP_CALL(hipMalloc((void**)&state->d_two_shot_round, two_shot_round_bytes));
        HIP_CALL(hipMemset(state->d_two_shot_round, 0, two_shot_round_bytes));
        HIP_CALL(hipMalloc((void**)&state->d_rms_slots, sizeof(uint64_t) * kLamportMaxBlocks));
        HIP_CALL(hipMemset(state->d_rms_slots, 0, sizeof(uint64_t) * kLamportMaxBlocks));
        constexpr size_t xcd_slot_bytes = sizeof(uint64_t) * kLamportXcds * kLamportXcdRowBlocks;
        HIP_CALL(hipMalloc((void**)&state->d_rms_xcd_slots, xcd_slot_bytes));
        HIP_CALL(hipMemset(state->d_rms_xcd_slots, 0, xcd_slot_bytes));
        HIP_CALL(hipMalloc((void**)&state->d_rms_ticket, sizeof(uint64_t)));
        const uint64_t first_ticket = 1ull << 32; // epoch 1, see lamportNextEpoch
        HIP_CALL(hipMemcpy(
            state->d_rms_ticket, &first_ticket, sizeof(uint64_t), hipMemcpyHostToDevice));
        int device;
        HIP_CALL(hipGetDevice(&device));
        HIP_CALL(hipDeviceGetAttribute(
            &state->num_cus, hipDeviceAttributeMultiprocessorCount, device));
        {
            constexpr int kProbe = kLamportXcds * kLamportXcdRowBlocks;
            uint32_t* d_xcc;
            uint32_t h_xcc[kProbe];
            HIP_CALL(hipMalloc((void**)&d_xcc, sizeof(h_xcc)));
            lamportXccProbe<><<<kProbe, 64>>>(d_xcc);
            HIP_CALL(hipGetLastError());
            HIP_CALL(hipMemcpy(h_xcc, d_xcc, sizeof(h_xcc), hipMemcpyDeviceToHost));
            HIP_CALL(hipFree(d_xcc));
            state->xcd_round_robin = true;
            for(int i = 0; i < kProbe; ++i)
                state->xcd_round_robin &= h_xcc[i] == h_xcc[i % kLamportXcds];
        }
        HIP_CALL(hipDeviceSynchronize());
        lamport_ = std::move(state);
    }

    // Which lamport kernel allreduce() runs for a 2-byte message of numel
    // elements, none keeps the original dispatch. Every rank must get the same
    // answer, so it depends only on the message and the group.
    //
    // Ranges come from CUDA-graph sweeps (the lamport suite of
    // test_custom_allreduce.py --full; bf16, H 7168 / 8192, registered and
    // copy-in capture) on MI308X (gfx942) and MI350X (gfx950). One set of
    // ranges serves both archs, bounded by gfx950, where the original
    // dispatch catches up on large messages:
    //   TP2        one-shot up to 128KB (8 tokens), two-shot up to 2MB
    //   TP4 / TP8  one-shot up to 64KB (4 tokens),  two-shot up to 1MB
    // Registered input, lamport over the original dispatch inside the ranges:
    //   gfx950  TP2 1.03-1.23x, TP4 1.00-1.39x, TP8 1.02-1.53x
    //   gfx942  TP2 1.02-1.23x, TP4 1.04-1.46x, TP8 1.13-1.47x
    // Just past them on gfx950 the original dispatch is as fast or faster
    // (TP2 0.99x at 3.5MB, TP4 0.98x at 1.75MB, TP8 0.98x at 2MB) and stays
    // so up to 64MB (TP8 down to 0.90x), so it runs there. Two-shot was still
    // 1.01-1.27x faster above these caps on gfx942; that gain is given up.
    // The forced kernels (lamportAllReduce) take up to oneShotMaxBytes()
    // (640KB) and twoShotMaxBytes() (2MB), for the sweeps.
    LamportKernel lamportKernel(int64_t numel) const
    {
        if(!lamport_)
            return LamportKernel::none;
        const int64_t bytes  = numel * 2;
        // one-shot in (0, one_shot_max], then two-shot in (one_shot_max, two_shot_max]
        const int64_t one_shot_max = world_size_ == 2 ? 128 * 1024 : 64 * 1024;
        const int64_t two_shot_max =
            std::min(world_size_ == 2 ? int64_t(2) << 20 : int64_t(1) << 20,
                     lamport_->twoShotMaxBytes());
        if(bytes <= one_shot_max)
            return LamportKernel::one_shot;
        if(bytes <= two_shot_max && bytes % (16 * world_size_) == 0)
            return LamportKernel::two_shot;
        return LamportKernel::none;
    }

    // The lamport kernel allreduce() runs for numel elements of elem_size
    // bytes; all_reduce() in custom_all_reduce.cu asks it too, to skip the
    // copy-in for exactly these messages.
    LamportKernel lamportDispatch(int64_t numel, int64_t elem_size, bool use_new) const
    {
        return elem_size == 2 && use_new ? lamportKernel(numel) : LamportKernel::none;
    }

    // Whether, for a message lamport takes, the fused LL / LL128 add beats
    // lamport on the staged sum. gfx950 (bf16/fp16, aligned and unaligned): at
    // TP2 up to the fused caps of select_ll_path, at TP4 up to 48KB, at TP8 up
    // to 24KB. Unmeasured elsewhere, so lamport, as for a separate add.
    bool fused_add_beats_lamport(size_t nbytes) const
    {
        if(!is_gfx950_)
            return false;
        if(world_size_ != 2 && nbytes > (world_size_ == 4 ? 48 : 24) * 1024)
            return false;
        int ll_bs, ll128_bs;
        select_ll_path(nbytes, true, ll_bs, ll128_bs);
        return ll_bs || ll128_bs;
    }

    // Runs one lamport kernel; LamportKernel::none does nothing. With other
    // (numel elements too) it all-reduces input + other, adding as it loads
    // (lamportLoadPack), bit for bit all-reducing the materialized sum.
    template <typename T>
    void runLamport(hipStream_t stream,
                    const T* input,
                    T* output,
                    int64_t numel,
                    LamportKernel kernel,
                    const T* other = nullptr)
    {
        if(kernel != LamportKernel::none && !lamport_)
            throw std::runtime_error("runLamport: initLamport was not called");
        if(kernel == LamportKernel::one_shot)
            lamport_->runOneShot<T>(stream, input, output, numel, other);
        else if(kernel == LamportKernel::two_shot)
            lamport_->runTwoShot<T>(stream, input, output, numel, other);
    }

    // Which fused lamport all-reduce + residual add + RMSNorm takes numel 2-byte elements
    // in rows of hidden (LamportState::rmsNormKernel); none without the lamport path.
    LamportKernel lamportAllReduceRMSNormKernel(int64_t numel, int64_t hidden) const
    {
        return lamport_ ? lamport_->rmsNormKernel(numel, hidden) : LamportKernel::none;
    }

    // residual_out = residual + all_reduce(input), out = rmsnorm(residual_out) * weight
    // (* (1 + weight) with gemma_norm)
    template <typename T>
    void runLamportRMSNorm(hipStream_t stream,
                           const T* input,
                           const T* residual,
                           const T* weight,
                           T* out,
                           T* residual_out,
                           int64_t numel,
                           int64_t hidden,
                           float eps,
                           LamportKernel kernel,
                           bool gemma_norm)
    {
        if(!lamport_)
            throw std::runtime_error("runLamportRMSNorm: initLamport was not called");
        if(kernel == LamportKernel::one_shot)
            lamport_->runOneShotRMSNorm<T>(
                stream, input, residual, weight, out, residual_out, numel, hidden, eps, gemma_norm);
        else if(kernel == LamportKernel::two_shot)
            lamport_->runTwoShotRMSNorm<T>(
                stream, input, residual, weight, out, residual_out, numel, hidden, eps, gemma_norm);
        else
            throw std::runtime_error("runLamportRMSNorm: kernel must be one_shot or two_shot");
    }

    template <typename T>
    void add_inputs(hipStream_t stream, const T* a, const T* b, T* out, int numel)
    {
        const size_t nPacks = (size_t)numel * sizeof(T) / 16;
        const int blocks = (int)std::min<size_t>(1024, std::max<size_t>(1, (nPacks + 255) / 256));
        ar_add_inputs<T><<<blocks, 256, 0, stream>>>(a, b, out, nPacks);
    }

    // addend != nullptr reduces (input + addend). LL / LL128 read the addend
    // directly; every other path first stages the sum into addend_stage, which
    // must be an IPC-registered buffer (the eager input buffer).
    template <typename T>
    void allreduce(hipStream_t stream,
                   T* input,
                   T* output,
                   int size,
                   bool use_new                 = true,
                   bool is_broadcast_reg_outptr = false,
                   const T* addend              = nullptr,
                   T* addend_stage              = nullptr,
#ifndef USE_ROCM
                   int threads     = 512,
                   int block_limit = 20){
#else
                   int threads     = 512,
                   int block_limit = 16)
    {
#endif
        auto d = 16 / sizeof(T);
    if(size % d != 0)
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    if(block_limit > kMaxBlocks)
        throw std::runtime_error("max supported block limit is " + std::to_string(kMaxBlocks) +
                                 ". Got " + std::to_string(block_limit));

    // Lamport one-shot / two-shot, ahead of every other path (see
    // lamportKernel). It reads only this rank's input, so the registered input,
    // the copy-in pool and an unregistered input all work, and it records no
    // graph buffer. It has no addend input, so with an addend it reduces the
    // staged sum, unless the fused LL / LL128 add below is faster.
    auto stage_addend = [&] {
        if(addend_stage == nullptr)
            throw std::runtime_error("allreduce with addend requires a staging buffer");
        add_inputs<T>(stream, input, addend, addend_stage, size);
        input = addend_stage;
    };
    if constexpr(sizeof(T) == 2)
    {
        const LamportKernel lamport_kernel = lamportDispatch(size, sizeof(T), use_new);
        if(lamport_kernel != LamportKernel::none &&
           (addend == nullptr || !fused_add_beats_lamport((size_t)size * sizeof(T))))
        {
            if(addend != nullptr)
                stage_addend();
            runLamport<T>(stream, input, output, size, lamport_kernel);
            return;
        }
    }

    // -----------------------------------------------------------------------
    // LL / LL128 small-message fast path (gfx9). Routes small messages to the
    // ar_ll_gfx9 / ar_ll128_unroll2 kernels per measured thresholds; anything
    // larger falls through to the existing 1-/2-stage dispatch below. Staging
    // scratch is the meta buffer's kLLScratchBytes region (see
    // allreduce_ll_poc / allreduce_ll128_unroll2).
    //
    // `size` here is still the element count (numel); it is divided down to
    // 16-byte packs only after this block. Thresholds were measured on bf16, so
    // the path is gated to 2-byte dtypes (if constexpr also keeps the LL128
    // 2-byte static_assert out of the fp32 instantiation).
    if constexpr(sizeof(T) == 2)
    {
        if(use_new && !is_broadcast_reg_outptr)
        {
            int ll_bs, ll128_bs;
            select_ll_path((size_t)size * sizeof(T), addend != nullptr, ll_bs, ll128_bs);
            if(ll_bs)
            {
                allreduce_ll_poc<T>(stream, input, output, size, ll_bs, addend);
                return;
            }
            if(ll128_bs)
            {
                allreduce_ll128_unroll2<T>(stream, input, output, size, ll128_bs, addend);
                return;
            }
        }
    }

    if(addend != nullptr)
        stage_addend();

    RankData* input_ptrs  = get_buffer_RD(stream, input);
    RankData* output_ptrs = nullptr;
    if(is_broadcast_reg_outptr)
    {
        output_ptrs = get_output_buffer_RD(stream, output);
    }

    auto bytes = size * sizeof(T);
    size /= d;

    // use new version of allreduce kernel
    if(use_new)
    {
        bool use_write_mode = false;

        int blocks = 16;
        bool call_1stage, call_2stage;
        select_ar_stage(bytes, call_1stage, call_2stage);
        if(call_1stage)
        {
            blocks = std::min(kMaxBlocks,
                              (size + (threads / world_size_) - 1) / (threads / world_size_));
        }
        else if(call_2stage)
        {
            blocks = std::min(kMaxBlocks,
                              (size / world_size_ + (threads / world_size_) - 1) /
                                  (threads / world_size_));
            use_write_mode = select_ar_write_mode(bytes);
        }

#define KL(ngpus, name, ...)                                                                  \
    do                                                                                        \
    {                                                                                         \
        if(is_broadcast_reg_outptr)                                                           \
        {                                                                                     \
            name<T, ngpus, true __VA_OPT__(, ) __VA_ARGS__><<<blocks, threads, 0, stream>>>(  \
                input_ptrs, output_ptrs, sg_, self_sg_, output, rank_, size);                 \
        }                                                                                     \
        else                                                                                  \
        {                                                                                     \
            name<T, ngpus, false __VA_OPT__(, ) __VA_ARGS__><<<blocks, threads, 0, stream>>>( \
                input_ptrs, output_ptrs, sg_, self_sg_, output, rank_, size);                 \
        }                                                                                     \
    } while(0)

#define DISPATCH_REDUCE(ngpus, name)                      \
    do                                                    \
    {                                                     \
        /* these kernels need ngpus to divide 512 */      \
        if(bytes % (ngpus * 16) == 0 && world_size_ != 6) \
        {                                                 \
            if(use_write_mode)                            \
            {                                             \
                KL(ngpus, name##_write_mode);             \
            }                                             \
            else if(size % THREAD_NUM != 0)               \
            {                                             \
                KL(ngpus, name, true);                    \
            }                                             \
            else                                          \
            {                                             \
                KL(ngpus, name);                          \
            }                                             \
        }                                                 \
        else                                              \
        {                                                 \
            KL(ngpus, name##_naive);                      \
        }                                                 \
    } while(0)

#define REDUCE_CASE(ngpus)                               \
    case ngpus: {                                        \
        if(call_1stage)                                  \
        {                                                \
            KL(ngpus, cross_device_reduce_1stage);       \
        }                                                \
        else if(call_2stage)                             \
        {                                                \
            DISPATCH_REDUCE(ngpus, cross_device_reduce_2stage); \
        }                                                \
        break;                                           \
    }

        switch(world_size_)
        {
            REDUCE_CASE(2)
            REDUCE_CASE(4)
            REDUCE_CASE(6)
            REDUCE_CASE(8)
        default:
            throw std::runtime_error(
                "custom allreduce only supports num gpus in (2,4,6,8). Actual num "
                "gpus = " +
                std::to_string(world_size_));
        }
    }
    else // use vllm allreduce kernel
    {
        int blocks = std::min(block_limit, (size + threads - 1) / threads);
#define VLLM_REDUCE_CASE(ngpus)                              \
    case ngpus: {                                            \
        if(world_size_ == 2)                                 \
        {                                                    \
            KL(ngpus, cross_device_reduce_1stage);           \
        }                                                    \
        else if(full_nvlink_)                                \
        {                                                    \
            if((world_size_ <= 4 && bytes < 512 * 1024) ||   \
               (world_size_ <= 8 && bytes < 256 * 1024))     \
            {                                                \
                KL(ngpus, cross_device_reduce_1stage_naive); \
            }                                                \
            else                                             \
            {                                                \
                KL(ngpus, cross_device_reduce_2stage_naive); \
            }                                                \
        }                                                    \
        break;                                               \
    }

        switch(world_size_)
        {
            VLLM_REDUCE_CASE(2)
            VLLM_REDUCE_CASE(4)
            VLLM_REDUCE_CASE(6)
            VLLM_REDUCE_CASE(8)
        default:
            throw std::runtime_error(
                "custom allreduce only supports num gpus in (2,4,6,8). Actual num "
                "gpus = " +
                std::to_string(world_size_));
        }
    }
#undef REDUCE_CASE
#undef KL
}

// allreduce plus a residual that is identical on every rank. Same 1-/2-stage
// and write-mode switches as allreduce, without its LL variants.
template <typename T>
void allreduce_residual(hipStream_t stream,
                        T* input,
                        T* output,
                        const T* residual,
                        int size,
                        bool is_broadcast_reg_outptr,
                        int threads = 512)
{
    auto d = 16 / sizeof(T);
    if(size % d != 0)
        throw std::runtime_error(
            "custom allreduce residual requires input length to be multiple of " +
            std::to_string(d));

    RankData* input_ptrs = get_buffer_RD(stream, input);

    auto bytes = size * sizeof(T);
    size /= d;

    bool call_1stage, call_2stage;
    select_ar_stage(bytes, call_1stage, call_2stage);
    if(!call_1stage && !call_2stage)
        throw std::runtime_error("allreduce_residual requires fully connected peers");
    bool use_write_mode = call_2stage && select_ar_write_mode(bytes);
    // Only the write-mode kernel writes to peer outputs.
    RankData* output_ptrs =
        use_write_mode && is_broadcast_reg_outptr ? get_output_buffer_RD(stream, output) : nullptr;
    int per_rank = call_1stage ? size : size / world_size_;
    int blocks =
        std::min(kMaxBlocks, (per_rank + (threads / world_size_) - 1) / (threads / world_size_));

#define KL_RES(ngpus, name, bcast, ...)                             \
name<T, ngpus, bcast, __VA_ARGS__><<<blocks, threads, 0, stream>>>( \
    input_ptrs, output_ptrs, sg_, self_sg_, output, rank_, size, residual)

    // The warp-split kernels need THREAD_NUM % ngpus == 0 (not TP6) and, for
    // 2-stage, the same pack count on every rank; the rest go naive. TP6 does
    // not instantiate the warp-split kernels. Write mode is TP8 only.
#define RESIDUAL_CASE(ngpus)                                                   \
case ngpus: {                                                                  \
    if constexpr(ngpus == 6)                                                   \
        KL_RES(ngpus, cross_device_reduce_2stage_naive, false, true);          \
    else if(call_2stage && bytes % (ngpus * 16) != 0)                          \
        KL_RES(ngpus, cross_device_reduce_2stage_naive, false, true);          \
    else if(call_1stage)                                                       \
        KL_RES(ngpus, cross_device_reduce_1stage, false, true);                \
    else if constexpr(ngpus == 8)                                              \
    {                                                                          \
        if(use_write_mode && is_broadcast_reg_outptr)                          \
            KL_RES(ngpus, cross_device_reduce_2stage_write_mode, true, true);  \
        else if(use_write_mode)                                                \
            KL_RES(ngpus, cross_device_reduce_2stage_write_mode, false, true); \
        else if(size % THREAD_NUM != 0)                                        \
            KL_RES(ngpus, cross_device_reduce_2stage, false, true, true);      \
        else                                                                   \
            KL_RES(ngpus, cross_device_reduce_2stage, false, false, true);     \
    }                                                                          \
    else if(size % THREAD_NUM != 0)                                            \
        KL_RES(ngpus, cross_device_reduce_2stage, false, true, true);          \
    else                                                                       \
        KL_RES(ngpus, cross_device_reduce_2stage, false, false, true);         \
    break;                                                                     \
}

    switch(world_size_)
    {
        RESIDUAL_CASE(2)
        RESIDUAL_CASE(4)
        RESIDUAL_CASE(6)
        RESIDUAL_CASE(8)
    default:
        throw std::runtime_error("custom allreduce only supports num gpus in (2,4,6,8). Actual num "
                                 "gpus = " +
                                 std::to_string(world_size_));
    }
#undef RESIDUAL_CASE
#undef KL_RES
}

// reduce_scatter dispatch. Python wrapper is responsible for:
//   - normalizing dim < 0
//   - rejecting shapes where n (or k, for kFirst) % ngpus != 0
//   - falling back to an external library when scatter is on the first dim
//     AND the flattened size cannot be vectorized (numel % (ngpus*pack) != 0)
//
// For kLast / kMid, this dispatcher auto-falls-back to the naive kernel when
// the inner dim cannot be vectorized; both kernels live in this file.
template <typename T>
void dispatchReduceScatter(hipStream_t stream, T* input, T* output,
                           int m, int n, int k,
                           ReduceScatterSplitDim split_dim)
{
    RankData* ptrs          = get_buffer_RD(stream, input);
    constexpr int pack_size = 16 / sizeof(T);
    constexpr int kGridCap  = 80;  // bounded by signal slots (see kMaxBlocks)

    switch(split_dim)
    {
    case ReduceScatterSplitDim::kFirst: {
        // Python guarantees k % (ngpus * pack_size) == 0 here.
        int range = k / (world_size_ * pack_size);
        // each block reduces threads / world_size packs per round
        int threads = rs_first_dim_threads(world_size_);
        int lanes   = threads / world_size_;
        dim3 block(threads);
        dim3 grid(std::min(kGridCap, (range + lanes - 1) / lanes));
        switch(world_size_)
        {
        case 8:
            reduce_scatter_split_first_dim<T, 8>
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, range);
            break;
        case 4:
            reduce_scatter_split_first_dim<T, 4>
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, range);
            break;
        case 2:
            reduce_scatter_split_first_dim<T, 2>
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, range);
            break;
        default: throw std::runtime_error("reduce_scatter world_size error");
        }
        break;
    }
    case ReduceScatterSplitDim::kLast: {
        // Framework passes (n_f, k_f); kernel signature is (m, n) where
        // kernel.m = n_f, kernel.n = k_f. n % ngpus is guaranteed by Python.
        bool vec  = (k % (world_size_ * pack_size) == 0);
        int size  = vec ? (n * k) / (world_size_ * pack_size)
                        : (n * k) / world_size_;
        dim3 block(256);
        dim3 grid(std::min(kGridCap, (size + 255) / 256));
#define LAUNCH_LAST(NG)                                                                       \
    do {                                                                                      \
        if(vec)                                                                               \
            reduce_scatter_split_lastdim<T, NG>                                               \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, n, k);       \
        else                                                                                  \
            reduce_scatter_split_lastdim_naive<T, NG>                                         \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, n, k);       \
    } while(0)
        switch(world_size_)
        {
        case 8: LAUNCH_LAST(8); break;
        case 4: LAUNCH_LAST(4); break;
        case 2: LAUNCH_LAST(2); break;
        default: throw std::runtime_error("reduce_scatter world_size error");
        }
#undef LAUNCH_LAST
        break;
    }
    case ReduceScatterSplitDim::kMid: {
        // n is the input's middle-dim length; n % ngpus is guaranteed by Python.
        bool vec  = (k % pack_size == 0);
        int size  = vec ? (m * n * k) / (world_size_ * pack_size)
                        : (m * n * k) / world_size_;
        dim3 block(256);
        dim3 grid(std::min(kGridCap, (size + 255) / 256));
#define LAUNCH_MID(NG)                                                                        \
    do {                                                                                      \
        if(vec)                                                                               \
            reduce_scatter_split_middim<T, NG>                                                \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, m, n, k);    \
        else                                                                                  \
            reduce_scatter_split_middim_naive<T, NG>                                          \
                <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, m, n, k);    \
    } while(0)
        switch(world_size_)
        {
        case 8: LAUNCH_MID(8); break;
        case 4: LAUNCH_MID(4); break;
        case 2: LAUNCH_MID(2); break;
        default: throw std::runtime_error("reduce_scatter world_size error");
        }
#undef LAUNCH_MID
        break;
    }
    default: throw std::runtime_error("reduce_scatter split_dim error");
    }
}

template <typename T>
void dispatchAllGather(
    hipStream_t stream, T* input, T* output, int size, int last_dim_size, int gather_dim)
{
    // Idle DP-attention groups can have empty shards. There is no payload to exchange,
    // and launching zero blocks would leave an error for the next operator to report.
    if(size == 0)
    {
        return;
    }
    RankData* ptrs = get_buffer_RD(stream, input);
    auto d         = 16 / sizeof(T);
    dim3 block(512);
    // only support gather first dim and gather last dim
    // gather first dim
    if(gather_dim == 0)
    {
        if(size % d != 0)
        {
            int block_num = (size + 512 - 1) / 512;
            dim3 grid(std::min(block_num, 80));
            switch(world_size_)
            {
            case 8:
                allgather_naive<T, 8>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            case 4:
                allgather_naive<T, 4>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            case 2:
                allgather_naive<T, 2>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            default: throw std::runtime_error("allgather world_size error");
            }
        }
        else
        {
            size /= d;
            int tnum_per_block = 512 / world_size_;
            int block_num      = (size + tnum_per_block - 1) / tnum_per_block;
            dim3 grid(std::min(block_num, 80));
            switch(world_size_)
            {
            case 8:
                allgather_vec<T, 8>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            case 4:
                allgather_vec<T, 4>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            case 2:
                allgather_vec<T, 2>
                    <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, output, rank_, size);
                break;
            default: throw std::runtime_error("allgather world_size error");
            }
        }
    }
    else // gather last dim
    {
        size /= d;
        int tnum_per_block = 512 / world_size_;
        int block_num      = (size + tnum_per_block - 1) / tnum_per_block;
        dim3 grid(std::min(block_num, 80));
        switch(world_size_)
        {
        case 8:
            allgather_lastdim<T, 8><<<grid, block, 0, stream>>>(
                ptrs, sg_, self_sg_, output, rank_, size, last_dim_size);
            break;
        case 4:
            allgather_lastdim<T, 4><<<grid, block, 0, stream>>>(
                ptrs, sg_, self_sg_, output, rank_, size, last_dim_size);
            break;
        case 2:
            allgather_lastdim<T, 2><<<grid, block, 0, stream>>>(
                ptrs, sg_, self_sg_, output, rank_, size, last_dim_size);
            break;
        default: throw std::runtime_error("allgather world_size error");
        }
    }
}

// First-dim all-gather of `n` tensors in one launch, rank w contributing
// `rows[w]` rows of each: tensor i's rows are `row_bytes[i]` bytes (a multiple
// of 4), read at `in_off[i]` past `inputs[i]` -- a buffer resolved like any
// other collective input (registered, or bound in capture) -- and written to
// `outputs[i]` in rank order.
void dispatchAllGatherV(hipStream_t stream,
                        int n,
                        void* const* inputs,
                        const int64_t* in_off,
                        void* const* outputs,
                        const int64_t* row_bytes,
                        const int64_t* rows)
{
    AllGatherVArgs args{};
    args.n           = n;
    int64_t max_rows = 0, start = 0;
    for(int w = 0; w < world_size_; ++w)
    {
        args.rows[w]      = rows[w];
        args.row_start[w] = start;
        start += rows[w];
        max_rows = std::max(max_rows, rows[w]);
    }
    int64_t units = 0;
    for(int i = 0; i < n; ++i)
    {
        const int64_t bytes = max_rows * row_bytes[i];
        // The kernel walks a rank's slice with 32-bit indices.
        AITER_CHECK(row_bytes[i] % 4 == 0 && bytes <= INT32_MAX,
                    "allgatherv needs rows of a multiple of 4 bytes, under 2 GiB a rank");
        args.dp[i]        = get_buffer_RD(stream, inputs[i]);
        args.in_off[i]    = in_off[i];
        args.out[i]       = static_cast<uint8_t*>(outputs[i]);
        args.row_bytes[i] = row_bytes[i];
        units             = std::max(units, row_bytes[i] % 16 == 0 ? bytes / 16 : bytes / 4);
    }
    // Sized by every rank's row counts, so all ranks launch the same grid:
    // the barrier flags are kept per block, kMaxBlocks of them.
    int tnum_per_block = 512 / world_size_;
    int64_t block_num  = (units + tnum_per_block - 1) / tnum_per_block;
    dim3 grid(static_cast<int>(std::clamp<int64_t>(block_num, 1, kMaxBlocks)));
    dim3 block(512);
    switch(world_size_)
    {
    case 8: allgatherv<8><<<grid, block, 0, stream>>>(args, sg_, self_sg_, rank_); break;
    case 4: allgatherv<4><<<grid, block, 0, stream>>>(args, sg_, self_sg_, rank_); break;
    case 2: allgatherv<2><<<grid, block, 0, stream>>>(args, sg_, self_sg_, rank_); break;
    default: throw std::runtime_error("allgatherv world_size error");
    }
}

// Max rows for the single-kernel 2-stage fused AR+RMSNorm. It runs one block
// per row with the grid capped at kMaxBlocks, so above kMaxBlocks rows blocks
// loop over rows and reduce-scatter + local RMSNorm is faster. MI355X TP4,
// bf16, hidden 7168: 1.08-1.10x at <= 80 rows, 0.94x at 88, 0.79x at 8192.
// TP2/TP8 use the TP4 value until measured.
static constexpr int kFusedArRms2StageMaxRows = kMaxBlocks;

template <typename T>
void dispatchAllGatherLastDimAdd(hipStream_t stream,
                                 T* input,
                                 T* output,
                                 int size,
                                 int last_dim_size,
                                 const T* add_b,
                                 const T* add_c)
{
    RankData* ptrs = get_buffer_RD(stream, input);
    auto d         = 16 / sizeof(T);
    if(size % d != 0 || last_dim_size % d != 0)
        throw std::runtime_error("allgather_lastdim_add needs 16-byte aligned rows");
    size /= d;
    dim3 block(512);
    int tnum_per_block = 512 / world_size_;
    int block_num      = (size + tnum_per_block - 1) / tnum_per_block;
    dim3 grid(std::min(block_num, 80));
#define AG_ADD_CASE(ngpus)                                                                  \
    case ngpus:                                                                            \
        if(add_c != nullptr)                                                               \
            allgather_lastdim_add<T, ngpus, true><<<grid, block, 0, stream>>>(             \
                ptrs, sg_, self_sg_, output, rank_, size, last_dim_size, add_b, add_c);    \
        else                                                                               \
            allgather_lastdim_add<T, ngpus, false><<<grid, block, 0, stream>>>(            \
                ptrs, sg_, self_sg_, output, rank_, size, last_dim_size, add_b, add_c);    \
        break;
    switch(world_size_)
    {
        AG_ADD_CASE(8)
        AG_ADD_CASE(4)
        AG_ADD_CASE(2)
    default: throw std::runtime_error("allgather_lastdim_add world_size error");
    }
#undef AG_ADD_CASE
}

template <typename T>
void dispatchFusedAllReduceRMSNorm(hipStream_t stream,
                                   T* input,
                                   T* residual_inp,
                                   T* residual_out,
                                   T* output,
                                   T* weight,
                                   float eps,
                                   int m,
                                   int input_hidden_dim,
                                   int n,
                                   int out_n,
                                   bool use_1stage,
                                   bool gemma_norm    = false,
                                   int num_norm_rows  = -1,
                                   bool skip_residual = false)
{
    // The 1-stage kernel always adds the residual and normalizes every row.
    if(use_1stage && (skip_residual || (num_norm_rows >= 0 && num_norm_rows < m)))
    {
        throw std::runtime_error("fused allreduce rmsnorm: skip_residual and num_norm_rows < m "
                                 "require use_1stage=false");
    }
    if(num_norm_rows < 0 || num_norm_rows > m)
        num_norm_rows = m;
    auto d   = 16 / sizeof(T);
    int size = m * n;
    if(size % d != 0)
    {
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    }
    RankData* ptrs = get_buffer_RD(stream, input);
    hipDevice_t dev;
    hipDeviceProp_t dev_prop;
    hipGetDevice(&dev);
    hipGetDeviceProperties(&dev_prop, dev);
    uint32_t num_cu = dev_prop.multiProcessorCount;

    auto pack_size = 16 / sizeof(T);
    out_n          = out_n > 0 ? out_n : n;
    if(out_n < n)
    {
        throw std::runtime_error("fused allreduce rmsnorm requires out_hidden_dim >= hidden_dim");
    }
    if((out_n % pack_size) != 0)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm requires out_hidden_dim divisible by pack_size=" +
            std::to_string(pack_size));
    }
    use_1stage     = use_1stage && (n % pack_size == 0) && (n / pack_size <= 1024) &&
                 (out_n / pack_size <= 1024);
#define MAYBE_DISPATCH_1S_KERNEL(NGPUS)                                                    \
    if(use_1stage)                                                                         \
    {                                                                                      \
        if(gemma_norm)                                                                     \
        {                                                                                  \
            allreduce_fusion_kernel_1stage_launcher<T, T, NGPUS, true>(ptrs,               \
                                                                       sg_,                \
                                                                       self_sg_,           \
                                                                       rank_,              \
                                                                       residual_inp,       \
                                                                       residual_out,       \
                                                                       output,             \
                                                                       weight,             \
                                                                       nullptr,            \
                                                                       size,               \
                                                                       input_hidden_dim,   \
                                                                       n,                  \
                                                                       out_n,              \
                                                                       eps,                \
                                                                       stream);            \
        }                                                                                  \
        else                                                                               \
        {                                                                                  \
            allreduce_fusion_kernel_1stage_launcher<T, T, NGPUS, false>(ptrs,              \
                                                                        sg_,               \
                                                                        self_sg_,          \
                                                                        rank_,             \
                                                                        residual_inp,      \
                                                                        residual_out,      \
                                                                        output,            \
                                                                        weight,            \
                                                                        nullptr,           \
                                                                        size,              \
                                                                        input_hidden_dim,  \
                                                                        n,                 \
                                                                        out_n,             \
                                                                        eps,               \
                                                                        stream);           \
        }                                                                                  \
        return;                                                                            \
    }

    // Single-kernel 2-stage fused AR+RMSNorm: each block owns complete tokens
    // in both stages, so RMSNorm folds into the allgather. Other shapes take
    // reduce-scatter + local RMSNorm below. The block must be whole 32-lane
    // groups: ar_fusion_epilogue_block_reduce drops a partial one.
    const int fused_block_size = n / pack_size;
    const bool use_fused_2stage =
        !use_1stage && out_n == n && input_hidden_dim == n && m <= kFusedArRms2StageMaxRows &&
        fused_block_size >= world_size_ && fused_block_size % world_size_ == 0 &&
        fused_block_size % 32 == 0 && fused_block_size <= 1024;
    if(use_fused_2stage)
    {
        fusedAllReduceRMSNorm2Stage<T>(stream,
                                       ptrs,
                                       residual_inp,
                                       residual_out,
                                       output,
                                       weight,
                                       eps,
                                       size,
                                       n,
                                       gemma_norm,
                                       num_norm_rows,
                                       skip_residual);
        return;
    }

    // step 1, run reduce-scatter + allgather cross device save
    dim3 block(512);
    int block_num = ((size / world_size_) + 512 - 1) / 512;
    dim3 grid(std::min(block_num, 80));
    switch(world_size_)
    {
    case 8:
        MAYBE_DISPATCH_1S_KERNEL(8);
        reduce_scatter_cross_device_store<T, 8>
            <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, rank_, m, n, input_hidden_dim);
        break;
    case 4:
        MAYBE_DISPATCH_1S_KERNEL(4);
        reduce_scatter_cross_device_store<T, 4>
            <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, rank_, m, n, input_hidden_dim);
        break;
    case 2:
        MAYBE_DISPATCH_1S_KERNEL(2);
        reduce_scatter_cross_device_store<T, 2>
            <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, rank_, m, n, input_hidden_dim);
        break;
    default: throw std::runtime_error("fused allreduce rmsnorm: unsupported world_size=" + std::to_string(world_size_));
    }

#undef MAYBE_DISPATCH_1S_KERNEL

    // step 2, run allgather local device load + rmsnorm. Plain callers use the
    // ROW_OPTS=false kernels (main's code path).
    if(skip_residual || num_norm_rows < m)
        localRMSNorm<T, true>(stream,
                              residual_inp,
                              residual_out,
                              output,
                              weight,
                              eps,
                              m,
                              n,
                              out_n,
                              gemma_norm,
                              num_norm_rows,
                              skip_residual,
                              num_cu);
    else
        localRMSNorm<T, false>(stream,
                               residual_inp,
                               residual_out,
                               output,
                               weight,
                               eps,
                               m,
                               n,
                               out_n,
                               gemma_norm,
                               num_norm_rows,
                               skip_residual,
                               num_cu);
}

// Defined after the class, so that the instances AITER_CUSTOM_AR_EXT_INSTANCES
// declares extern compile only in custom_all_reduce_ext.cu.
template <typename T>
void fusedAllReduceRMSNorm2Stage(hipStream_t stream,
                                 RankData* ptrs,
                                 T* residual_inp,
                                 T* residual_out,
                                 T* output,
                                 T* weight,
                                 float eps,
                                 int size,
                                 int n,
                                 bool gemma_norm,
                                 int num_norm_rows,
                                 bool skip_residual);
template <typename T, bool ROW_OPTS>
void localRMSNorm(hipStream_t stream,
                  T* residual_inp,
                  T* residual_out,
                  T* output,
                  T* weight,
                  float eps,
                  int m,
                  int n,
                  int out_n,
                  bool gemma_norm,
                  int num_norm_rows,
                  bool skip_residual,
                  uint32_t num_cu);

template <typename T, typename QT>
void dispatchFusedAllReduceRMSNormQuant(hipStream_t stream,
                                        T* input,
                                        T* residual_inp,
                                        T* residual_out,
                                        QT* output,
                                        float* scale_out,
                                        T* weight,
                                        float eps,
                                        int m,
                                        int n,
                                        bool use_1stage,
                                        bool gemma_norm = false,
                                        T* bf16_output  = nullptr)
{
    auto d   = 16 / sizeof(T);
    int size = m * n;
    if(size % d != 0)
    {
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    }
    RankData* ptrs = get_buffer_RD(stream, input);

    auto pack_size   = 16 / sizeof(T);
    bool n_constrain = (n % pack_size == 0) && (n / pack_size <= 1024);
    use_1stage       = use_1stage && n_constrain;

#define launch_fused_allreduce_rmsnorm_quant_1stage(template_launcher, gemma_template_launcher) \
    do                                                                                  \
    {                                                                                   \
        if(gemma_norm)                                                                  \
        {                                                                               \
            gemma_template_launcher(ptrs, sg_, self_sg_, rank_, residual_inp,           \
                                    residual_out, output, weight, scale_out, size, n, n, \
                                    n, eps, stream, bf16_output);                       \
        }                                                                               \
        else                                                                            \
        {                                                                               \
            template_launcher(ptrs, sg_, self_sg_, rank_, residual_inp, residual_out,    \
                              output, weight, scale_out, size, n, n, n, eps, stream,     \
                              bf16_output);                                             \
        }                                                                               \
    } while(0)

#define launch_fused_allreduce_rmsnorm_quant(template_launcher, gemma_template_launcher) \
    do                                                                                   \
    {                                                                                    \
        if(gemma_norm)                                                                   \
        {                                                                                \
            gemma_template_launcher(ptrs, sg_, self_sg_, rank_, residual_inp,            \
                                    residual_out, output, weight, scale_out, size, n,     \
                                    eps, stream, bf16_output);                           \
        }                                                                                \
        else                                                                             \
        {                                                                                \
            template_launcher(ptrs, sg_, self_sg_, rank_, residual_inp, residual_out,     \
                              output, weight, scale_out, size, n, eps, stream,            \
                              bf16_output);                                              \
        }                                                                                \
    } while(0)

#define DISPATCH_AR_FUSION_KERNEL(NGPUS)                                                       \
    if(use_1stage)                                                                             \
    {                                                                                          \
        launch_fused_allreduce_rmsnorm_quant_1stage(                                           \
            (allreduce_fusion_kernel_1stage_launcher<T, QT, NGPUS, false>),                    \
            (allreduce_fusion_kernel_1stage_launcher<T, QT, NGPUS, true>));                    \
        return;                                                                                \
    }                                                                                          \
    else if(n_constrain && (size * sizeof(T) <= 512 * 1024))                                   \
    {                                                                                          \
        launch_fused_allreduce_rmsnorm_quant(                                                  \
            (allreduce_fusion_kernel_2stage_launcher<T, QT, NGPUS, false>),                    \
            (allreduce_fusion_kernel_2stage_launcher<T, QT, NGPUS, true>));                    \
        return;                                                                                \
    }                                                                                          \
    else if(n_constrain)                                                                       \
    {                                                                                          \
        launch_fused_allreduce_rmsnorm_quant(                                                  \
            (allreduce_fusion_kernel_split_launcher<T, QT, NGPUS, false>),                     \
            (allreduce_fusion_kernel_split_launcher<T, QT, NGPUS, true>));                     \
        return;                                                                                \
    }                                                                                          \
    else                                                                                       \
    {                                                                                          \
        printf("fused allreduce rmsnorm quant: n=%d not supported (must be multiple of %lu "   \
               "and n/%lu <= 1024)\n", n, pack_size, pack_size);                               \
    }

    switch(world_size_)
    {
    case 8: DISPATCH_AR_FUSION_KERNEL(8); break;
    case 4: DISPATCH_AR_FUSION_KERNEL(4); break;
    case 2: DISPATCH_AR_FUSION_KERNEL(2); break;
    default: throw std::runtime_error("fused allreduce rmsnorm: unsupported world_size=" + std::to_string(world_size_));
    }

#undef launch_fused_allreduce_rmsnorm_quant
#undef launch_fused_allreduce_rmsnorm_quant_1stage
#undef DISPATCH_AR_FUSION_KERNEL
}

template <typename T, typename QT>
void dispatchFusedAllReduceRMSNormQuantPerGroup(hipStream_t stream,
                                                T* input,
                                                T* residual_inp,
                                                T* residual_out,
                                                QT* output,
                                                float* scale_out,
                                                T* weight,
                                                float eps,
                                                int m,
                                                int n,
                                                int group_size,
                                                bool use_1stage,
                                                T* bf16_output = nullptr,
                                                bool transpose_scale = false,
                                                bool gemma_norm      = false)
{
    auto d   = 16 / sizeof(T);
    int size = m * n;
    if(size % d != 0)
    {
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    }
    // Per-group FP8 quant kernel constraints. The fused epilogue
    // ``ar_fusion_epilogue_per_group`` uses a butterfly ``__shfl_xor``
    // intra-group abs-max reduction with packed 16B loads, which imposes
    // the following requirements on ``group_size``:
    //
    //   (a) group_size > 0
    //   (b) group_size % PACK_SIZE == 0            (PACK_SIZE = 16/sizeof(T))
    //   (c) (group_size / PACK_SIZE) is a power of two
    //   (d) (group_size / PACK_SIZE) <= wavefront size (64 on CDNA)
    //   (e) n % group_size == 0
    //
    // Without (a)-(d) the kernel would silently produce wrong scales
    // (ill-formed butterfly stride, cross-warp shuffles, or a fractional
    // pack per group); without (e) ``num_groups = n / group_size`` would
    // not be an integer. Reject up front with an actionable message.
    constexpr int kPackSize      = 16 / sizeof(T);
    constexpr int kWavefrontSize = 64; // AMD CDNA wavefront width (gfx94x / gfx950)
    if(group_size <= 0)
    {
        throw std::runtime_error(
            "per-group quant requires group_size > 0, got group_size=" +
            std::to_string(group_size));
    }
    if(group_size % kPackSize != 0)
    {
        throw std::runtime_error(
            "per-group quant requires group_size divisible by PACK_SIZE=" +
            std::to_string(kPackSize) + " (16/sizeof(T)), got group_size=" +
            std::to_string(group_size));
    }
    int const threads_per_group_check = group_size / kPackSize;
    if((threads_per_group_check & (threads_per_group_check - 1)) != 0)
    {
        throw std::runtime_error(
            "per-group quant requires group_size/PACK_SIZE to be a power of two "
            "(butterfly __shfl_xor reduction), got group_size=" +
            std::to_string(group_size) +
            " PACK_SIZE=" + std::to_string(kPackSize) +
            " threads_per_group=" + std::to_string(threads_per_group_check));
    }
    if(threads_per_group_check > kWavefrontSize)
    {
        throw std::runtime_error(
            "per-group quant requires group_size/PACK_SIZE <= wavefront size (" +
            std::to_string(kWavefrontSize) +
            "), got group_size=" + std::to_string(group_size) +
            " PACK_SIZE=" + std::to_string(kPackSize) +
            " threads_per_group=" + std::to_string(threads_per_group_check));
    }
    if(n % group_size != 0)
    {
        throw std::runtime_error(
            "per-group quant requires n divisible by group_size, n=" +
            std::to_string(n) + " group_size=" + std::to_string(group_size));
    }
    RankData* ptrs   = get_buffer_RD(stream, input);
    auto pack_size   = 16 / sizeof(T);
    bool n_constrain = (n % pack_size == 0) && (n / pack_size <= 1024);

    use_1stage = use_1stage && n_constrain;

#define DISPATCH_AR_FUSION_PG_KERNEL(NGPUS)                                               \
    if(use_1stage)                                                                         \
    {                                                                                      \
        allreduce_fusion_kernel_1stage_per_group_launcher<T, QT, NGPUS>(                   \
            ptrs, sg_, self_sg_, rank_,                                                     \
            residual_inp, residual_out, output, weight, scale_out,                          \
            size, n, group_size, eps, stream, bf16_output, transpose_scale, gemma_norm);   \
        return;                                                                             \
    }                                                                                      \
    else if(n_constrain && (size * sizeof(T) <= 512 * 1024))                               \
    {                                                                                      \
        allreduce_fusion_kernel_2stage_per_group_launcher<T, QT, NGPUS>(                   \
            ptrs, sg_, self_sg_, rank_,                                                     \
            residual_inp, residual_out, output, weight, scale_out,                          \
            size, n, group_size, eps, stream, bf16_output, transpose_scale, gemma_norm);   \
        return;                                                                             \
    }                                                                                      \
    else if(n_constrain)                                                                   \
    {                                                                                      \
        allreduce_fusion_kernel_split_per_group_launcher<T, QT, NGPUS>(                    \
            ptrs, sg_, self_sg_, rank_,                                                     \
            residual_inp, residual_out, output, weight, scale_out,                          \
            size, n, group_size, eps, stream, bf16_output, transpose_scale, gemma_norm);   \
        return;                                                                             \
    }                                                                                      \
    else                                                                                   \
    {                                                                                      \
        throw std::runtime_error(                                                           \
            "per-group quant fused kernel: unsupported n");                                  \
    }

    switch(world_size_)
    {
    case 8: DISPATCH_AR_FUSION_PG_KERNEL(8); break;
    case 4: DISPATCH_AR_FUSION_PG_KERNEL(4); break;
    case 2: DISPATCH_AR_FUSION_PG_KERNEL(2); break;
    default:
        throw std::runtime_error(
            "fused allreduce rmsnorm per-group quant: unsupported world_size=" +
            std::to_string(world_size_));
    }
#undef DISPATCH_AR_FUSION_PG_KERNEL
}

template <typename T>
void dispatchFusedAllReduceRMSNormQuantMXFP4(hipStream_t stream,
                                             T* input,
                                             T* residual_inp,
                                             T* residual_out,
                                             uint8_t* output,
                                             uint8_t* scale_out,
                                             T* weight,
                                             float eps,
                                             int m,
                                             int n,
                                             bool use_1stage,
                                             T* bf16_output = nullptr,
                                             bool gemma_norm = false,
                                             bool hadamard_rotate = false)
{
    auto d   = 16 / sizeof(T);
    int size = m * n;
    if(size % d != 0)
    {
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    }
    if(n % 32 != 0)
    {
        throw std::runtime_error("MXFP4 fused kernel requires hidden_dim divisible by 32");
    }
    RankData* ptrs   = get_buffer_RD(stream, input);
    auto pack_size   = 16 / sizeof(T);
    int  block_size  = n / (int)pack_size;
    bool n_constrain = (n % pack_size == 0) && (n / pack_size <= 1024);
    bool can_1stage  = use_1stage && n_constrain;
    // 2-stage budget mirrors the per-group FP8 dispatcher: 512 KiB of input
    // bytes is the largest size where keeping the full reduction in shared
    // memory still beats the split (reduce-scatter + local) variant.
    bool stage2_n_ok = (block_size % world_size_) == 0 &&
                       (bf16_output == nullptr || (block_size % 32) == 0);
    bool can_2stage  = !can_1stage && n_constrain && stage2_n_ok &&
                      ((int64_t)size * (int64_t)sizeof(T) <= 512 * 1024);
    if(!can_1stage && !can_2stage)
    {
        throw std::runtime_error(
            "MXFP4 fused kernel: unsupported shape m=" + std::to_string(m) +
            " n=" + std::to_string(n) + " (1-stage requires use_1stage "
            ", 2-stage requires hidden_dim/PACK_SIZE divisible by world_size, "
            "bf16 side-output requires hidden_dim/PACK_SIZE divisible by 32, and "
            "size*sizeof(T) <= 512 KiB)");
    }

#define DISPATCH_AR_FUSION_MXFP4_KERNEL_IMPL(NGPUS, GEMMA, HADAMARD)                        \
    if(can_1stage)                                                                           \
    {                                                                                        \
        allreduce_fusion_kernel_1stage_mxfp4_launcher<T, NGPUS, GEMMA, HADAMARD>(            \
            ptrs, sg_, self_sg_, rank_, residual_inp, residual_out, output, weight,           \
            scale_out, size, n, eps, stream, bf16_output);                                    \
        return;                                                                              \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        allreduce_fusion_kernel_2stage_mxfp4_launcher<T, NGPUS, GEMMA, HADAMARD>(            \
            ptrs, sg_, self_sg_, rank_, residual_inp, residual_out, output, weight,           \
            scale_out, size, n, eps, stream, bf16_output);                                    \
        return;                                                                              \
    }

#define DISPATCH_AR_FUSION_MXFP4_KERNEL_HADAMARD(NGPUS, GEMMA)                              \
    if(hadamard_rotate)                                                                      \
    {                                                                                        \
        DISPATCH_AR_FUSION_MXFP4_KERNEL_IMPL(NGPUS, GEMMA, true)                             \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        DISPATCH_AR_FUSION_MXFP4_KERNEL_IMPL(NGPUS, GEMMA, false)                            \
    }

#define DISPATCH_AR_FUSION_MXFP4_KERNEL(NGPUS)                                              \
    if(gemma_norm)                                                                           \
    {                                                                                        \
        DISPATCH_AR_FUSION_MXFP4_KERNEL_HADAMARD(NGPUS, true)                                \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        DISPATCH_AR_FUSION_MXFP4_KERNEL_HADAMARD(NGPUS, false)                               \
    }

    switch(world_size_)
    {
    case 8: DISPATCH_AR_FUSION_MXFP4_KERNEL(8); break;
    case 4: DISPATCH_AR_FUSION_MXFP4_KERNEL(4); break;
    case 2: DISPATCH_AR_FUSION_MXFP4_KERNEL(2); break;
    default:
        throw std::runtime_error(
            "fused allreduce rmsnorm MXFP4 quant: unsupported world_size=" +
            std::to_string(world_size_));
    }
#undef DISPATCH_AR_FUSION_MXFP4_KERNEL
#undef DISPATCH_AR_FUSION_MXFP4_KERNEL_HADAMARD
#undef DISPATCH_AR_FUSION_MXFP4_KERNEL_IMPL
}

template <typename T, bool FUSE_ROPE>
void dispatchFusedQKNormAllReduce(hipStream_t stream,
                                  T* qkv_in,
                                  T* q_w,
                                  T* k_w,
                                  T* q_out,
                                  T* k_out,
                                  T* v_out,
                                  int token_num,
                                  int hidden_dim_q,
                                  int hidden_dim_k,
                                  int hidden_dim_v,
                                  float eps,
                                  T* cos_sin_cache,
                                  int64_t* position_ids,
                                  int head_dim,
                                  int rotary_dim)
{
    auto d = 16 / sizeof(T);
    if(hidden_dim_q % d != 0 || hidden_dim_k % d != 0 || hidden_dim_v % d != 0)
    {
        throw std::runtime_error("custom allreduce currently requires input length to be multiple "
                                 "of " +
                                 std::to_string(d));
    }
    RankData* ptrs = get_buffer_RD(stream, qkv_in);

#define DISPATCH_QKNORM_AR_FUSION_KERNEL(NGPUS)                                      \
    {                                                                                \
        qknorm_allreduce_fusion_kernel_2stage_launcher<T, NGPUS, FUSE_ROPE>(         \
            ptrs, sg_, self_sg_, rank_, qkv_in, q_w, k_w, q_out, k_out, v_out,       \
            token_num, hidden_dim_q, hidden_dim_k, hidden_dim_v, eps, cos_sin_cache, \
            position_ids, head_dim, rotary_dim, stream);                             \
        return;                                                                      \
    }

    switch(world_size_)
    {
    case 8: DISPATCH_QKNORM_AR_FUSION_KERNEL(8); break;
    case 4: DISPATCH_QKNORM_AR_FUSION_KERNEL(4); break;
    case 2: DISPATCH_QKNORM_AR_FUSION_KERNEL(2); break;
    default:
        throw std::runtime_error("fused qknorm allreduce rmsnorm: unsupported world_size=" +
                                 std::to_string(world_size_));
    }
#undef DISPATCH_QKNORM_AR_FUSION_KERNEL
}

template <typename T>
void dispatchAllReduceMhcPost1Stage(hipStream_t stream,
                                    T* input,
                                    T* next_residual,
                                    T* residual,
                                    float* post_layer_mix,
                                    float* comb_res_mix,
                                    int m,
                                    int input_hidden_dim,
                                    int hidden_size,
                                    int residual_stride)
{
    constexpr int pack_size = 16 / sizeof(T);
    if(input_hidden_dim != hidden_size)
    {
        throw std::runtime_error("AR+MHC post epilogue requires full hidden input");
    }
    if(hidden_size % pack_size != 0 || residual_stride % pack_size != 0)
    {
        throw std::runtime_error("AR+MHC post epilogue requires pack-aligned hidden/stride");
    }
    const int n_packs = hidden_size / pack_size;
    if(n_packs > 512)
    {
        throw std::runtime_error("AR+MHC post epilogue hidden dim too large for two-way CTA");
    }

    RankData* ptrs        = get_buffer_RD(stream, input);
    const bool use_two_way = m >= 8192;
    dim3 block(use_two_way ? n_packs * 2 : n_packs);
    dim3 grid(std::min(m, kMaxBlocks));

#define DISPATCH_AR_MHC_POST_IMPL(NGPUS, TWO_WAY)                               \
    allreduce_mhc_post_large_m_kernel<T, NGPUS, 4, TWO_WAY>                     \
        <<<grid, block, 0, stream>>>(ptrs, sg_, self_sg_, rank_, next_residual, \
                                     residual, post_layer_mix, comb_res_mix, m, \
                                     input_hidden_dim, hidden_size,             \
                                     residual_stride)

#define DISPATCH_AR_MHC_POST(NGPUS)                                             \
    do {                                                                        \
        if(use_two_way)                                                         \
            DISPATCH_AR_MHC_POST_IMPL(NGPUS, true);                             \
        else                                                                    \
            DISPATCH_AR_MHC_POST_IMPL(NGPUS, false);                            \
    } while(0)

    switch(world_size_)
    {
    case 8: DISPATCH_AR_MHC_POST(8); break;
    case 4: DISPATCH_AR_MHC_POST(4); break;
    case 2: DISPATCH_AR_MHC_POST(2); break;
    default:
        throw std::runtime_error("AR+MHC post epilogue: unsupported world_size=" +
                                 std::to_string(world_size_));
    }
#undef DISPATCH_AR_MHC_POST_IMPL
#undef DISPATCH_AR_MHC_POST
}

template <typename T>
void dispatchAllReduceMhcPostLargeM(hipStream_t stream,
                                    T* input,
                                    T* next_residual,
                                    T* residual,
                                    float* post_layer_mix,
                                    float* comb_res_mix,
                                    int m,
                                    int input_hidden_dim,
                                    int hidden_size,
                                    int residual_stride)
{
    dispatchAllReduceMhcPost1Stage<T>(stream,
                                      input,
                                      next_residual,
                                      residual,
                                      post_layer_mix,
                                      comb_res_mix,
                                      m,
                                      input_hidden_dim,
                                      hidden_size,
                                      residual_stride);
}

template <typename T>
void dispatchAllReduceMhcPostSplit(hipStream_t stream,
                                   T* input,
                                   T* next_residual,
                                   T* residual,
                                   float* post_layer_mix,
                                   float* comb_res_mix,
                                   int m,
                                   int input_hidden_dim,
                                   int hidden_size,
                                   int residual_stride)
{
    constexpr int pack_size = 16 / sizeof(T);
    if(input_hidden_dim != hidden_size)
    {
        throw std::runtime_error("AR+MHC post split epilogue requires full hidden input");
    }
    if(hidden_size % pack_size != 0 || residual_stride % pack_size != 0)
    {
        throw std::runtime_error("AR+MHC post split epilogue requires pack-aligned hidden/stride");
    }

    RankData* ptrs = get_buffer_RD(stream, input);

#define DISPATCH_AR_MHC_POST_SPLIT(NGPUS)                                              \
    allreduce_mhc_post_split_launcher<T, NGPUS>(                                       \
        ptrs, sg_, self_sg_, rank_, next_residual, residual, post_layer_mix,            \
        comb_res_mix, m, input_hidden_dim, hidden_size, residual_stride, stream)

    switch(world_size_)
    {
    case 8: DISPATCH_AR_MHC_POST_SPLIT(8); break;
    case 4: DISPATCH_AR_MHC_POST_SPLIT(4); break;
    case 2: DISPATCH_AR_MHC_POST_SPLIT(2); break;
    default:
        throw std::runtime_error("AR+MHC post split epilogue: unsupported world_size=" +
                                 std::to_string(world_size_));
    }
#undef DISPATCH_AR_MHC_POST_SPLIT
}

~CustomAllreduce()
{
    if(d_ll_scratch_peers_)
        (void)hipFree(d_ll_scratch_peers_);
    if(d_ll_poc_block_flags_)
        (void)hipFree(d_ll_poc_block_flags_);
    if(d_ll128_unroll2_epoch_)
        (void)hipFree(d_ll128_unroll2_epoch_);
    for(auto [_, ptr] : ipc_handles_)
    {
        HIP_CALL(hipIpcCloseMemHandle(ptr));
    }
}
};

template <typename T>
void CustomAllreduce::fusedAllReduceRMSNorm2Stage(hipStream_t stream,
                                                  RankData* ptrs,
                                                  T* residual_inp,
                                                  T* residual_out,
                                                  T* output,
                                                  T* weight,
                                                  float eps,
                                                  int size,
                                                  int n,
                                                  bool gemma_norm,
                                                  int num_norm_rows,
                                                  bool skip_residual)
{
    using Launcher = decltype(&allreduce_fusion_kernel_2stage_launcher<T, T, 2>);
    Launcher launcher;
#define FUSED_2STAGE_LAUNCHER(NGPUS)                                         \
    (gemma_norm ? allreduce_fusion_kernel_2stage_launcher<T, T, NGPUS, true> \
                : allreduce_fusion_kernel_2stage_launcher<T, T, NGPUS, false>)
    switch(world_size_)
    {
    case 8: launcher = FUSED_2STAGE_LAUNCHER(8); break;
    case 4: launcher = FUSED_2STAGE_LAUNCHER(4); break;
    case 2: launcher = FUSED_2STAGE_LAUNCHER(2); break;
    default:
        throw std::runtime_error("fused allreduce rmsnorm: unsupported world_size=" +
                                 std::to_string(world_size_));
    }
#undef FUSED_2STAGE_LAUNCHER
    launcher(ptrs,
             sg_,
             self_sg_,
             rank_,
             residual_inp,
             residual_out,
             output,
             weight,
             nullptr,
             size,
             n,
             eps,
             stream,
             nullptr,
             num_norm_rows,
             skip_residual);
}

// ROW_OPTS selects the local RMSNorm kernels' row options (skip_residual,
// num_norm_rows < m); every launch passes them, ROW_OPTS=false kernels ignore them.
template <typename T, bool ROW_OPTS>
void CustomAllreduce::localRMSNorm(hipStream_t stream,
                                   T* residual_inp,
                                   T* residual_out,
                                   T* output,
                                   T* weight,
                                   float eps,
                                   int m,
                                   int n,
                                   int out_n,
                                   bool gemma_norm,
                                   int num_norm_rows,
                                   bool skip_residual,
                                   uint32_t num_cu)
{
    dim3 block(512);
    dim3 grid;
    auto setGrid = [&](int naive_grid_size, const void* kernel_ptr) {
        int occupancy;
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel_ptr, block.x, 0);
        grid.x = naive_grid_size < num_cu * occupancy ? naive_grid_size : num_cu * occupancy;
    };
    auto launch_local_rmsnorm = [&](auto kernel, int naive_grid_size, auto... dims) {
        setGrid(naive_grid_size, reinterpret_cast<const void*>(kernel));
        hipLaunchKernelGGL(kernel,
                           grid,
                           block,
                           0,
                           stream,
                           sg_,
                           residual_inp,
                           residual_out,
                           output,
                           weight,
                           eps,
                           rank_,
                           m,
                           n,
                           dims...,
                           num_norm_rows,
                           skip_residual);
    };
#define LAUNCH_LOCAL_RMSNORM(KERNEL, TNUM, NLOOP, ...)                    \
do                                                                        \
{                                                                         \
    if(gemma_norm)                                                        \
        launch_local_rmsnorm(KERNEL<T, TNUM, NLOOP, true, ROW_OPTS>,      \
                             naive_grid_size __VA_OPT__(, ) __VA_ARGS__); \
    else                                                                  \
        launch_local_rmsnorm(KERNEL<T, TNUM, NLOOP, false, ROW_OPTS>,     \
                             naive_grid_size __VA_OPT__(, ) __VA_ARGS__); \
} while(0)

    // n_packs = number of vectorized elements per row
    constexpr int ar_pack_size = 16 / sizeof(T);
    int n_packs                = n / ar_pack_size;
    if(out_n != n)
    {
        if(n_packs >= 256)
        {
            int n_loop          = (n_packs + 511) / 512;
            int naive_grid_size = m;
            switch(n_loop)
            {
            case 1: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 1, out_n); break;
            case 2: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 2, out_n); break;
            case 3: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 3, out_n); break;
            case 4: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 4, out_n); break;
            default:
                throw std::runtime_error(
                    "fused allreduce rmsnorm pad: n too large, m=" + std::to_string(m) +
                    " n=" + std::to_string(n) + " n_loop=" + std::to_string(n_loop));
            }
        }
        else if(n_packs >= 64)
        {
            // 64 <= n_packs < 256 is one pass of 256 threads (n_loop 1).
            block.x             = 256;
            int naive_grid_size = m;
            LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 256, 1, out_n);
        }
        else
        {
            throw std::runtime_error(
                "fused allreduce rmsnorm pad: n too small, m=" + std::to_string(m) +
                " n=" + std::to_string(n) + " n_packs=" + std::to_string(n_packs) +
                " (need n_packs >= 64, i.e. n >= " + std::to_string(64 * ar_pack_size) + ")");
        }
        return;
    }
    // Choose tnum (block size, must be power of 2) and n_loop
    // local_device_load_rmsnorm handles bounds check for n_packs < tnum * n_loop
    if(n_packs >= 256)
    {
        // tnum=512, n_loop = ceil(n_packs / 512)
        int n_loop          = (n_packs + 511) / 512;
        int naive_grid_size = m;
        if(n_packs == 512 * n_loop)
        {
            // exact fit -> use naive (no bounds check, slightly faster)
            switch(n_loop)
            {
            case 1: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm_naive, 512, 1); break;
            case 2: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm_naive, 512, 2); break;
            case 3: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm_naive, 512, 3); break;
            case 4: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm_naive, 512, 4); break;
            default:
                throw std::runtime_error(
                    "fused allreduce rmsnorm: n too large, m=" + std::to_string(m) +
                    " n=" + std::to_string(n) + " n_loop=" + std::to_string(n_loop));
            }
        }
        else
        {
            // non-exact -> use bounds-checked version
            switch(n_loop)
            {
            case 1: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 1, out_n); break;
            case 2: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 2, out_n); break;
            case 3: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 3, out_n); break;
            case 4: LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 512, 4, out_n); break;
            default:
                throw std::runtime_error(
                    "fused allreduce rmsnorm: n too large, m=" + std::to_string(m) +
                    " n=" + std::to_string(n) + " n_loop=" + std::to_string(n_loop));
            }
        }
    }
    else if(n_packs >= 64)
    {
        // 64 <= n_packs < 256 is one pass of 256 threads (n_loop 1) and never
        // an exact fit, so it takes the bounds-checked kernel.
        block.x             = 256;
        int naive_grid_size = m;
        LAUNCH_LOCAL_RMSNORM(local_device_load_rmsnorm, 256, 1, out_n);
    }
    else
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm: n too small, m=" + std::to_string(m) +
            " n=" + std::to_string(n) + " n_packs=" + std::to_string(n_packs) +
            " (need n_packs >= 64, i.e. n >= " + std::to_string(64 * ar_pack_size) + ")");
    }

#undef LAUNCH_LOCAL_RMSNORM
}

// These instances compile only in csrc/kernels/custom_all_reduce_ext.cu, in
// parallel with custom_all_reduce.cu, which sees them as extern.
#define AITER_CUSTOM_AR_EXT_INSTANCES(EXTERN, T)                                       \
    EXTERN template void CustomAllreduce::fusedAllReduceRMSNorm2Stage<T>(               \
        hipStream_t, RankData*, T*, T*, T*, T*, float, int, int, bool, int, bool);      \
    EXTERN template void CustomAllreduce::localRMSNorm<T, true>(                        \
        hipStream_t, T*, T*, T*, T*, float, int, int, int, bool, int, bool, uint32_t);
AITER_CUSTOM_AR_EXT_INSTANCES(extern, opus::fp32_t)
AITER_CUSTOM_AR_EXT_INSTANCES(extern, opus::fp16_t)
AITER_CUSTOM_AR_EXT_INSTANCES(extern, opus::bf16_t)

/**
 * To inspect PTX/SASS, copy paste this header file to compiler explorer and add
 a template instantiation:
 * template void aiter::CustomAllreduce::allreduce<half>(hipStream_t, half *,
 half *, int, int, int);
*/
} // namespace aiter
