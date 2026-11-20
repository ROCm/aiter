/*
 * Copyright © Advanced Micro Devices, Inc. All rights reserved.
 * Adapted from
 * https://github.com/NVIDIA/TensorRT-LLM/blob/v0.7.1/cpp/tensorrt_llm/kernels/mixtureOfExperts/moe_kernels.cu
 * Copyright (C) 2024-2026, The vLLM team.
 * SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// This translation unit is torch-free: define AITER_NO_TORCH_TYPES before any
// aiter header so aiter_opus_plus.h does not pull in the c10 half/bfloat16
// headers. The kernels use aiter::hip2opus + the _rmTorch dispatch macros, never
// the t2opus<c10::*> specializations, so nothing here needs torch/ATen/c10.
#define AITER_NO_TORCH_TYPES
#include "aiter_dispatch.h"
#include "aiter_hip_common.h"
#include "hip_reduce.h"
#include "aiter_opus_plus.h"
#include "aiter_stream.h"
#include "moe_op.h"
#include "topk_pad_rows.h"

#include <algorithm>
#include <cfloat>
#include <climits>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

namespace vllm {
namespace moe {

// Enum for shared expert scoring functions
enum class SharedExpertScoringFunc
{
    NONE = 0,
    SIGMOID = 1,
    // Future: SOFTMAX = 2, LINEAR = 3, etc.
};

/// Aligned array type
template <typename T,
          /// Number of elements in the array
          int N,
          /// Alignment requirement in bytes
          int Alignment = sizeof(T) * N>
class alignas(Alignment) AlignedArray
{
    float data[N];
};

// ====================== Softmax things ===============================
// We have our own implementation of softmax here so we can support transposing the output
// in the softmax kernel when we extend this module to support expert-choice routing.
template <typename DTYPE, int TPB>
__launch_bounds__(TPB) __global__
    void moeSoftmax(const DTYPE* input,
                    const bool* finished,
                    float* output,
                    const int num_cols,
                    const int input_row_stride)
{
    __shared__ float normalizing_factor;
    __shared__ float float_max;

    // `input` is the caller's gating tensor, whose rows may be strided; `output` is the
    // compact fp32 workspace, so the two need separate row offsets.
    const int thread_row_offset = blockIdx.x * input_row_stride;
    const int output_row_offset = blockIdx.x * num_cols;

    aiter::Sum sum;
    float threadData(-FLT_MAX);

    // Don't touch finished rows.
    if((finished != nullptr) && finished[blockIdx.x])
    {
        return;
    }

    for(int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const int idx = thread_row_offset + ii;
        // NaN loads as -inf so one invalid expert cannot poison the row's max
        // and sum; it ends up with probability 0, like a -inf logit.
        threadData    = max(fmaxf(static_cast<float>(input[idx]), -INFINITY), threadData);
    }

    const float maxElem = block_reduce<float, aiter::Max, TPB, true>(threadData, aiter::Max());
    if(threadIdx.x == 0)
    {
        float_max = maxElem;
    }
    __syncthreads();

    threadData = 0;

    for(int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const int idx = thread_row_offset + ii;
        threadData += exp((fmaxf(static_cast<float>(input[idx]), -INFINITY) - float_max));
    }

    const auto Z = block_reduce<float, aiter::Sum, TPB, true>(threadData, sum);

    if(threadIdx.x == 0)
    {
        normalizing_factor = 1.f / Z;
    }
    __syncthreads();

    // A row with no finite logit (all NaN or -inf) routes nowhere, with
    // probability 0 everywhere. Only such a row has Z = 0 (or NaN): in any other
    // the max alone adds exp(0) = 1.
    const bool dead_row = !(normalizing_factor < INFINITY);
    for(int ii = threadIdx.x; ii < num_cols; ii += TPB)
    {
        const float val =
            dead_row ? 0.f
                     : exp((fmaxf(static_cast<float>(input[thread_row_offset + ii]), -INFINITY) -
                            float_max)) *
                           normalizing_factor;
        output[output_row_offset + ii] = val;
    }
}

template <int TPB>
__launch_bounds__(TPB) __global__ void moeTopK(const float* inputs_after_softmax,
                                               const bool* finished,
                                               float* output,
                                               int* indices,
                                               int* source_rows,
                                               const int num_experts,
                                               const int k,
                                               const int start_expert,
                                               const int end_expert,
                                               const int output_row_stride,
                                               const int index_row_stride,
                                               const bool need_renorm,
                                               const int* num_valid_rows)
{

    using cub_kvp = aiter::KeyValuePair<int, float>;

    cub_kvp thread_kvp;
    aiter::ArgMax arg_max;

    const int num_rows  = gridDim.x;
    const int block_row = blockIdx.x;
    if(aiter::is_pad_row(num_valid_rows, block_row))
    {
        aiter::write_pad_row(output + output_row_stride * block_row,
                             indices + index_row_stride * block_row,
                             k,
                             threadIdx.x,
                             TPB);
        return;
    }

    float renorm_value           = 0.0f;
    const bool row_is_active     = finished ? !finished[block_row] : true;
    const int thread_read_offset = blockIdx.x * num_experts;
    for(int k_idx = 0; k_idx < k; ++k_idx)
    {
        thread_kvp.key   = 0;
        thread_kvp.value = -1.f; // This is OK because inputs are probabilities

        cub_kvp inp_kvp;
        for(int expert = threadIdx.x; expert < num_experts; expert += TPB)
        {
            const int idx = thread_read_offset + expert;
            inp_kvp.key   = expert;
            // A NaN probability enters as 0: it then ranks with the lowest real
            // ones, above the -1 seed, so a NaN row still yields k distinct ids.
            const float prob = inputs_after_softmax[idx];
            inp_kvp.value    = prob != prob ? 0.0f : prob;

            for(int prior_k = 0; prior_k < k_idx; ++prior_k)
            {
                const int prior_winning_expert = indices[index_row_stride * block_row + prior_k];

                if(prior_winning_expert == expert)
                {
                    inp_kvp = thread_kvp;
                }
            }

            thread_kvp = arg_max(inp_kvp, thread_kvp);
        }

        // The __syncthreads() at the end of this loop body also separates
        // consecutive block_reduce rounds, which share one smem staging buffer.
        const cub_kvp result_kvp = block_reduce<cub_kvp, aiter::ArgMax, TPB, true>(thread_kvp, arg_max);
        if(threadIdx.x == 0)
        {
            // Ignore experts the node isn't responsible for with expert parallelism
            const int expert              = result_kvp.key;
            const bool node_uses_expert   = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;

            // source_rows stays compactly packed, matching the fast path.
            const int output_idx  = output_row_stride * block_row + k_idx;
            const int indices_idx = index_row_stride * block_row + k_idx;
            output[output_idx]    = result_kvp.value;
            indices[indices_idx]  = should_process_row ? (expert - start_expert) : num_experts;
            assert(indices[indices_idx] >= 0);
            source_rows[k * block_row + k_idx] = k_idx * num_rows + block_row;

            if(need_renorm)
            {
                renorm_value += result_kvp.value;
            }
        }
        __syncthreads();
    }

    if(need_renorm && threadIdx.x == 0 && renorm_value != 0.f)
    {
        renorm_value = 1 / renorm_value;
        for(int k_idx = 0; k_idx < k; k_idx++)
        {
            int64_t const idx = output_row_stride * block_row + k_idx;
            output[idx] *= renorm_value;
        }
    }
}

// ====================== TopK softmax things ===============================

/*
  A Top-K gating softmax written to exploit when the number of experts in the MoE layers
  are a small power of 2. This allows us to cleanly share the rows among the threads in
  a single warp and eliminate communication between warps (so no need to use shared mem).

  It fuses the softmax, max and argmax into a single kernel.

  Limitations:
  1) This implementation is intended for when the number of experts is a small power of 2.
  2) This implementation assumes k is small, but will work for any k.
*/

template <typename DTYPE,
          int VPT,
          int NUM_EXPERTS,
          int WARPS_PER_CTA,
          int BYTES_PER_LDG,
          bool need_renorm,
          int NUM_SHARED_EXPERTS = 0,
          SharedExpertScoringFunc SCORING_FUNC = SharedExpertScoringFunc::NONE>
__launch_bounds__(WARPS_PER_CTA * opus::get_warp_size()) __global__
    void topkGatingSoftmax(const DTYPE* input,
                           const bool* finished,
                           float* output,
                           const int num_rows,
                           int* indices,
                           int* source_rows,
                           const int k,
                           const int start_expert,
                           const int end_expert,
                           const int output_stride,
                           const int indices_stride,
                           const int input_stride,
                           const int* num_valid_rows)
{
    // We begin by enforcing compile time assertions and setting up compile time constants.
    static_assert(VPT == (VPT & -VPT), "VPT must be power of 2");
    static_assert(NUM_EXPERTS == (NUM_EXPERTS & -NUM_EXPERTS), "NUM_EXPERTS must be power of 2");
    static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG),
                  "BYTES_PER_LDG must be power of 2");
    // static_assert(BYTES_PER_LDG <= 32, "BYTES_PER_LDG must be leq 32");

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG    = BYTES_PER_LDG / sizeof(DTYPE);
    static constexpr int ELTS_PER_ROW    = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD  = VPT / ELTS_PER_LDG;

    // Restrictions based on previous section.
    static_assert(VPT % ELTS_PER_LDG == 0,
                  "The elements per thread must be a multiple of the elements per ldg");
    static_assert(WARP_SIZE % THREADS_PER_ROW == 0,
                  "The threads per row must cleanly divide the threads per warp");
    static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW),
                  "THREADS_PER_ROW must be power of 2");
    static_assert(THREADS_PER_ROW <= WARP_SIZE, "THREADS_PER_ROW can be at most warp size");

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = WARP_SIZE * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA  = WARPS_PER_CTA * ROWS_PER_WARP;

    // Restrictions for previous section.
    static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0,
                  "The elts per row must cleanly divide the total elt per warp");

    // ===================== From this point, we finally start computing run-time variables.
    // ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and a block contains
    // WARPS_PER_CTA warps. This, each block processes a chunk of rows. We start by computing the
    // start row for each block.
    const int cta_base_row = blockIdx.x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per warp.
    const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
    const int thread_row         = warp_base_row + thread_row_in_warp;

    // Threads with indices out of bounds should early exit here.
    if(thread_row >= num_rows)
    {
        return;
    }
    const bool row_is_active = finished ? !finished[thread_row] : true;
    const bool pad           = aiter::is_pad_row(num_valid_rows, thread_row);

    // We finally start setting up the read pointers for each thread. First, each thread jumps to
    // the start of the row it will read.
    const DTYPE* thread_row_ptr = input + thread_row * input_stride;

    // Now, we compute the group each thread belong to in order to determine the first column to
    // start loads.
    const int thread_group_idx         = threadIdx.x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const DTYPE* thread_read_ptr       = thread_row_ptr + first_elt_read_by_thread;

    // Determine the pointer type to use to read in the data depending on the BYTES_PER_LDG template
    // param. In theory, this can support all powers of 2 up to 16. NOTE(woosuk): The original
    // implementation uses CUTLASS aligned array here. We defined our own aligned array and use it
    // here to avoid the dependency on CUTLASS.
    using AccessType = opus::vector_t<DTYPE, ELTS_PER_LDG>;
    using ChunkType  = opus::vector_t<float, ELTS_PER_LDG>;
    using kvp        = aiter::KeyValuePair<int, float>;

    // Finally, we pull in the data from global mem
    float row_chunk[VPT];
    ChunkType* row_chunk_vec_ptr          = reinterpret_cast<ChunkType*>(&row_chunk);
    const AccessType* vec_thread_read_ptr = reinterpret_cast<const AccessType*>(thread_read_ptr);
#pragma unroll
    for(int ii = 0; ii < LDG_PER_THREAD; ++ii)
    {
        AccessType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
        for(int jj = 0; jj < ELTS_PER_LDG; ++jj)
        {
            // NaN loads as -inf, so it ranks with the -inf logits, above the
            // NaN that marks a selected expert: a row of them still yields k
            // distinct ids instead of repeating the first one.
#if __clang_major__ < 20
            const float v = opus::scalar_to_fp32(vec[jj]);
#else
            const float v = static_cast<float>(vec[jj]);
#endif
            row_chunk_vec_ptr[ii][jj] = fmaxf(v, -INFINITY);
        }
    }

    // Process shared experts: use the thread subgroup working on this row
    // to load shared experts at the row's end, compute sigmoid, and write to output
    // All threads in THREADS_PER_ROW collaborate for maximum coalescing
    if constexpr(NUM_SHARED_EXPERTS > 0 && SCORING_FUNC != SharedExpertScoringFunc::NONE)
    {
        // Each thread in the row subgroup processes one or more shared experts
        // thread_group_idx ranges from 0 to THREADS_PER_ROW-1
        // Shared experts are at thread_row_ptr[NUM_EXPERTS + shared_idx]

#pragma unroll
        for(int shared_idx = thread_group_idx; shared_idx < NUM_SHARED_EXPERTS; shared_idx += THREADS_PER_ROW)
        {
            // Load shared expert logit at row's end (perfectly coalesced across threads)
            const float logit = static_cast<float>(thread_row_ptr[NUM_EXPERTS + shared_idx]);

            // Apply scoring function using constexpr dispatch
            float score;
            if constexpr(SCORING_FUNC == SharedExpertScoringFunc::SIGMOID)
            {
                score = 1.0f / (1.0f + expf(-logit));
            }
            // Future scoring functions: else if constexpr(SCORING_FUNC == ...) { ... }

            // Write directly to output buffer
            const int out_idx = output_stride * thread_row + k + shared_idx;
            output[out_idx] = score;
        }
    }

    // First, do an in-thread max reduction to get the max value and its index.
    float thread_max      = row_chunk[0];
    int first_topk_expert = first_elt_read_by_thread;
#pragma unroll
    for(int ii = 1; ii < VPT; ++ii)
    {
        if(thread_max < row_chunk[ii])
        {
            thread_max        = row_chunk[ii];
            first_topk_expert = first_elt_read_by_thread + ii;
        }
    }

    // Now, we find the max within the thread group and distribute among the threads.
    auto arg_max = [](const kvp& a, const kvp& b) {
        if(a.value > b.value || (a.value == b.value && a.key < b.key))
        {
            return a;
        }
        return b;
    };
    kvp thread_kvp    = {first_topk_expert, thread_max};
    thread_kvp        = multithread_reduce(thread_kvp, arg_max, THREADS_PER_ROW);
    thread_max        = thread_kvp.value;
    first_topk_expert = thread_kvp.key;
    // A row with no finite logit (all NaN or -inf) would softmax to NaN. It
    // routes nowhere instead: k distinct ids at weight 0, as topk_gating weights
    // a dead row.
    const bool dead_row = thread_max == -INFINITY;

    // From this point, thread max in all the threads have the max within the row.
    // Next: select top-K and compute softmax only on them; if need_renorm=false, normalize by the
    // full row.
    int start_col                           = first_elt_read_by_thread;
    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    float renorm_value = 0.0f;
    for(int k_idx = 0; k_idx < k; ++k_idx)
    {
        float max_val;
        int expert;
        if(k_idx == 0)
        {
            max_val = thread_max;
            expert  = first_topk_expert;
        }
        else
        {
            // First, each thread does the local argmax: the max, then the first
            // column holding it. fmaxf (IEEE maxNum) skips a selected expert (NaN),
            // and a -inf one left still beats it.
            max_val = row_chunk[0];
#pragma unroll
            for(int ii = 1; ii < VPT; ++ii)
            {
                max_val = fmaxf(max_val, row_chunk[ii]);
            }
            expert = start_col;
#pragma unroll
            for(int ldg = LDG_PER_THREAD - 1, col = start_col + ldg * COLS_PER_GROUP_LDG;
                ldg >= 0;
                --ldg, col -= COLS_PER_GROUP_LDG)
            {
#pragma unroll
                for(int ii = ELTS_PER_LDG - 1; ii >= 0; --ii)
                {
                    if(row_chunk[ldg * ELTS_PER_LDG + ii] == max_val)
                    {
                        expert = col + ii;
                    }
                }
            }
            // Every expert of this thread is selected: bid below any expert left.
            if(max_val != max_val)
            {
                max_val = -INFINITY;
                expert  = INT_MAX;
            }

            // Now, we perform the argmax reduce.
            kvp thread_kvp = {expert, max_val};
            thread_kvp     = multithread_reduce(thread_kvp, arg_max, THREADS_PER_ROW);
            max_val        = thread_kvp.value;
            expert         = thread_kvp.key;
        }
        // Write the max for this k iteration to global memory.
        if(thread_group_idx == 0)
        {
            // Add a guard to ignore experts not included by this node
            const bool node_uses_expert   = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;

            // The lead thread from each sub-group will write out the final results to global
            // memory. (This will be a single) thread per row of the input/output matrices.
            const int output_idx  = output_stride * thread_row + k_idx;
            const int indices_idx = indices_stride * thread_row + k_idx;
            const int idx         = k * thread_row + k_idx;
            const float numer     = dead_row ? 0.f : expf(max_val - thread_max);
            output[output_idx]    = pad ? 0.f : numer;
            indices[indices_idx]  = pad                  ? -1
                                    : should_process_row ? (expert - start_expert)
                                                         : NUM_EXPERTS;
            source_rows[idx]      = k_idx * num_rows + thread_row;

            // Accumulate renorm scalar
            renorm_value += numer;
        }

        // Finally, we clear the value in the thread with the current max
        {
            const int ldg_group_for_expert     = expert / COLS_PER_GROUP_LDG;
            const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;

            // Only the thread in the group which produced the max will reset the "winning" value to
            // NaN: below the -inf of an invalid expert, which must still be selectable.
            if(thread_group_idx == thread_to_clear_in_group)
            {
                const int offset_for_expert = expert % ELTS_PER_LDG;
                row_chunk[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = __builtin_nanf("");
            }
        }
    }

    if constexpr(need_renorm)
    {
        if(thread_group_idx == 0 && renorm_value != 0.f)
        {
            renorm_value = 1 / renorm_value;
            for(int k_idx = 0; k_idx < k; k_idx++)
            {
                int64_t const idx = output_stride * thread_row + k_idx;
                output[idx] *= renorm_value;
            }
        }
    }
    else
    {
        float thread_sum_rest = 0.f;
        // fmaxf: a selected expert (NaN) adds 0. A dead row holds only -inf and
        // NaN, so measuring from 0 instead of its -inf max adds 0 for each.
        const float sum_max = dead_row ? 0.f : thread_max;
#pragma unroll
        for(int ii = 0; ii < VPT; ++ii)
        {
            thread_sum_rest += expf(fmaxf(row_chunk[ii], -INFINITY) - sum_max);
        }
        float row_sum_rest = multithread_reduce(
            thread_sum_rest, [](float a, float b) { return a + b; }, THREADS_PER_ROW);

        if(thread_group_idx == 0)
        {
            const float Z = renorm_value + row_sum_rest;
            if(Z != 0.f)
            {
                const float scale = 1.f / Z;
                for(int k_idx = 0; k_idx < k; ++k_idx)
                {
                    const int out_idx = output_stride * thread_row + k_idx;
                    output[out_idx] *= scale;
                }
            }
        }
    }
}

namespace topk_detail {
// Constructs some constants needed to partition the work across threads at compile time.
template <typename DTYPE, int EXPERTS, int BYTES_PER_LDG>
struct TopkConstants
{
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(DTYPE);
    static_assert(EXPERTS / (ELTS_PER_LDG * WARP_SIZE) == 0 ||
                      EXPERTS % (ELTS_PER_LDG * WARP_SIZE) == 0,
                  "");
    // AITER_CHECK(EXPERTS / (ELTS_PER_LDG * WARP_SIZE) > 1, "not supported");
    static constexpr int VECs_PER_THREAD = 1;
    static constexpr int VPT             = VECs_PER_THREAD * ELTS_PER_LDG;
    static constexpr int THREADS_PER_ROW = EXPERTS / VPT;
};
} // namespace topk_detail

template <typename DTYPE,
          int EXPERTS,
          int WARPS_PER_TB,
          int NUM_SHARED_EXPERTS = 0,
          SharedExpertScoringFunc SCORING_FUNC = SharedExpertScoringFunc::NONE>
void topkGatingSoftmaxLauncherHelper(const DTYPE* input,
                                     const bool* finished,
                                     float* output,
                                     int* indices,
                                     int* source_row,
                                     const int num_rows,
                                     const int k,
                                     const int start_expert,
                                     const int end_expert,
                                     const int output_stride,
                                     const int indices_stride,
                                     const int input_stride,
                                     const bool need_renorm,
                                     hipStream_t stream,
                                     const int* num_valid_rows)
{
    static constexpr std::size_t MAX_BYTES_PER_LDG = EXPERTS < 512 ? 32 : 64;

    static constexpr int BYTES_PER_LDG = MIN(MAX_BYTES_PER_LDG, sizeof(DTYPE) * EXPERTS);
    using Constants                    = topk_detail::TopkConstants<DTYPE, EXPERTS, BYTES_PER_LDG>;
    AITER_CHECK(EXPERTS / (Constants::ELTS_PER_LDG * WARP_SIZE) <= 1, "EXPERTS:", EXPERTS, " not supported");
    static constexpr int VPT           = Constants::VPT;
    int ROWS_PER_WARP   = get_warp_size_func() / Constants::THREADS_PER_ROW;
    int num_warps                = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    int num_blocks               = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

    dim3 block_dim(WARP_SIZE, WARPS_PER_TB);
    if(need_renorm)
    {
        topkGatingSoftmax<DTYPE, VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, true, NUM_SHARED_EXPERTS, SCORING_FUNC>
            <<<num_blocks, block_dim, 0, stream>>>(input,
                                                   finished,
                                                   output,
                                                   num_rows,
                                                   indices,
                                                   source_row,
                                                   k,
                                                   start_expert,
                                                   end_expert,
                                                   output_stride,
                                                   indices_stride,
                                                   input_stride,
                                                   num_valid_rows);
    }
    else
    {
        topkGatingSoftmax<DTYPE, VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, false, NUM_SHARED_EXPERTS, SCORING_FUNC>
            <<<num_blocks, block_dim, 0, stream>>>(input,
                                                   finished,
                                                   output,
                                                   num_rows,
                                                   indices,
                                                   source_row,
                                                   k,
                                                   start_expert,
                                                   end_expert,
                                                   output_stride,
                                                   indices_stride,
                                                   input_stride,
                                                   num_valid_rows);
    }
}

#define LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, NUM_SHARED, SCORING)          \
    topkGatingSoftmaxLauncherHelper<DTYPE, NUM_EXPERTS, WARPS_PER_TB, NUM_SHARED, SCORING>(\
                                                                      gating_output,        \
                                                                      nullptr,              \
                                                                      topk_weights,         \
                                                                      topk_indicies,        \
                                                                      token_expert_indices, \
                                                                      num_tokens,           \
                                                                      topk,                 \
                                                                      0,                    \
                                                                      num_experts,          \
                                                                      topk_weights_stride,  \
                                                                      topk_id_stride,       \
                                                                      gating_token_stride,  \
                                                                      need_renorm,          \
                                                                      stream,               \
                                                                      num_valid_rows);

// Helper macro that dispatches based on num_shared_experts and scoring function
#define LAUNCH_SOFTMAX(NUM_EXPERTS, WARPS_PER_TB)                                           \
    do {                                                                                    \
        if(num_shared_experts == 0) {                                                       \
            LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 0,                       \
                                      SharedExpertScoringFunc::NONE);                       \
        } else if(scoring_func_enum == SharedExpertScoringFunc::SIGMOID) {                  \
            switch(num_shared_experts) {                                                    \
            case 1: LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 1,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 2: LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 2,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 4: LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 4,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 8: LAUNCH_SOFTMAX_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 8,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            default:                                                                        \
                AITER_CHECK(false, "Unsupported num_shared_experts: " +                    \
                            std::to_string(num_shared_experts) +                            \
                            ". Supported values: 1, 2, 4, 8");                              \
            }                                                                               \
        } else {                                                                            \
            AITER_CHECK(false, "Unsupported scoring function");                             \
        }                                                                                   \
    } while(0)

// Kernel to apply sigmoid scoring to shared experts
template <typename DTYPE, int TPB>
__launch_bounds__(TPB) __global__
    void applySharedExpertSigmoid(const DTYPE* shared_gating_input,
                                  float* shared_weights,
                                  const int num_tokens,
                                  const int num_shared_experts,
                                  const int input_stride,
                                  const int output_stride,
                                  const int shared_expert_start_idx)
{
    const int token_idx = blockIdx.x;
    if(token_idx >= num_tokens)
        return;

    for(int expert_idx = threadIdx.x; expert_idx < num_shared_experts; expert_idx += TPB)
    {
        const int input_idx  = token_idx * input_stride + shared_expert_start_idx + expert_idx;
        const int output_idx = token_idx * output_stride + expert_idx;

        // Apply sigmoid: 1 / (1 + exp(-x))
        const float x = static_cast<float>(shared_gating_input[input_idx]);
        const float sigmoid_val = 1.0f / (1.0f + expf(-x));
        shared_weights[output_idx] = sigmoid_val;
    }
}

template <typename DTYPE>
void topkGatingSoftmaxKernelLauncher(const DTYPE* gating_output,
                                     float* topk_weights,
                                     int* topk_indicies,
                                     int* token_expert_indices,
                                     float* softmax_workspace,
                                     const int num_tokens,
                                     const int num_experts,
                                     const int num_shared_experts,
                                     const std::string& shared_experts_scoring_func,
                                     const int topk,
                                     const int topk_weights_stride,
                                     const int topk_id_stride,
                                     const int gating_token_stride,
                                     const bool need_renorm,
                                     hipStream_t stream,
                                     const int* num_valid_rows)
{
    // Convert string to enum for template dispatch
    SharedExpertScoringFunc scoring_func_enum = SharedExpertScoringFunc::NONE;
    if(num_shared_experts > 0 && !shared_experts_scoring_func.empty())
    {
        if(shared_experts_scoring_func == "sigmoid")
        {
            scoring_func_enum = SharedExpertScoringFunc::SIGMOID;
        }
        else
        {
            AITER_CHECK(false, "Unsupported shared expert scoring function: " + shared_experts_scoring_func);
        }
    }

    // Note: num_experts here is the routing experts count (passed from wrapper)
    // Shared experts are processed within the same kernel using template params
    static constexpr int WARPS_PER_TB = 8;
    switch(num_experts)
    {
    case 1: LAUNCH_SOFTMAX(1, WARPS_PER_TB); break;
    case 2: LAUNCH_SOFTMAX(2, WARPS_PER_TB); break;
    case 4: LAUNCH_SOFTMAX(4, WARPS_PER_TB); break;
    case 8: LAUNCH_SOFTMAX(8, WARPS_PER_TB); break;
    case 16: LAUNCH_SOFTMAX(16, WARPS_PER_TB); break;
    case 32: LAUNCH_SOFTMAX(32, WARPS_PER_TB); break;
    case 64: LAUNCH_SOFTMAX(64, WARPS_PER_TB); break;
    case 128: LAUNCH_SOFTMAX(128, WARPS_PER_TB); break;
    case 256: LAUNCH_SOFTMAX(256, WARPS_PER_TB); break;
    case 512: LAUNCH_SOFTMAX(512, 2); break;
    default: {
        AITER_CHECK(
            softmax_workspace != nullptr,
            "softmax_workspace must be provided for num_experts that are not a power of 2.");
        static constexpr int TPB = 256;
        moeSoftmax<DTYPE, TPB><<<num_tokens, TPB, 0, stream>>>(
            gating_output, nullptr, softmax_workspace, num_experts, gating_token_stride);
        moeTopK<TPB><<<num_tokens, TPB, 0, stream>>>(softmax_workspace,
                                                     nullptr,
                                                     topk_weights,
                                                     topk_indicies,
                                                     token_expert_indices,
                                                     num_experts,
                                                     topk,
                                                     0,
                                                     num_experts,
                                                     topk_weights_stride,
                                                     topk_id_stride,
                                                     need_renorm,
                                                     num_valid_rows);

        // Handle shared experts for non-power-of-2 case
        if(num_shared_experts > 0 && !shared_experts_scoring_func.empty())
        {
            if(shared_experts_scoring_func == "sigmoid")
            {
                applySharedExpertSigmoid<DTYPE, TPB><<<num_tokens, TPB, 0, stream>>>(
                    gating_output,
                    topk_weights + topk,
                    num_tokens,
                    num_shared_experts,
                    gating_token_stride,
                    topk_weights_stride,
                    num_experts);
            }
        }
    }
    }
}

template <typename scalar_t, int TOPK>
__global__ void moe_sum_kernel(scalar_t* __restrict__ out,         // [..., d]
                               const scalar_t* __restrict__ input, // [..., topk, d]
                               const int d)
{
    const int64_t token_idx = blockIdx.x;
    for(int64_t idx = threadIdx.x; idx < d; idx += blockDim.x)
    {
        // Accumulate in fp32 (matches torch.sum accumulation dtype) so the native
        // HIP scalar types (__half / hip_bfloat16) sum correctly.
        float x = 0.0f;
#pragma unroll
        for(int k = 0; k < TOPK; ++k)
        {
            x += static_cast<float>(input[token_idx * TOPK * d + k * d + idx]);
        }
        out[token_idx * d + idx] = static_cast<scalar_t>(x);
    }
}

// ============================================================================
// Option A ("fuse-gate") SEPARATE OP: physically-duplicated copies of the
// shared-expert-gate fused path. Kept distinct from the base topk_softmax so
// the base kernel carries no s_gate LDS penalty and the two paths never share
// a template instantiation. Bodies are verbatim copies with renamed identifiers.
// ============================================================================

template <typename DTYPE,
          int VPT,
          int NUM_EXPERTS,
          int WARPS_PER_CTA,
          int BYTES_PER_LDG,
          bool need_renorm,
          int NUM_SHARED_EXPERTS = 0,
          SharedExpertScoringFunc SCORING_FUNC = SharedExpertScoringFunc::NONE>
__launch_bounds__(WARPS_PER_CTA * opus::get_warp_size()) __global__
    void topkGatingSoftmaxFusedGate(const DTYPE* input,
                           const bool* finished,
                           float* output,
                           const int num_rows,
                           int* indices,
                           int* source_rows,
                           const int k,
                           const int start_expert,
                           const int end_expert,
                           const int output_stride,
                           const int indices_stride,
                           const int input_stride,
                           const int* num_valid_rows,
                           // Option A ("fuse-gate") shared-expert inputs. gate_weight
                           // != nullptr selects in-kernel GEMV scoring; otherwise the
                           // shared logit is read from input's trailing columns (legacy).
                           const DTYPE* shared_hidden_states,
                           const DTYPE* shared_gate_weight,
                           const int shared_hidden_size,
                           const int shared_hidden_stride,
                           const float shared_expert_scale,
                           const int shared_expert_base)
{
    // We begin by enforcing compile time assertions and setting up compile time constants.
    static_assert(VPT == (VPT & -VPT), "VPT must be power of 2");
    static_assert(NUM_EXPERTS == (NUM_EXPERTS & -NUM_EXPERTS), "NUM_EXPERTS must be power of 2");
    static_assert(BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG),
                  "BYTES_PER_LDG must be power of 2");
    // static_assert(BYTES_PER_LDG <= 32, "BYTES_PER_LDG must be leq 32");

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG    = BYTES_PER_LDG / sizeof(DTYPE);
    static constexpr int ELTS_PER_ROW    = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD  = VPT / ELTS_PER_LDG;

    // Restrictions based on previous section.
    static_assert(VPT % ELTS_PER_LDG == 0,
                  "The elements per thread must be a multiple of the elements per ldg");
    static_assert(WARP_SIZE % THREADS_PER_ROW == 0,
                  "The threads per row must cleanly divide the threads per warp");
    static_assert(THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW),
                  "THREADS_PER_ROW must be power of 2");
    static_assert(THREADS_PER_ROW <= WARP_SIZE, "THREADS_PER_ROW can be at most warp size");

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = WARP_SIZE * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA  = WARPS_PER_CTA * ROWS_PER_WARP;

    // Restrictions for previous section.
    static_assert(ELTS_PER_WARP % ELTS_PER_ROW == 0,
                  "The elts per row must cleanly divide the total elt per warp");

    // ===================== From this point, we finally start computing run-time variables.
    // ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and a block contains
    // WARPS_PER_CTA warps. This, each block processes a chunk of rows. We start by computing the
    // start row for each block.
    const int cta_base_row = blockIdx.x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per warp.
    const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
    const int thread_row         = warp_base_row + thread_row_in_warp;

    // Fuse-gate (Option A): stage gate_weight into LDS once per block -- it is the same
    // for every row, so all ROWS_PER_CTA rows then read it from LDS instead of re-reading
    // ~8KB from L2 per row. This runs in the prologue, BEFORE the out-of-range early
    // return, so every thread reaches the (uniform) __syncthreads and the block cannot
    // deadlock. use_lds_gate is uniform across the block (depends only on kernel args).
    static constexpr int GATE_LDS_CAP = 4096;  // per shared expert; covers hidden_size <= 4096
    // Only stage into LDS when the static buffer fits the 64KB LDS budget:
    // NUM_SHARED_EXPERTS * GATE_LDS_CAP * sizeof(DTYPE) must be <= 65536. Otherwise
    // (e.g. fp32 with 8 shared experts = 128KB) sizing the array would fail to compile,
    // so shrink it to 1 and read the gate from global instead -- the caching
    // optimization is dropped but the result is identical.
    static constexpr bool GATE_LDS_FITS =
        NUM_SHARED_EXPERTS > 0 &&
        NUM_SHARED_EXPERTS * GATE_LDS_CAP * static_cast<int>(sizeof(DTYPE)) <= 65536;
    static constexpr int GATE_LDS_SLOTS = GATE_LDS_FITS ? NUM_SHARED_EXPERTS * GATE_LDS_CAP : 1;
    __shared__ __attribute__((aligned(64))) DTYPE s_gate[GATE_LDS_SLOTS];
    bool use_lds_gate = false;
    if constexpr(NUM_SHARED_EXPERTS > 0 && SCORING_FUNC != SharedExpertScoringFunc::NONE &&
                 GATE_LDS_FITS)
    {
        use_lds_gate = shared_hidden_size <= GATE_LDS_CAP;
        if(use_lds_gate)
        {
            const int tid      = threadIdx.y * blockDim.x + threadIdx.x;
            const int nthreads = blockDim.x * blockDim.y;
            const int total    = NUM_SHARED_EXPERTS * shared_hidden_size;
            for(int i = tid; i < total; i += nthreads)
            {
                s_gate[i] = shared_gate_weight[i];
            }
            __syncthreads();
        }
    }

    // Threads with indices out of bounds should early exit here.
    if(thread_row >= num_rows)
    {
        return;
    }
    const bool row_is_active = finished ? !finished[thread_row] : true;
    const bool pad           = aiter::is_pad_row(num_valid_rows, thread_row);

    // We finally start setting up the read pointers for each thread. First, each thread jumps to
    // the start of the row it will read.
    const DTYPE* thread_row_ptr = input + thread_row * input_stride;

    // Now, we compute the group each thread belong to in order to determine the first column to
    // start loads.
    const int thread_group_idx         = threadIdx.x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const DTYPE* thread_read_ptr       = thread_row_ptr + first_elt_read_by_thread;

    // Determine the pointer type to use to read in the data depending on the BYTES_PER_LDG template
    // param. In theory, this can support all powers of 2 up to 16. NOTE(woosuk): The original
    // implementation uses CUTLASS aligned array here. We defined our own aligned array and use it
    // here to avoid the dependency on CUTLASS.
    using AccessType = opus::vector_t<DTYPE, ELTS_PER_LDG>;
    using ChunkType  = opus::vector_t<float, ELTS_PER_LDG>;
    using kvp        = aiter::KeyValuePair<int, float>;

    // Finally, we pull in the data from global mem
    float row_chunk[VPT];
    ChunkType* row_chunk_vec_ptr          = reinterpret_cast<ChunkType*>(&row_chunk);
    const AccessType* vec_thread_read_ptr = reinterpret_cast<const AccessType*>(thread_read_ptr);
#pragma unroll
    for(int ii = 0; ii < LDG_PER_THREAD; ++ii)
    {
        AccessType vec = vec_thread_read_ptr[ii * THREADS_PER_ROW];
        for(int jj = 0; jj < ELTS_PER_LDG; ++jj)
        {
            // NaN loads as -inf, so it ranks with the -inf logits, above the
            // NaN that marks a selected expert: a row of them still yields k
            // distinct ids instead of repeating the first one.
            const float v             = static_cast<float>(vec[jj]);
            row_chunk_vec_ptr[ii][jj] = fmaxf(v, -INFINITY);
        }
    }

    // Process shared experts: use the thread subgroup working on this row
    // to load shared experts at the row's end, compute sigmoid, and write to output
    // All threads in THREADS_PER_ROW collaborate for maximum coalescing
    if constexpr(NUM_SHARED_EXPERTS > 0 && SCORING_FUNC != SharedExpertScoringFunc::NONE)
    {
        // Fuse-gate (Option A): the THREADS_PER_ROW lanes of this row cooperate on
        // each shared expert's gate GEMV. Lanes issue WIDE vectorized loads (AccessType
        // = ELTS_PER_LDG bf16, matching the softmax half's BYTES_PER_LDG) striding the
        // hidden dim -- coalesced and with enough loads in flight to hide latency at
        // only THREADS_PER_ROW lanes -- then multithread_reduce sums the partials.
        // (A narrower 8-wide vector regressed: more load instructions, not VGPR-bound.)
        // gate rows come from LDS (staged in the prologue) when cached, else global.
        // The host op requires a non-null gate_weight, so this is the only path.
        const DTYPE* gate_base   = use_lds_gate ? s_gate : shared_gate_weight;
        const DTYPE* hs_row      = shared_hidden_states + thread_row * shared_hidden_stride;
        // The host op guards (shared_hidden_size * dtype_size) % 64 == 0 and
        // BYTES_PER_LDG <= 64, so shared_hidden_size is an exact multiple of
        // ELTS_PER_LDG: the vectorized loads cover the whole row and no scalar tail
        // is needed.
        const int num_vecs       = shared_hidden_size / ELTS_PER_LDG;
        const AccessType* hs_vec = reinterpret_cast<const AccessType*>(hs_row);
#pragma unroll
        for(int s = 0; s < NUM_SHARED_EXPERTS; ++s)
        {
            const DTYPE* gw_row      = gate_base + s * shared_hidden_size;
            const AccessType* gw_vec = reinterpret_cast<const AccessType*>(gw_row);
            float thread_acc         = 0.0f;
            for(int vi = thread_group_idx; vi < num_vecs; vi += THREADS_PER_ROW)
            {
                AccessType hv = hs_vec[vi];
                AccessType gv = gw_vec[vi];
#pragma unroll
                for(int j = 0; j < ELTS_PER_LDG; ++j)
                {
                    thread_acc += static_cast<float>(hv[j]) * static_cast<float>(gv[j]);
                }
            }
            const float logit = multithread_reduce(
                thread_acc, [](float a, float b) { return a + b; }, THREADS_PER_ROW);

            if(thread_group_idx == 0)
            {
                float score = 0.0f;
                if constexpr(SCORING_FUNC == SharedExpertScoringFunc::SIGMOID)
                {
                    score = 1.0f / (1.0f + expf(-logit));
                }
                score *= shared_expert_scale;

                const int out_idx = output_stride * thread_row + k + s;
                output[out_idx]   = score;
                // host validates shared_expert_base >= 0, so always write the shared id.
                indices[indices_stride * thread_row + k + s] = shared_expert_base + s;
            }
        }
    }

    // First, do an in-thread max reduction to get the max value and its index.
    float thread_max      = row_chunk[0];
    int first_topk_expert = first_elt_read_by_thread;
#pragma unroll
    for(int ii = 1; ii < VPT; ++ii)
    {
        if(thread_max < row_chunk[ii])
        {
            thread_max        = row_chunk[ii];
            first_topk_expert = first_elt_read_by_thread + ii;
        }
    }

    // Now, we find the max within the thread group and distribute among the threads.
    auto arg_max = [](const kvp& a, const kvp& b) {
        if(a.value > b.value || (a.value == b.value && a.key < b.key))
        {
            return a;
        }
        return b;
    };
    kvp thread_kvp    = {first_topk_expert, thread_max};
    thread_kvp        = multithread_reduce(thread_kvp, arg_max, THREADS_PER_ROW);
    thread_max        = thread_kvp.value;
    first_topk_expert = thread_kvp.key;
    // A row with no finite logit (all NaN or -inf) would softmax to NaN. It
    // routes nowhere instead: k distinct ids at weight 0, as topk_gating weights
    // a dead row.
    const bool dead_row = thread_max == -INFINITY;

    // From this point, thread max in all the threads have the max within the row.
    // Next: select top-K and compute softmax only on them; if need_renorm=false, normalize by the
    // full row.
    int start_col                           = first_elt_read_by_thread;
    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    float renorm_value = 0.0f;
    for(int k_idx = 0; k_idx < k; ++k_idx)
    {
        float max_val;
        int expert;
        if(k_idx == 0)
        {
            max_val = thread_max;
            expert  = first_topk_expert;
        }
        else
        {
            // First, each thread does the local argmax: the max, then the first
            // column holding it. fmaxf (IEEE maxNum) skips a selected expert (NaN),
            // and a -inf one left still beats it.
            max_val = row_chunk[0];
#pragma unroll
            for(int ii = 1; ii < VPT; ++ii)
            {
                max_val = fmaxf(max_val, row_chunk[ii]);
            }
            expert = start_col;
#pragma unroll
            for(int ldg = LDG_PER_THREAD - 1, col = start_col + ldg * COLS_PER_GROUP_LDG;
                ldg >= 0;
                --ldg, col -= COLS_PER_GROUP_LDG)
            {
#pragma unroll
                for(int ii = ELTS_PER_LDG - 1; ii >= 0; --ii)
                {
                    if(row_chunk[ldg * ELTS_PER_LDG + ii] == max_val)
                    {
                        expert = col + ii;
                    }
                }
            }
            // Every expert of this thread is selected: bid below any expert left.
            if(max_val != max_val)
            {
                max_val = -INFINITY;
                expert  = INT_MAX;
            }

            // Now, we perform the argmax reduce.
            kvp thread_kvp = {expert, max_val};
            thread_kvp     = multithread_reduce(thread_kvp, arg_max, THREADS_PER_ROW);
            max_val        = thread_kvp.value;
            expert         = thread_kvp.key;
        }
        // Write the max for this k iteration to global memory.
        if(thread_group_idx == 0)
        {
            // Add a guard to ignore experts not included by this node
            const bool node_uses_expert   = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;

            // The lead thread from each sub-group will write out the final results to global
            // memory. (This will be a single) thread per row of the input/output matrices.
            const int output_idx  = output_stride * thread_row + k_idx;
            const int indices_idx = indices_stride * thread_row + k_idx;
            const int idx         = k * thread_row + k_idx;
            const float numer     = dead_row ? 0.f : expf(max_val - thread_max);
            output[output_idx]    = pad ? 0.f : numer;
            // Filtered-slot marker must sit OUTSIDE the valid id space
            // [0, NUM_EXPERTS + NUM_SHARED_EXPERTS): the shared ids occupy
            // [NUM_EXPERTS, NUM_EXPERTS + NUM_SHARED_EXPERTS), so plain NUM_EXPERTS would
            // alias shared expert 0. (This op passes finished=nullptr and the full
            // [0, num_experts) range, so no slot is filtered today; the marker is chosen
            // defensively for any future expert-parallel wiring.)
            indices[indices_idx] = pad                  ? -1
                                   : should_process_row ? (expert - start_expert)
                                                        : (NUM_EXPERTS + NUM_SHARED_EXPERTS);
            source_rows[idx]      = k_idx * num_rows + thread_row;

            // Accumulate renorm scalar
            renorm_value += numer;
        }

        // Finally, we clear the value in the thread with the current max
        {
            const int ldg_group_for_expert     = expert / COLS_PER_GROUP_LDG;
            const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;

            // Only the thread in the group which produced the max will reset the "winning" value to
            // NaN: below the -inf of an invalid expert, which must still be selectable.
            if(thread_group_idx == thread_to_clear_in_group)
            {
                const int offset_for_expert = expert % ELTS_PER_LDG;
                row_chunk[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = __builtin_nanf("");
            }
        }
    }

    if constexpr(need_renorm)
    {
        if(thread_group_idx == 0 && renorm_value != 0.f)
        {
            renorm_value = 1 / renorm_value;
            for(int k_idx = 0; k_idx < k; k_idx++)
            {
                int64_t const idx = output_stride * thread_row + k_idx;
                output[idx] *= renorm_value;
            }
        }
    }
    else
    {
        float thread_sum_rest = 0.f;
        // fmaxf: a selected expert (NaN) adds 0. A dead row holds only -inf and
        // NaN, so measuring from 0 instead of its -inf max adds 0 for each.
        const float sum_max = dead_row ? 0.f : thread_max;
#pragma unroll
        for(int ii = 0; ii < VPT; ++ii)
        {
            thread_sum_rest += expf(fmaxf(row_chunk[ii], -INFINITY) - sum_max);
        }
        float row_sum_rest = multithread_reduce(
            thread_sum_rest, [](float a, float b) { return a + b; }, THREADS_PER_ROW);

        if(thread_group_idx == 0)
        {
            const float Z = renorm_value + row_sum_rest;
            if(Z != 0.f)
            {
                const float scale = 1.f / Z;
                for(int k_idx = 0; k_idx < k; ++k_idx)
                {
                    const int out_idx = output_stride * thread_row + k_idx;
                    output[out_idx] *= scale;
                }
            }
        }
    }
}

template <typename DTYPE,
          int EXPERTS,
          int WARPS_PER_TB,
          int NUM_SHARED_EXPERTS = 0,
          SharedExpertScoringFunc SCORING_FUNC = SharedExpertScoringFunc::NONE>
void topkGatingSoftmaxFusedGateLauncherHelper(const DTYPE* input,
                                     const bool* finished,
                                     float* output,
                                     int* indices,
                                     int* source_row,
                                     const int num_rows,
                                     const int k,
                                     const int start_expert,
                                     const int end_expert,
                                     const int output_stride,
                                     const int indices_stride,
                                     const int input_stride,
                                     const bool need_renorm,
                                     hipStream_t stream,
                                     const int* num_valid_rows,
                                     const DTYPE* shared_hidden_states = nullptr,
                                     const DTYPE* shared_gate_weight   = nullptr,
                                     const int shared_hidden_size      = 0,
                                     const int shared_hidden_stride    = 0,
                                     const float shared_expert_scale   = 1.0f,
                                     const int shared_expert_base      = -1)
{
    static constexpr std::size_t MAX_BYTES_PER_LDG = EXPERTS < 512 ? 32 : 64;

    static constexpr int BYTES_PER_LDG = MIN(MAX_BYTES_PER_LDG, sizeof(DTYPE) * EXPERTS);
    using Constants                    = topk_detail::TopkConstants<DTYPE, EXPERTS, BYTES_PER_LDG>;
    AITER_CHECK(EXPERTS / (Constants::ELTS_PER_LDG * WARP_SIZE) <= 1, "EXPERTS:", EXPERTS, " not supported");
    static constexpr int VPT           = Constants::VPT;
    int ROWS_PER_WARP   = get_warp_size_func() / Constants::THREADS_PER_ROW;
    int num_warps                = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    int num_blocks               = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

    dim3 block_dim(WARP_SIZE, WARPS_PER_TB);
    if(need_renorm)
    {
        topkGatingSoftmaxFusedGate<DTYPE, VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, true, NUM_SHARED_EXPERTS, SCORING_FUNC>
            <<<num_blocks, block_dim, 0, stream>>>(input,
                                                   finished,
                                                   output,
                                                   num_rows,
                                                   indices,
                                                   source_row,
                                                   k,
                                                   start_expert,
                                                   end_expert,
                                                   output_stride,
                                                   indices_stride,
                                                   input_stride,
                                                   num_valid_rows,
                                                   shared_hidden_states,
                                                   shared_gate_weight,
                                                   shared_hidden_size,
                                                   shared_hidden_stride,
                                                   shared_expert_scale,
                                                   shared_expert_base);
    }
    else
    {
        topkGatingSoftmaxFusedGate<DTYPE, VPT, EXPERTS, WARPS_PER_TB, BYTES_PER_LDG, false, NUM_SHARED_EXPERTS, SCORING_FUNC>
            <<<num_blocks, block_dim, 0, stream>>>(input,
                                                   finished,
                                                   output,
                                                   num_rows,
                                                   indices,
                                                   source_row,
                                                   k,
                                                   start_expert,
                                                   end_expert,
                                                   output_stride,
                                                   indices_stride,
                                                   input_stride,
                                                   num_valid_rows,
                                                   shared_hidden_states,
                                                   shared_gate_weight,
                                                   shared_hidden_size,
                                                   shared_hidden_stride,
                                                   shared_expert_scale,
                                                   shared_expert_base);
    }
}

#define LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, NUM_SHARED, SCORING)          \
    topkGatingSoftmaxFusedGateLauncherHelper<DTYPE, NUM_EXPERTS, WARPS_PER_TB, NUM_SHARED, SCORING>(\
                                                                      gating_output,        \
                                                                      nullptr,              \
                                                                      topk_weights,         \
                                                                      topk_indicies,        \
                                                                      token_expert_indices, \
                                                                      num_tokens,           \
                                                                      topk,                 \
                                                                      0,                    \
                                                                      num_experts,          \
                                                                      topk_weights_stride,  \
                                                                      topk_id_stride,       \
                                                                      gating_token_stride,  \
                                                                      need_renorm,          \
                                                                      stream,               \
                                                                      num_valid_rows,       \
                                                                      shared_hidden_states, \
                                                                      shared_gate_weight,   \
                                                                      shared_hidden_size,   \
                                                                      shared_hidden_stride, \
                                                                      shared_expert_scale,  \
                                                                      shared_expert_base);

// Helper macro that dispatches based on num_shared_experts and scoring function
#define LAUNCH_SOFTMAX_FUSED(NUM_EXPERTS, WARPS_PER_TB)                                           \
    do {                                                                                    \
        if(num_shared_experts == 0) {                                                       \
            LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 0,                       \
                                      SharedExpertScoringFunc::NONE);                       \
        } else if(scoring_func_enum == SharedExpertScoringFunc::SIGMOID) {                  \
            switch(num_shared_experts) {                                                    \
            case 1: LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 1,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 2: LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 2,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 4: LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 4,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            case 8: LAUNCH_SOFTMAX_FUSED_WITH_SHARED(NUM_EXPERTS, WARPS_PER_TB, 8,               \
                                              SharedExpertScoringFunc::SIGMOID); break;     \
            default:                                                                        \
                AITER_CHECK(false, "Unsupported num_shared_experts: " +                    \
                            std::to_string(num_shared_experts) +                            \
                            ". Supported values: 1, 2, 4, 8");                              \
            }                                                                               \
        } else {                                                                            \
            AITER_CHECK(false, "Unsupported scoring function");                             \
        }                                                                                   \
    } while(0)

template <typename DTYPE>
void topkGatingSoftmaxFusedGateKernelLauncher(const DTYPE* gating_output,
                                     float* topk_weights,
                                     int* topk_indicies,
                                     int* token_expert_indices,
                                     const int num_tokens,
                                     const int num_experts,
                                     const int num_shared_experts,
                                     const std::string& shared_experts_scoring_func,
                                     const int topk,
                                     const int topk_weights_stride,
                                     const int topk_id_stride,
                                     const int gating_token_stride,
                                     const bool need_renorm,
                                     hipStream_t stream,
                                     const int* num_valid_rows,
                                     const DTYPE* shared_hidden_states = nullptr,
                                     const DTYPE* shared_gate_weight   = nullptr,
                                     const int shared_hidden_size      = 0,
                                     const int shared_hidden_stride    = 0,
                                     const float shared_expert_scale   = 1.0f,
                                     const int shared_expert_base      = -1)
{
    // Convert string to enum for template dispatch
    SharedExpertScoringFunc scoring_func_enum = SharedExpertScoringFunc::NONE;
    if(num_shared_experts > 0 && !shared_experts_scoring_func.empty())
    {
        if(shared_experts_scoring_func == "sigmoid")
        {
            scoring_func_enum = SharedExpertScoringFunc::SIGMOID;
        }
        else
        {
            AITER_CHECK(false, "Unsupported shared expert scoring function: " + shared_experts_scoring_func);
        }
    }

    // Note: num_experts here is the routing experts count (passed from wrapper)
    // Shared experts are processed within the same kernel using template params
    static constexpr int WARPS_PER_TB = 8;
    switch(num_experts)
    {
    case 1: LAUNCH_SOFTMAX_FUSED(1, WARPS_PER_TB); break;
    case 2: LAUNCH_SOFTMAX_FUSED(2, WARPS_PER_TB); break;
    case 4: LAUNCH_SOFTMAX_FUSED(4, WARPS_PER_TB); break;
    case 8: LAUNCH_SOFTMAX_FUSED(8, WARPS_PER_TB); break;
    case 16: LAUNCH_SOFTMAX_FUSED(16, WARPS_PER_TB); break;
    case 32: LAUNCH_SOFTMAX_FUSED(32, WARPS_PER_TB); break;
    case 64: LAUNCH_SOFTMAX_FUSED(64, WARPS_PER_TB); break;
    case 128: LAUNCH_SOFTMAX_FUSED(128, WARPS_PER_TB); break;
    case 256: LAUNCH_SOFTMAX_FUSED(256, WARPS_PER_TB); break;
    case 512: LAUNCH_SOFTMAX_FUSED(512, 2); break;
    default:
        // Only the power-of-2 expert counts with a template specialization above
        // (<= 512) are supported. The non-power-of-2 fallback would run a serial
        // per-thread gate GEMV slower than the unfused path, so reject it rather
        // than ship a pessimized kernel.
        AITER_CHECK(false,
                    "topk_softmax_fused_shared_gate supports only power-of-2 "
                    "num_experts up to 512");
    }
}


} // namespace moe
} // namespace vllm

namespace aiter {

void topk_softmax(const aiter_tensor_t& topk_weights,         // [num_tokens, topk + num_shared_experts]
                  const aiter_tensor_t& topk_indices,         // [num_tokens, topk]
                  const aiter_tensor_t& token_expert_indices, // [num_tokens, topk]
                  const aiter_tensor_t& gating_output,        // [num_tokens, num_experts + num_shared_experts]
                  const aiter_tensor_t& softmax_workspace,    // [num_tokens * num_routing_experts] fp32, python-allocated
                  bool need_renorm,
                  int num_shared_experts,
                  const std::string& shared_expert_scoring_func,
                  std::optional<aiter_tensor_t> num_valid_rows)
{
    const int num_experts_total   = gating_output.size(-1);
    const int num_tokens          = gating_output.numel() / num_experts_total;
    const int topk                = topk_indices.size(-1);  // Use indices size for topk
    const int topk_weights_stride = topk_weights.stride(0);
    const int topk_id_stride      = topk_indices.stride(0);
    const int gating_token_stride = gating_output.stride(0);

    // Determine number of routing experts (experts for topk selection)
    const int num_routing_experts = num_shared_experts > 0 ? num_experts_total - num_shared_experts : num_experts_total;

    // The index buffers are written through `reinterpret_cast<int*>` below, so a
    // 64-bit tensor would get only the low half of every slot filled and the rest
    // left holding whatever the allocation happened to contain -- silently, with
    // a plausible-looking tensor on return. Match the checks topk_gating already
    // performs for the same arguments.
    AITER_CHECK(topk_weights.dtype() == AITER_DTYPE_fp32,
                "topk_weights must be float32");
    AITER_CHECK(topk_indices.dtype() == AITER_DTYPE_i32,
                "topk_indices must be int32");
    AITER_CHECK(token_expert_indices.dtype() == AITER_DTYPE_i32,
                "token_expert_indices must be int32");

    // Validate shared expert scoring function
    if(num_shared_experts > 0 && !shared_expert_scoring_func.empty())
    {
        AITER_CHECK(shared_expert_scoring_func == "sigmoid",
                   "Only 'sigmoid' scoring function is supported for shared experts, got: " +
                   shared_expert_scoring_func);
    }

    // Workspace (softmax_workspace) is sized/allocated on the Python side; only the
    // non-power-of-2 / >256-expert path actually reads it.
    HipDeviceGuard device_guard(gating_output.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    // Process routing experts with softmax + topk, and shared experts with sigmoid in one kernel
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "topk_softmax", [&] {
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;
        vllm::moe::topkGatingSoftmaxKernelLauncher(
            reinterpret_cast<input_dtype*>(gating_output.data_ptr()),
            reinterpret_cast<float*>(topk_weights.data_ptr()),
            reinterpret_cast<int*>(topk_indices.data_ptr()),
            reinterpret_cast<int*>(token_expert_indices.data_ptr()),
            reinterpret_cast<float*>(softmax_workspace.data_ptr()),
            num_tokens,
            num_routing_experts,  // Only routing experts for softmax
            num_shared_experts,   // Number of shared experts to process with sigmoid
            shared_expert_scoring_func,
            topk,
            topk_weights_stride,
            topk_id_stride,
            gating_token_stride,
            need_renorm,
            stream,
            num_valid_rows_ptr(num_valid_rows));
    });
}

// Only topk in {2, 4, 5} is handled here. Other topk values are summed on the
// Python side via torch.sum (see aiter/ops/moe_op.py::moe_sum), so the C side
// stays torch-free.
void topk_softmax_fused_shared_gate(
    const aiter_tensor_t& topk_weights,          // [num_tokens, topk + num_shared_experts]
    const aiter_tensor_t& topk_indices,          // [num_tokens, topk + num_shared_experts]
    const aiter_tensor_t& token_expert_indices,  // [num_tokens, topk]  (written stride = topk)
    const aiter_tensor_t& gating_output,         // [num_tokens, num_experts]  routed only
    bool need_renorm,
    int num_shared_experts,
    const std::string& shared_expert_scoring_func,
    const aiter_tensor_t& hidden_states,         // [num_tokens, hidden]
    const aiter_tensor_t& gate_weight,           // [num_shared_experts, hidden]
    float shared_expert_scale,
    int shared_expert_base,
    std::optional<aiter_tensor_t> num_valid_rows)
{
    // Surface AITER_CHECK failures as a Python RuntimeError (pybind path) instead of
    // aborting the process, so callers get a catchable error on bad input.
    aiter_detail::g_aiter_can_throw = true;

    // Option A ("fuse-gate") SEPARATE OP: always fuse-gate. The shared logit is computed
    // in-kernel via a gate GEMV, gating_output holds ONLY routed experts, and topk_indices
    // is wide enough for the appended shared columns. Physically duplicated from
    // topk_softmax so base (non-fuse-gate) callers carry no shared-gate LDS penalty.
    const int num_experts_total   = gating_output.size(-1);
    const int num_tokens          = gating_output.numel() / num_experts_total;
    const int topk                = topk_indices.size(-1) - num_shared_experts;
    const int topk_weights_stride = topk_weights.stride(0);
    const int topk_id_stride      = topk_indices.stride(0);
    const int gating_token_stride = gating_output.stride(0);

    // Determine number of routing experts (experts for topk selection). In fuse-gate mode
    // the shared columns are NOT part of gating_output, so no subtraction.
    const int num_routing_experts = num_experts_total;

    // The index buffers are written through `reinterpret_cast<int*>` below, so a
    // 64-bit tensor would get only the low half of every slot filled and the rest
    // left holding whatever the allocation happened to contain -- silently, with
    // a plausible-looking tensor on return. Match the checks topk_gating already
    // performs for the same arguments.
    AITER_CHECK(topk_weights.dtype() == AITER_DTYPE_fp32,
                "topk_weights must be float32");
    AITER_CHECK(topk_indices.dtype() == AITER_DTYPE_i32,
                "topk_indices must be int32");
    AITER_CHECK(token_expert_indices.dtype() == AITER_DTYPE_i32,
                "token_expert_indices must be int32");

    // Scoring is mandatory for this op: an empty scoring_func silently resolves to
    // NONE and writes no shared weights/ids, leaving the output uninitialized with
    // no error. Require both a shared expert and the sigmoid scorer unconditionally.
    AITER_CHECK(num_shared_experts > 0,
                "fuse-gate op requires num_shared_experts > 0");
    AITER_CHECK(shared_expert_scoring_func == "sigmoid",
                "fuse-gate op requires shared_expert_scoring_func == 'sigmoid', got: " +
                shared_expert_scoring_func);

    // Fuse-gate (Option A): the GEMV pointers are reinterpret_cast to the gating dtype,
    // so hidden_states / gate_weight must share that dtype, and the indices/weights
    // buffers must be wide enough for the appended shared columns.
    AITER_CHECK(hidden_states.dtype() == gating_output.dtype(),
                "hidden_states dtype must match gating_output dtype");
    AITER_CHECK(gate_weight.dtype() == gating_output.dtype(),
                "gate_weight dtype must match gating_output dtype");
    // The GEMV issues vectorized loads along the hidden dim, so each row must be
    // contiguous (a transposed/strided view would silently read wrong data).
    AITER_CHECK(hidden_states.is_contiguous(),
                "fuse-gate hidden_states must be contiguous");
    AITER_CHECK(gate_weight.is_contiguous(),
                "fuse-gate gate_weight must be contiguous");
    AITER_CHECK(gate_weight.size(0) == num_shared_experts,
                "gate_weight.size(0) must equal num_shared_experts");
    // The GEMV reinterpret_casts each hidden_states / gate_weight row to a
    // BYTES_PER_LDG-wide vector (<= 64B), so a row is aligned only when its byte
    // offset is a multiple of that width; otherwise every row after the first is
    // misaligned (UB). Require the row byte stride divisible by 64 (the max
    // BYTES_PER_LDG), which is conservative for every specialization.
    AITER_CHECK((hidden_states.stride(0) * hidden_states.element_size()) % 64 == 0,
                "fuse-gate hidden_states row stride must be 64B-aligned "
                "(hidden * dtype_size divisible by 64)");
    AITER_CHECK((gate_weight.size(-1) * gate_weight.element_size()) % 64 == 0,
                "fuse-gate gate_weight row width must be 64B-aligned "
                "(hidden * dtype_size divisible by 64)");
    // topk is derived as topk_indices.size(-1) - num_shared_experts, so require the
    // buffer to leave at least one routed slot (catches a too-narrow output).
    AITER_CHECK(topk_indices.size(-1) > num_shared_experts,
                "fuse-gate topk_indices width must exceed num_shared_experts");
    AITER_CHECK(shared_expert_base >= 0,
                "fuse-gate requires shared_expert_base >= 0");

    // An empty batch would make the launcher compute num_blocks == 0 and fail the grid
    // launch. The output tensors are already zero-width in M, so treat M == 0 as a
    // no-op after the input validation above.
    if(num_tokens == 0)
        return;

    HipDeviceGuard device_guard(gating_output.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    // Process routing experts with softmax + topk, and shared experts with sigmoid in one kernel
    VLLM_DISPATCH_FLOATING_TYPES_rmTorch(gating_output.dtype(), "topk_softmax_fused_shared_gate", [&] {
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;
        const input_dtype* shared_hidden_ptr =
            reinterpret_cast<input_dtype*>(hidden_states.data_ptr());
        const input_dtype* shared_gate_ptr =
            reinterpret_cast<input_dtype*>(gate_weight.data_ptr());
        // gate_weight is [num_shared_experts, hidden]; hidden_states is [num_tokens, hidden].
        const int shared_hidden_size   = gate_weight.size(-1);
        const int shared_hidden_stride = hidden_states.stride(0);
        vllm::moe::topkGatingSoftmaxFusedGateKernelLauncher(
            reinterpret_cast<input_dtype*>(gating_output.data_ptr()),
            reinterpret_cast<float*>(topk_weights.data_ptr()),
            reinterpret_cast<int*>(topk_indices.data_ptr()),
            reinterpret_cast<int*>(token_expert_indices.data_ptr()),
            num_tokens,
            num_routing_experts,  // Only routing experts for softmax
            num_shared_experts,   // Number of shared experts to process with sigmoid
            shared_expert_scoring_func,
            topk,
            topk_weights_stride,
            topk_id_stride,
            gating_token_stride,
            need_renorm,
            stream,
            num_valid_rows_ptr(num_valid_rows),
            shared_hidden_ptr,
            shared_gate_ptr,
            shared_hidden_size,
            shared_hidden_stride,
            shared_expert_scale,
            shared_expert_base);
    });
}

void moe_sum(const aiter_tensor_t& input,  // [num_tokens, topk, hidden_size]
             const aiter_tensor_t& output) // [num_tokens, hidden_size]
{
    const int hidden_size = input.size(-1);
    const int num_tokens  = output.numel() / hidden_size;
    const int topk        = input.size(1);

    dim3 grid(num_tokens);
    dim3 block(std::min(hidden_size, 1024));

    HipDeviceGuard device_guard(output.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    switch(topk)
    {
    case 2:
        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<scalar_t*>(output.data_ptr()),
                reinterpret_cast<scalar_t*>(input.data_ptr()),
                hidden_size);
        });
        break;

    case 4:
        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<scalar_t*>(output.data_ptr()),
                reinterpret_cast<scalar_t*>(input.data_ptr()),
                hidden_size);
        });
        break;

    case 5:
        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "moe_sum_kernel", [&] {
            vllm::moe::moe_sum_kernel<scalar_t, 5><<<grid, block, 0, stream>>>(
                reinterpret_cast<scalar_t*>(output.data_ptr()),
                reinterpret_cast<scalar_t*>(input.data_ptr()),
                hidden_size);
        });
        break;
    default:
        AITER_CHECK(false,
                    "moe_sum: topk=",
                    topk,
                    " must be handled on the Python side (torch.sum fallback).");
        break;
    }
}

} // namespace aiter
