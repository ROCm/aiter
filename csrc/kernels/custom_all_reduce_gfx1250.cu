/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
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
 *
 * Host-side dispatch for gfx1250 (MI450) custom allreduce.
 * Pointer-based API — hipIpc is not available on gfx1250.
 */
#include "custom_all_reduce_gfx1250.cuh"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include <algorithm>
#include <cstring>
#include <limits>

using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

namespace aiter {

// ---- init / dispose / meta_size ----

fptr_t init_custom_ar(int64_t meta_ptr,
                      int64_t rank_data_ptr,
                      int64_t rank_data_sz,
                      const std::vector<int64_t>& all_meta_ptrs,
                      int64_t rank,
                      bool fully_connected)
{
    int world_size = all_meta_ptrs.size();
    aiter::check_ngpus(world_size);
    if(rank < 0 || rank >= world_size)
        throw std::invalid_argument("invalid rank passed in");

    return (fptr_t) new aiter::CustomAllreduce(reinterpret_cast<aiter::Signal*>(meta_ptr),
                                               (void*)rank_data_ptr,
                                               rank_data_sz,
                                               all_meta_ptrs,
                                               rank,
                                               fully_connected);
}

// IPC transport init (ROCm >= 7.15): peer meta buffers are shared via hipIpc
// handles+offsets (like the old-arch path) instead of VMM-exported fds. The
// gfx1250 kernel is unchanged.
fptr_t init_custom_ar_ipc(int64_t meta_ptr,
                          int64_t rank_data_ptr,
                          int64_t rank_data_sz,
                          const std::vector<int64_t>& ipc_handle_ptrs,
                          const std::vector<int64_t>& offsets,
                          int64_t rank,
                          bool fully_connected)
{
    int world_size = offsets.size();
    aiter::check_ngpus(world_size);
    if(world_size != (int)ipc_handle_ptrs.size())
        throw std::invalid_argument("handles length should equal to offsets length");
    if(rank < 0 || rank >= world_size)
        throw std::invalid_argument("invalid rank passed in");

    hipIpcMemHandle_t ipc_handles[aiter::kMaxNgpus];
    for(int i = 0; i < world_size; i++)
    {
        std::memcpy(&ipc_handles[i], (void*)ipc_handle_ptrs[i], sizeof(hipIpcMemHandle_t));
    }
    return (fptr_t) new aiter::CustomAllreduce(reinterpret_cast<aiter::Signal*>(meta_ptr),
                                               (void*)rank_data_ptr,
                                               rank_data_sz,
                                               ipc_handles,
                                               offsets,
                                               rank,
                                               fully_connected);
}

void dispose(fptr_t _fa)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    delete fa;
}

// Shared meta buffer = Signal struct + LL staging scratch appended after it,
// then the fused AR + RMSNorm shard. The LL fast path derives each peer's
// scratch base as (peer meta) + kLLScratchOffset, reusing the existing
// cross-rank meta exchange. The whole region is zero-initialized by the
// caller (which also resets the LL flags). Takes world_size because the
// scratch is sized by it.
// Reserving kLLMaxRanks slots unconditionally made TP=2 pay for eight ranks'
// worth. Groups above kLLMaxRanks are allgather-only and never route to LL, so
// they get no scratch (it would be 1 GiB per rank at 64).
int64_t meta_size(int64_t world_size)
{
    aiter::check_ngpus((int)world_size);
    size_t ll_bytes = world_size <= aiter::kLLMaxRanks
                          ? aiter::llScratchBytes((int)world_size) + aiter::kArRmsShardBytes
                          : 0;
    return (int64_t)(aiter::kLLScratchOffset + ll_bytes);
}

// The largest all-reduce the meta-buffer kernels take at this world size: the
// LL one-shot, up to kLLArMaxBytes. Larger ones take the naive kernels; the
// two-shot is the Lamport one (allreduce_lamport). The Python default cutoff
// for plain all-reduce stays at or below it.
int64_t ll_ar_max_bytes(int64_t world_size)
{
    aiter::check_ngpus((int)world_size);
    if(world_size > aiter::kLLMaxRanks)
        return 0;
    return (int64_t)aiter::kLLArMaxBytes;
}

// ---- Internal dispatch helper ----

static void _all_reduce(fptr_t _fa, void* inp, void* out,
                        int64_t numel, AiterDtype dtype,
                        bool use_new)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        fa->allreduce<opus::fp32_t>(stream,
                             reinterpret_cast<opus::fp32_t*>(inp),
                             reinterpret_cast<opus::fp32_t*>(out),
                             numel, use_new);
        break;
    }
    case AITER_DTYPE_fp16: {
        fa->allreduce<opus::fp16_t>(stream,
                                reinterpret_cast<opus::fp16_t*>(inp),
                                reinterpret_cast<opus::fp16_t*>(out),
                                numel, use_new);
        break;
    }
    case AITER_DTYPE_bf16: {
        fa->allreduce<opus::bf16_t>(stream,
                                      reinterpret_cast<opus::bf16_t*>(inp),
                                      reinterpret_cast<opus::bf16_t*>(out),
                                      numel, use_new);
        break;
    }
    default:
        throw std::runtime_error("gfx1250 custom allreduce only supports float32, float16 and bfloat16");
    }
}

// ---- reduce_scatter dispatch ----

static void _reduce_scatter(fptr_t _fa, void* inp, void* out,
                            int m, int n, int k,
                            aiter::ReduceScatterSplitDim split_dim,
                            AiterDtype dtype)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        fa->dispatchReduceScatter<opus::fp32_t>(stream,
                                     reinterpret_cast<opus::fp32_t*>(inp),
                                     reinterpret_cast<opus::fp32_t*>(out),
                                     m, n, k, split_dim);
        break;
    }
    case AITER_DTYPE_fp16: {
        fa->dispatchReduceScatter<opus::fp16_t>(stream,
                                    reinterpret_cast<opus::fp16_t*>(inp),
                                    reinterpret_cast<opus::fp16_t*>(out),
                                    m, n, k, split_dim);
        break;
    }
    case AITER_DTYPE_bf16: {
        fa->dispatchReduceScatter<opus::bf16_t>(stream,
                                              reinterpret_cast<opus::bf16_t*>(inp),
                                              reinterpret_cast<opus::bf16_t*>(out),
                                              m, n, k, split_dim);
        break;
    }
    default:
        throw std::runtime_error("gfx1250 reduce_scatter only supports float32, float16 and bfloat16");
    }
}

void reduce_scatter(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& out,
                    int64_t m, int64_t n, int64_t k,
                    int64_t split_dim,
                    int64_t reg_ptr, int64_t reg_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype         = inp.dtype();
    int64_t data_bytes = inp.numel() * inp.element_size();
    auto sd            = static_cast<aiter::ReduceScatterSplitDim>(split_dim);

    if(reg_ptr != 0)
    {
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_ptr, inp.data_ptr(), data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        _reduce_scatter(_fa, (void*)reg_ptr, out.data_ptr(),
                        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                        sd, dtype);
    }
    else
    {
        _reduce_scatter(_fa, inp.data_ptr(), out.data_ptr(),
                        static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                        sd, dtype);
    }
}

// ---- Buffer registration (pointer-based) ----

void register_input_buffer(fptr_t _fa,
                           int64_t self_ptr,
                           const std::vector<int64_t>& all_ptrs)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    fa->register_input_buffer(all_ptrs, (void*)self_ptr);
}

void register_output_buffer(fptr_t _fa,
                            int64_t self_ptr,
                            const std::vector<int64_t>& all_ptrs)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    fa->register_output_buffer(all_ptrs, (void*)self_ptr);
}

// ---- Buffer registration (IPC handle-based, ROCm >= 7.15) ----

void register_input_buffer_ipc(fptr_t _fa,
                               int64_t self_ptr,
                               const std::vector<int64_t>& ipc_handle_ptrs,
                               const std::vector<int64_t>& offsets)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int world_size = ipc_handle_ptrs.size();
    std::vector<hipIpcMemHandle_t> ipc_handles(world_size);
    for(int i = 0; i < world_size; i++)
    {
        std::memcpy(&ipc_handles[i], (void*)ipc_handle_ptrs[i], sizeof(hipIpcMemHandle_t));
    }
    fa->register_input_buffer(ipc_handles.data(), offsets.data(), (void*)self_ptr);
}

void register_output_buffer_ipc(fptr_t _fa,
                                int64_t self_ptr,
                                const std::vector<int64_t>& ipc_handle_ptrs,
                                const std::vector<int64_t>& offsets)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int world_size = ipc_handle_ptrs.size();
    std::vector<hipIpcMemHandle_t> ipc_handles(world_size);
    for(int i = 0; i < world_size; i++)
    {
        std::memcpy(&ipc_handles[i], (void*)ipc_handle_ptrs[i], sizeof(hipIpcMemHandle_t));
    }
    fa->register_output_buffer(ipc_handles.data(), offsets.data(), (void*)self_ptr);
}

int64_t get_graph_buffer_count(fptr_t _fa)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    return (int64_t)(fa->graph_unreg_input_buffers_.size() +
                     fa->graph_unreg_output_buffers_.size());
}

void get_graph_buffer_ptrs(fptr_t _fa, int64_t ptrs_out)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    auto ptrs = fa->get_graph_buffer_ptrs();
    std::memcpy((void*)ptrs_out, ptrs.data(), ptrs.size() * sizeof(int64_t));
}

void register_graph_buffers(fptr_t _fa,
                            const std::vector<int64_t>& ptrs_per_rank)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int world_size = fa->world_size_;
    int total_buffers = fa->graph_unreg_input_buffers_.size() +
                        fa->graph_unreg_output_buffers_.size();
    // ptrs_per_rank is a flat list: [rank0_buf0, rank0_buf1, ..., rank1_buf0, ...]
    std::vector<const int64_t*> per_rank(world_size);
    for(int i = 0; i < world_size; i++)
        per_rank[i] = &ptrs_per_rank[i * total_buffers];
    fa->register_graph_buffers(per_rank.data());
}

// ---- Graph buffer registration (IPC handle-based, ROCm >= 7.15) ----
// Same signatures as the old-arch ops, so IPCBufferPool.flush_graph_buffers
// drives both.

void get_graph_buffer_ipc_meta(fptr_t _fa, int64_t handle_out, int64_t offset_out)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    auto [handle_bytes, offsets] = fa->get_graph_buffer_ipc_meta();
    std::memcpy((void*)handle_out, handle_bytes.data(), handle_bytes.size());
    std::memcpy((void*)offset_out, offsets.data(), offsets.size() * sizeof(int64_t));
}

void register_graph_buffers_ipc(fptr_t _fa,
                                const std::vector<int64_t>& handle_ptrs,
                                const std::vector<int64_t>& offset_ptrs)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int world_size = handle_ptrs.size();
    std::vector<const void*> handles(world_size);
    std::vector<const int64_t*> offsets(world_size);
    for(int i = 0; i < world_size; i++)
    {
        handles[i] = (const void*)handle_ptrs[i];
        offsets[i] = (const int64_t*)offset_ptrs[i];
    }
    fa->register_graph_buffers(handles.data(), offsets.data());
}

// ---- Allgather dispatch helpers ----

static void _all_gather(fptr_t _fa, void* inp, void* out,
                        int64_t numel, AiterDtype dtype,
                        int64_t last_dim_size, int64_t gather_dim)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);

    // numel stays int64_t down to the launchers. Each checks the int32 index
    // range of its own kernel (per element for allgather_scalar, per 16-byte
    // pack for the others; see allgather_packs) before narrowing. Needed
    // because all_gather_reg and custom_all_gather never consult
    // should_custom_ag.

#define AG_DISPATCH_DIM0(T)                                         \
    do {                                                            \
        auto d = 16 / sizeof(T);                                    \
        if(numel % d != 0)                                          \
            fa->allgather_scalar<T>(stream,                         \
                  reinterpret_cast<T*>(inp),                        \
                  reinterpret_cast<T*>(out), numel);                \
        else if(numel % (d * 256 * 4) != 0)                         \
            fa->allgather_vec<T>(stream,                            \
                  reinterpret_cast<T*>(inp),                        \
                  reinterpret_cast<T*>(out), numel);                \
        else                                                        \
            fa->allgather_naive<T>(stream,                          \
                  reinterpret_cast<T*>(inp),                        \
                  reinterpret_cast<T*>(out), numel);                \
    } while(0);                                                     \
    break

#define AG_DISPATCH_LASTDIM(T)                             \
    fa->allgather_lastdim<T>(stream,                       \
                  reinterpret_cast<T*>(inp),                \
                  reinterpret_cast<T*>(out),                \
                  numel, last_dim_size);                    \
    break

    switch(dtype)
    {
    case AITER_DTYPE_fp16:
        if(gather_dim != 0) { AG_DISPATCH_LASTDIM(opus::fp16_t); }
        else                { AG_DISPATCH_DIM0(opus::fp16_t); }
    case AITER_DTYPE_bf16:
        if(gather_dim != 0) { AG_DISPATCH_LASTDIM(opus::bf16_t); }
        else                { AG_DISPATCH_DIM0(opus::bf16_t); }
    case AITER_DTYPE_fp32:
        if(gather_dim != 0) { AG_DISPATCH_LASTDIM(opus::fp32_t); }
        else                { AG_DISPATCH_DIM0(opus::fp32_t); }
    default:
        throw std::runtime_error("gfx1250 allgather only supports fp32, fp16 and bf16");
    }
#undef AG_DISPATCH_DIM0
#undef AG_DISPATCH_LASTDIM
}

// ---- P2P bandwidth test dispatch ----

static void _p2p_bw_test(fptr_t _fa, void* inp, void* out,
                          int64_t numel, AiterDtype dtype,
                          int unroll, int threads, int blocks)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);

#define BW_DISPATCH(T, U)                                     \
    fa->p2p_bw_test<T, U>(stream,                             \
        reinterpret_cast<T*>(inp),                             \
        reinterpret_cast<T*>(out), numel, threads, blocks);    \
    return

#define BW_UNROLL(T)                           \
    switch(unroll) {                           \
    case 2: BW_DISPATCH(T, 2);                 \
    case 4: BW_DISPATCH(T, 4);                 \
    case 8: BW_DISPATCH(T, 8);                 \
    default: throw std::runtime_error(         \
        "p2p_bw_test: unroll must be 2, 4 or 8"); \
    }

    switch(dtype)
    {
    case AITER_DTYPE_fp16: BW_UNROLL(opus::fp16_t);
    case AITER_DTYPE_bf16: BW_UNROLL(opus::bf16_t);
    case AITER_DTYPE_fp32: BW_UNROLL(opus::fp32_t);
    default:
        throw std::runtime_error("p2p_bw_test only supports fp32, fp16, bf16");
    }
#undef BW_DISPATCH
#undef BW_UNROLL
}

void p2p_bw_test(fptr_t _fa,
                  const aiter_tensor_t& inp,
                  const aiter_tensor_t& out,
                  int64_t unroll,
                  int64_t threads,
                  int64_t blocks,
                  int64_t reg_inp_ptr,
                  int64_t reg_inp_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int64_t numel  = inp.numel();
    int64_t data_bytes = numel * inp.element_size();

    void* actual_inp = inp.data_ptr();
    void* actual_out = out.data_ptr();

    if(reg_inp_ptr != 0)
    {
        if(data_bytes > reg_inp_bytes)
            throw std::runtime_error("registered buffer is too small");
        HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        actual_inp = (void*)reg_inp_ptr;
    }

    _p2p_bw_test(_fa, actual_inp, actual_out, numel, dtype,
                  unroll, threads, blocks);
}

// ---- Public collective APIs ----

void all_gather(fptr_t _fa,
                const aiter_tensor_t& inp,
                const aiter_tensor_t& out,
                int64_t dim,
                int64_t reg_inp_ptr,
                int64_t reg_inp_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int64_t numel  = inp.numel();
    int64_t data_bytes = numel * inp.element_size();
    int64_t last_dim_size = inp.size(-1);

    void* actual_inp = inp.data_ptr();
    void* actual_out = out.data_ptr();

    // the LL kernel reads the input in place: no registered copy, unless the
    // gather would overwrite the input before publishing it
    auto fa                = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    const size_t row_bytes = dim != 0 ? last_dim_size * inp.element_size() : data_bytes;
    if(fa->use_ll_ag(data_bytes, row_bytes))
    {
        if(!fa->ll_ag_reads_in_place(actual_inp, actual_out, data_bytes, row_bytes))
        {
            if(reg_inp_ptr == 0 || data_bytes > reg_inp_bytes)
                throw std::runtime_error(
                    "gfx1250 LL all-gather: the output overlaps a registered input");
            HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                    hipMemcpyDeviceToDevice, stream));
            actual_inp = (void*)reg_inp_ptr;
        }
        fa->allgather_ll<uint8_t>(stream,
                                  reinterpret_cast<const uint8_t*>(actual_inp),
                                  reinterpret_cast<uint8_t*>(actual_out),
                                  data_bytes,
                                  row_bytes);
        return;
    }

    if(reg_inp_ptr != 0)
    {
        if(data_bytes > reg_inp_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        actual_inp = (void*)reg_inp_ptr;
    }

    _all_gather(_fa, actual_inp, actual_out, numel, dtype, last_dim_size, dim);
}

void all_reduce(fptr_t _fa,
                const aiter_tensor_t& inp,
                const aiter_tensor_t& out,
                bool use_new, bool open_fp8_quant,
                int64_t reg_inp_ptr, int64_t reg_inp_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int64_t numel  = inp.numel();
    int64_t data_bytes = numel * inp.element_size();

    void* actual_inp = inp.data_ptr();
    void* actual_out = out.data_ptr();

    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(reg_inp_ptr != 0 && !fa->ar_reads_in_place(data_bytes))
    {
        if(data_bytes > reg_inp_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        actual_inp = (void*)reg_inp_ptr;
    }

    _all_reduce(_fa, actual_inp, actual_out, numel, dtype, use_new);
}

// ---- Fused allreduce + RMSNorm ----

static void _validate_fused_allreduce_rmsnorm(const aiter_tensor_t& inp,
                                              const aiter_tensor_t& res_inp,
                                              const aiter_tensor_t& res_out,
                                              const aiter_tensor_t& w)
{
    if(inp.dim() == 0 || res_inp.dim() == 0 || res_out.dim() == 0 ||
       w.numel() == 0)
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires non-empty input and weight");
    const size_t hidden = w.numel();
    if(inp.numel() % hidden != 0 || inp.size(-1) != (int64_t)hidden ||
       res_inp.numel() != inp.numel() || res_out.numel() != inp.numel() ||
       res_inp.size(-1) != (int64_t)hidden || res_out.size(-1) != (int64_t)hidden)
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires matching dense input, residual, "
            "output and weight shapes");
    if(inp.dtype() != res_inp.dtype() || inp.dtype() != res_out.dtype() ||
       inp.dtype() != w.dtype())
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires matching input, residual, "
            "output and weight dtypes");
    if(!inp.is_contiguous() || !res_inp.is_contiguous() || !res_out.is_contiguous() ||
       !w.is_contiguous())
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires contiguous tensors");
    if(inp.device_id != res_inp.device_id || inp.device_id != res_out.device_id ||
       inp.device_id != w.device_id)
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires tensors on the same device");
}

static void _fused_allreduce_rmsnorm(fptr_t _fa,
                                     const aiter_tensor_t& inp,
                                     const aiter_tensor_t& res_inp,
                                     const aiter_tensor_t& res_out,
                                     void* out,
                                     const aiter_tensor_t& w,
                                     float* scale_out,
                                     void* bf16_out,
                                     double eps,
                                     int64_t reg_ptr,
                                     int64_t reg_bytes,
                                     bool gemma_norm,
                                     bool use_1stage)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    _validate_fused_allreduce_rmsnorm(inp, res_inp, res_out, w);
    const int hidden   = (int)w.numel();
    const int tokens   = (int)(inp.numel() / hidden);

    void* actual_inp = inp.data_ptr();
    if(reg_ptr != 0)
    {
        const int64_t data_bytes = inp.numel() * inp.element_size();
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync(
            (void*)reg_ptr, actual_inp, data_bytes, hipMemcpyDeviceToDevice, stream));
        actual_inp = (void*)reg_ptr;
    }

#define AR_RMS_DISPATCH(T)                                                                \
    if(scale_out == nullptr)                                                              \
        fa->fused_allreduce_rmsnorm<T, T>(stream,                                         \
                                          reinterpret_cast<T*>(actual_inp),               \
                                          reinterpret_cast<const T*>(res_inp.data_ptr()), \
                                          reinterpret_cast<T*>(res_out.data_ptr()),       \
                                          reinterpret_cast<T*>(out),                      \
                                          reinterpret_cast<const T*>(w.data_ptr()),       \
                                          nullptr, nullptr, tokens, hidden, (float)eps,   \
                                          gemma_norm, use_1stage);                         \
    else                                                                                  \
        fa->fused_allreduce_rmsnorm<T, opus::fp8_t>(                                      \
            stream,                                                                       \
            reinterpret_cast<T*>(actual_inp),                                             \
            reinterpret_cast<const T*>(res_inp.data_ptr()),                               \
            reinterpret_cast<T*>(res_out.data_ptr()),                                     \
            reinterpret_cast<opus::fp8_t*>(out),                                          \
            reinterpret_cast<const T*>(w.data_ptr()),                                     \
            scale_out, reinterpret_cast<T*>(bf16_out), tokens, hidden, (float)eps,        \
            gemma_norm, use_1stage);                                                       \
    break

    switch(inp.dtype())
    {
    case AITER_DTYPE_bf16: AR_RMS_DISPATCH(opus::bf16_t);
    case AITER_DTYPE_fp16: AR_RMS_DISPATCH(opus::fp16_t);
    default:
        throw std::runtime_error("gfx1250 fused allreduce rmsnorm only supports bf16 and fp16");
    }
#undef AR_RMS_DISPATCH
}

void fused_allreduce_rmsnorm(fptr_t _fa,
                             const aiter_tensor_t& inp,
                             const aiter_tensor_t& res_inp,
                             const aiter_tensor_t& res_out,
                             const aiter_tensor_t& out,
                             const aiter_tensor_t& w,
                             double eps,
                             int64_t reg_ptr,
                             int64_t reg_bytes,
                             bool use_1stage,
                             bool gemma_norm)
{
    if(out.numel() != inp.numel() || out.dtype() != inp.dtype() ||
       !out.is_contiguous() || out.device_id != inp.device_id)
        throw std::runtime_error(
            "gfx1250 fused allreduce rmsnorm requires a matching contiguous output");
    _fused_allreduce_rmsnorm(_fa, inp, res_inp, res_out, out.data_ptr(), w,
                             nullptr, nullptr, eps, reg_ptr, reg_bytes, gemma_norm,
                             use_1stage);
}

// ---- Lamport one-shot fused allreduce + RMSNorm ----

int64_t lamport_ar_rms_buffer_size(int64_t world_size, int64_t max_bytes)
{
    return aiter::lamport_buffer_bytes((int)world_size, max_bytes / 16);
}

void init_lamport_ar_rms(fptr_t _fa, const std::vector<int64_t>& all_ptrs, int64_t max_bytes)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    fa->init_lamport_ar_rms(all_ptrs, max_bytes);
}

// out is FP8 when scale_out is not null, with the `quant` epilogue
static void _fused_allreduce_rmsnorm_lamport(fptr_t _fa,
                                             const aiter_tensor_t& inp,
                                             const aiter_tensor_t& res_inp,
                                             const aiter_tensor_t& res_out,
                                             void* out,
                                             const aiter_tensor_t& w,
                                             float* scale_out,
                                             void* bf16_out,
                                             double eps,
                                             bool gemma_norm,
                                             LamportRmsQuant quant = LamportRmsQuant::kPerToken)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    const int hidden   = (int)w.numel();
    const int64_t rows = inp.numel() / hidden;

#define RUN_LAMPORT_RMS(T, OutT, QUANT_KIND)                                   \
    fa->fused_allreduce_rmsnorm_lamport<T, OutT, QUANT_KIND>(                  \
        stream,                                                                \
        reinterpret_cast<const T*>(inp.data_ptr()),                            \
        reinterpret_cast<const T*>(res_inp.data_ptr()),                        \
        reinterpret_cast<T*>(res_out.data_ptr()),                              \
        reinterpret_cast<OutT*>(out),                                          \
        reinterpret_cast<const T*>(w.data_ptr()),                              \
        scale_out,                                                             \
        reinterpret_cast<T*>(bf16_out),                                        \
        rows,                                                                  \
        hidden,                                                                \
        (float)eps,                                                            \
        gemma_norm)
#define LAMPORT_RMS_DISPATCH(T)                                                \
    if(scale_out == nullptr)                                                   \
        RUN_LAMPORT_RMS(T, T, LamportRmsQuant::kPerToken);                     \
    else                                                                       \
        switch(quant)                                                          \
        {                                                                      \
        case LamportRmsQuant::kPerToken:                                       \
            RUN_LAMPORT_RMS(T, opus::fp8_t, LamportRmsQuant::kPerToken);       \
            break;                                                             \
        case LamportRmsQuant::kMxfp8:                                          \
            RUN_LAMPORT_RMS(T, opus::fp8_t, LamportRmsQuant::kMxfp8);          \
            break;                                                             \
        }                                                                      \
    break

    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16: LAMPORT_RMS_DISPATCH(opus::fp16_t);
    case AITER_DTYPE_bf16: LAMPORT_RMS_DISPATCH(opus::bf16_t);
    default:
        throw std::runtime_error(
            "fused_allreduce_rmsnorm_lamport only supports float16 and bfloat16");
    }
#undef LAMPORT_RMS_DISPATCH
#undef RUN_LAMPORT_RMS
}

void fused_allreduce_rmsnorm_lamport(fptr_t _fa,
                                     const aiter_tensor_t& inp,
                                     const aiter_tensor_t& res_inp,
                                     const aiter_tensor_t& res_out,
                                     const aiter_tensor_t& out,
                                     const aiter_tensor_t& w,
                                     double eps,
                                     bool gemma_norm)
{
    _validate_fused_allreduce_rmsnorm(inp, res_inp, res_out, w);
    if(out.numel() != inp.numel() || out.dtype() != inp.dtype() || !out.is_contiguous() ||
       out.device_id != inp.device_id)
        throw std::runtime_error(
            "fused_allreduce_rmsnorm_lamport requires a matching contiguous output");
    _fused_allreduce_rmsnorm_lamport(
        _fa, inp, res_inp, res_out, out.data_ptr(), w, nullptr, nullptr, eps, gemma_norm);
}

static constexpr const char* kLamportQuantLayoutError =
    "fused_allreduce_rmsnorm_quant_lamport requires contiguous FP8 output and "
    "contiguous scales: one FP32 a row, or one E8M0 a group of 32 (no bf16 output)";

// The epilogue scale_out asks for (see LamportRmsQuant): one FP32 a row is the
// per-token quant (with the bf16/fp16 output at bf16_out_ptr unless 0), one E8M0
// (or u8) byte a group of 32 is MXFP8 (no bf16/fp16 output). A new
// LamportRmsQuant adds its scale layout here.
static LamportRmsQuant lamport_rms_quant_of(const aiter_tensor_t& inp,
                                            const aiter_tensor_t& scale_out,
                                            int64_t hidden,
                                            int64_t bf16_out_ptr)
{
    const auto dtype = scale_out.dtype();
    if(dtype == AITER_DTYPE_fp32 && scale_out.numel() == inp.numel() / hidden)
        return LamportRmsQuant::kPerToken;
    if((dtype == AITER_DTYPE_fp8_e8m0 || dtype == AITER_DTYPE_u8) &&
       scale_out.numel() == inp.numel() / 32 && bf16_out_ptr == 0)
        return LamportRmsQuant::kMxfp8;
    throw std::runtime_error(kLamportQuantLayoutError);
}

void fused_allreduce_rmsnorm_quant_lamport(fptr_t _fa,
                                           const aiter_tensor_t& inp,
                                           const aiter_tensor_t& res_inp,
                                           const aiter_tensor_t& res_out,
                                           const aiter_tensor_t& out,
                                           const aiter_tensor_t& scale_out,
                                           const aiter_tensor_t& w,
                                           double eps,
                                           bool gemma_norm,
                                           int64_t bf16_out_ptr)
{
    _validate_fused_allreduce_rmsnorm(inp, res_inp, res_out, w);
    const LamportRmsQuant quant = lamport_rms_quant_of(inp, scale_out, w.numel(), bf16_out_ptr);
    if(out.numel() != inp.numel() || out.dtype() != AITER_DTYPE_fp8 || !out.is_contiguous() ||
       out.device_id != inp.device_id || !scale_out.is_contiguous() ||
       scale_out.device_id != inp.device_id)
        throw std::runtime_error(kLamportQuantLayoutError);
    _fused_allreduce_rmsnorm_lamport(_fa,
                                     inp,
                                     res_inp,
                                     res_out,
                                     out.data_ptr(),
                                     w,
                                     reinterpret_cast<float*>(scale_out.data_ptr()),
                                     reinterpret_cast<void*>(bf16_out_ptr),
                                     eps,
                                     gemma_norm,
                                     quant);
}

void allreduce_add_lamport(fptr_t _fa,
                           const aiter_tensor_t& inp,
                           const aiter_tensor_t& other,
                           const aiter_tensor_t& out)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    for(const aiter_tensor_t* t : {&other, &out})
        if(t->numel() != inp.numel() || t->dtype() != inp.dtype() || !t->is_contiguous() ||
           t->device_id != inp.device_id)
            throw std::runtime_error(
                "allreduce_add_lamport requires matching contiguous other and out");
    if(!inp.is_contiguous())
        throw std::runtime_error("allreduce_add_lamport requires a contiguous input");

#define RUN_LAMPORT_ADD(T)                                                     \
    fa->allreduce_add_lamport<T>(stream,                                       \
                                 reinterpret_cast<const T*>(inp.data_ptr()),   \
                                 reinterpret_cast<const T*>(other.data_ptr()), \
                                 reinterpret_cast<T*>(out.data_ptr()),         \
                                 inp.numel())

    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT_ADD(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT_ADD(opus::bf16_t); break;
    default:
        throw std::runtime_error("allreduce_add_lamport only supports float16 and bfloat16");
    }
#undef RUN_LAMPORT_ADD
}

void allreduce_moe_sum_add_lamport(fptr_t _fa,
                                   const aiter_tensor_t& moe_slots,
                                   const aiter_tensor_t& other,
                                   const aiter_tensor_t& out,
                                   bool has_other)
{
    HipDeviceGuard device_guard(moe_slots.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(moe_slots.dim() != 3 || !moe_slots.is_contiguous())
        throw std::runtime_error(
            "allreduce_moe_sum_add_lamport requires contiguous 3D [tokens, topk, hidden] moe_slots");
    const int64_t tokens = moe_slots.size(0);
    const int64_t topk   = moe_slots.size(1);
    const int64_t hidden = moe_slots.size(2);
    if(out.numel() != tokens * hidden || out.dtype() != moe_slots.dtype() ||
       !out.is_contiguous() || out.device_id != moe_slots.device_id)
        throw std::runtime_error(
            "allreduce_moe_sum_add_lamport requires matching contiguous [tokens, hidden] out");
    if(has_other && (other.numel() != tokens * hidden || other.dtype() != moe_slots.dtype() ||
                     !other.is_contiguous() || other.device_id != moe_slots.device_id))
        throw std::runtime_error(
            "allreduce_moe_sum_add_lamport requires matching contiguous [tokens, hidden] other");

#define RUN_LAMPORT_MSUM_ADD(T)                                                         \
    fa->allreduce_moe_sum_add_lamport<T>(                                               \
        stream,                                                                         \
        reinterpret_cast<const T*>(moe_slots.data_ptr()),                               \
        has_other ? reinterpret_cast<const T*>(other.data_ptr()) : nullptr,             \
        reinterpret_cast<T*>(out.data_ptr()),                                           \
        tokens,                                                                         \
        (int)topk,                                                                      \
        (int)hidden)

    switch(moe_slots.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT_MSUM_ADD(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT_MSUM_ADD(opus::bf16_t); break;
    default:
        throw std::runtime_error(
            "allreduce_moe_sum_add_lamport only supports float16 and bfloat16");
    }
#undef RUN_LAMPORT_MSUM_ADD
}

void allreduce_gather_reduce_add_lamport(fptr_t _fa,
                                         const aiter_tensor_t& grouped_out,
                                         const aiter_tensor_t& topids_to_rows,
                                         const aiter_tensor_t& gather_w,
                                         const aiter_tensor_t& other,
                                         const aiter_tensor_t& out,
                                         bool has_other)
{
    HipDeviceGuard device_guard(grouped_out.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(grouped_out.dim() != 2 || !grouped_out.is_contiguous())
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport requires contiguous 2D [rows, hidden] grouped_out");
    if(topids_to_rows.dim() != 2 || !topids_to_rows.is_contiguous() ||
       topids_to_rows.dtype() != AITER_DTYPE_i32 ||
       topids_to_rows.device_id != grouped_out.device_id)
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport requires contiguous int32 [tokens, topk] topids_to_rows");
    const int64_t total_grouped_rows = grouped_out.size(0);
    const int64_t hidden             = grouped_out.size(1);
    const int64_t tokens             = topids_to_rows.size(0);
    const int64_t topk               = topids_to_rows.size(1);
    if(gather_w.numel() != tokens * topk || !gather_w.is_contiguous() ||
       gather_w.dtype() != AITER_DTYPE_fp32 ||
       gather_w.device_id != grouped_out.device_id)
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport requires matching contiguous float32 [tokens, topk] gather_w");
    if(out.numel() != tokens * hidden || out.dtype() != grouped_out.dtype() ||
       !out.is_contiguous() || out.device_id != grouped_out.device_id)
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport requires matching contiguous [tokens, hidden] out");
    if(has_other && (other.numel() != tokens * hidden || other.dtype() != grouped_out.dtype() ||
                     !other.is_contiguous() || other.device_id != grouped_out.device_id))
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport requires matching contiguous [tokens, hidden] other");

#define RUN_LAMPORT_GRED_ADD(T)                                                     \
    fa->allreduce_gather_reduce_add_lamport<T>(                                     \
        stream,                                                                     \
        reinterpret_cast<const T*>(grouped_out.data_ptr()),                         \
        reinterpret_cast<const int32_t*>(topids_to_rows.data_ptr()),                \
        reinterpret_cast<const float*>(gather_w.data_ptr()),                        \
        has_other ? reinterpret_cast<const T*>(other.data_ptr()) : nullptr,         \
        reinterpret_cast<T*>(out.data_ptr()),                                       \
        tokens,                                                                     \
        (int)topk,                                                                  \
        (int)hidden,                                                                \
        (int)total_grouped_rows)

    switch(grouped_out.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT_GRED_ADD(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT_GRED_ADD(opus::bf16_t); break;
    default:
        throw std::runtime_error(
            "allreduce_gather_reduce_add_lamport only supports float16 and bfloat16");
    }
#undef RUN_LAMPORT_GRED_ADD
}

void allreduce_lamport(
    fptr_t _fa, const aiter_tensor_t& inp, const aiter_tensor_t& out, bool two_shot, bool split)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(out.numel() != inp.numel() || out.dtype() != inp.dtype() || !out.is_contiguous() ||
       out.device_id != inp.device_id || !inp.is_contiguous())
        throw std::runtime_error(
            "allreduce_lamport requires a contiguous input and a matching contiguous out");

#define RUN_LAMPORT_AR(T)                                                \
    fa->allreduce_lamport<T>(stream,                                     \
                             reinterpret_cast<const T*>(inp.data_ptr()), \
                             reinterpret_cast<T*>(out.data_ptr()),       \
                             inp.numel(),                                \
                             two_shot,                                   \
                             split)

    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT_AR(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT_AR(opus::bf16_t); break;
    case AITER_DTYPE_fp32: RUN_LAMPORT_AR(opus::fp32_t); break; // the two-shot only
    default:
        throw std::runtime_error("allreduce_lamport only supports float16, bfloat16 and float32");
    }
#undef RUN_LAMPORT_AR
}

void all_gather_lamport(fptr_t _fa,
                        const aiter_tensor_t& inp,
                        const aiter_tensor_t& out,
                        int64_t dim,
                        int64_t reg_inp_ptr,
                        int64_t reg_inp_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(!inp.is_contiguous() || !out.is_contiguous() || out.dtype() != inp.dtype() ||
       out.device_id != inp.device_id ||
       out.numel() != inp.numel() * (size_t)fa->world_size_)
        throw std::runtime_error("all_gather_lamport requires a contiguous input and a "
                                 "contiguous out of world_size times its numel");
    if(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16)
        throw std::runtime_error("all_gather_lamport requires a 16B aligned out");
    const int64_t bytes     = inp.numel() * inp.element_size();
    const int64_t row_bytes = dim != 0 ? inp.size(-1) * inp.element_size() : bytes;
    // The kernel loads whole 16B packs of the input, each before it writes any
    // output, so it reads in place an aligned input clear of the output or its
    // own slice of a dim-0 gather. Any other input is copied into the
    // registered pool first: a rank-local choice, the protocol is the same, so
    // ranks whose inputs differ in alignment still meet.
    const void* input = inp.data_ptr();
    if(reinterpret_cast<uintptr_t>(input) % 16 != 0 ||
       !fa->ll_ag_reads_in_place(input, out.data_ptr(), bytes, row_bytes))
    {
        if(reg_inp_ptr == 0 || bytes > reg_inp_bytes)
            throw std::runtime_error("all_gather_lamport: an unaligned or overlapping input "
                                     "needs a registered buffer that holds it");
        HIP_CALL(hipMemcpyAsync(
            (void*)reg_inp_ptr, input, bytes, hipMemcpyDeviceToDevice, stream));
        input = (const void*)reg_inp_ptr;
    }
    // The codec is picked from the dtype enum, not from a C++ type: with clang
    // < 20 opus::bf16_t is unsigned short, the same type as a uint16 tensor's.
    // The 0xffff half-word sentinel only where 0xffff is a NaN, so that
    // rewriting it to 0x7fff keeps the value; every other dtype bit for bit.
    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16:
    case AITER_DTYPE_bf16:
        fa->allgather_lamport<aiter::LamportAgHalfSentinel>(
            stream, input, out.data_ptr(), bytes, row_bytes);
        break;
    default:
        fa->allgather_lamport<aiter::LamportAgEscape>(
            stream, input, out.data_ptr(), bytes, row_bytes);
    }
}

void fused_allreduce_rmsnorm_quant(fptr_t _fa,
                                   const aiter_tensor_t& inp,
                                   const aiter_tensor_t& res_inp,
                                   const aiter_tensor_t& res_out,
                                   const aiter_tensor_t& out,
                                   const aiter_tensor_t& scale_out,
                                   const aiter_tensor_t& w,
                                   double eps,
                                   int64_t reg_ptr,
                                   int64_t reg_bytes,
                                   bool use_1stage,
                                   bool gemma_norm,
                                   int64_t bf16_out_ptr)
{
    const size_t hidden = w.numel();
    const size_t tokens = hidden == 0 ? 0 : inp.numel() / hidden;
    if(out.numel() != inp.numel() || out.dtype() != AITER_DTYPE_fp8 ||
       !out.is_contiguous() || out.device_id != inp.device_id ||
       scale_out.numel() != tokens || scale_out.dtype() != AITER_DTYPE_fp32 ||
       !scale_out.is_contiguous() || scale_out.device_id != inp.device_id)
        throw std::runtime_error(
            "gfx1250 fused quantized allreduce rmsnorm requires contiguous FP8 output "
            "and one contiguous FP32 scale per token");
    _fused_allreduce_rmsnorm(_fa, inp, res_inp, res_out, out.data_ptr(), w,
                             reinterpret_cast<float*>(scale_out.data_ptr()),
                             reinterpret_cast<void*>(bf16_out_ptr), eps, reg_ptr, reg_bytes,
                             gemma_norm, use_1stage);
}

// ---- Sync latency measurement kernels ----

void start_sync_latency(fptr_t _fa, int64_t blocks)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int ws = fa->world_size_;
    constexpr int threads = 256;
#define LAUNCH_START_SYNC(NG) \
    aiter::start_sync_kernel<NG><<<blocks, threads, 0, stream>>>( \
        fa->sg_, fa->self_sg_, fa->rank_)
    DISPATCH_AG_NGPUS_1250(ws, LAUNCH_START_SYNC);
#undef LAUNCH_START_SYNC
}

void end_sync_latency(fptr_t _fa, int64_t blocks)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int ws = fa->world_size_;
    constexpr int threads = 256;
#define LAUNCH_END_SYNC(NG) \
    aiter::end_sync_kernel<NG><<<blocks, threads, 0, stream>>>( \
        fa->sg_, fa->self_sg_, fa->rank_)
    DISPATCH_AG_NGPUS_1250(ws, LAUNCH_END_SYNC);
#undef LAUNCH_END_SYNC
}

void two_sync_latency(fptr_t _fa, int64_t blocks)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int ws = fa->world_size_;
    constexpr int threads = 256;
#define LAUNCH_TWO_SYNC(NG) \
    aiter::two_sync_kernel<NG><<<blocks, threads, 0, stream>>>( \
        fa->sg_, fa->self_sg_, fa->rank_)
    DISPATCH_AG_NGPUS_1250(ws, LAUNCH_TWO_SYNC);
#undef LAUNCH_TWO_SYNC
}

// ---- DCP merge (see dcp_merge_ll_gfx1250) ----

int64_t dcp_merge_max_rows(fptr_t _fa)
{
    return reinterpret_cast<aiter::CustomAllreduce*>(_fa)->dcp_merge_max_rows();
}

void dcp_merge(fptr_t _fa,
               const aiter_tensor_t& o,
               const aiter_tensor_t& lse,
               int64_t owned_ptr,
               const aiter_tensor_t& out,
               int64_t out_lse_ptr)
{
    HipDeviceGuard device_guard(o.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(o.dim() != 3 || o.dtype() != AITER_DTYPE_bf16 || o.size(2) != 128 || o.stride(2) != 1 ||
       o.stride(0) % 4 != 0 || o.stride(1) % 4 != 0 || reinterpret_cast<uintptr_t>(o.data_ptr()) % 8 != 0)
        throw std::invalid_argument("gfx1250 DCP merge: o must be [B, H, 128] bf16 with 8-byte aligned rows");
    const int64_t B = o.size(0), H = o.size(1);
    if(lse.dim() != 2 || lse.dtype() != AITER_DTYPE_fp32 || lse.size(0) != B || lse.size(1) != H)
        throw std::invalid_argument("gfx1250 DCP merge: lse must be [B, H] fp32");
    const int64_t ws = fa->world_size_;
    if(H % ws != 0 || B * (H / ws) > fa->dcp_merge_max_rows())
        throw std::invalid_argument("gfx1250 DCP merge: " + std::to_string(B) + " x " + std::to_string(H) +
                                    " heads do not fit world size " + std::to_string(ws));
    if(out.dtype() != AITER_DTYPE_bf16 || (int64_t)out.numel() != B * (H / ws) * 128 || !out.is_contiguous())
        throw std::invalid_argument("gfx1250 DCP merge: out must be a contiguous [B, H / world_size, 128] bf16");
    fa->dcp_merge(stream,
                  o.data_ptr(),
                  reinterpret_cast<const float*>(lse.data_ptr()),
                  reinterpret_cast<const int*>(owned_ptr),
                  out.data_ptr(),
                  reinterpret_cast<float*>(out_lse_ptr),
                  (int)B,
                  (int)H,
                  o.stride(0),
                  o.stride(1),
                  lse.stride(0),
                  lse.stride(1));
}

} // namespace aiter
