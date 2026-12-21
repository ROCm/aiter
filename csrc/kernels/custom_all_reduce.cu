/*
 * Copyright © Advanced Micro Devices, Inc. All rights reserved.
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
#include <optional>
#include "custom_all_reduce.cuh"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include <cstring>

using fp8_type = opus::fp8_t;

// fake pointer type, must match fptr_t type in custom_all_reduce.h
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

namespace aiter {

// ---- init / dispose / meta_size ----

fptr_t init_custom_ar(int64_t meta_ptr,
                      int64_t rank_data_ptr,
                      int64_t rank_data_sz,
                      const std::vector<int64_t>& ipc_handle_ptrs,
                      const std::vector<int64_t>& offsets,
                      int64_t rank,
                      bool fully_connected)
{
    int world_size = offsets.size();
    if(world_size > 8)
        throw std::invalid_argument("world size > 8 is not supported");
    if(world_size % 2 != 0)
        throw std::invalid_argument("Odd num gpus is not supported for now");
    if(world_size != (int)ipc_handle_ptrs.size())
        throw std::invalid_argument("handles length should equal to offsets length");
    if(rank < 0 || rank >= world_size)
        throw std::invalid_argument("invalid rank passed in");

    hipIpcMemHandle_t ipc_handles[8];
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

int64_t meta_size() { return sizeof(aiter::Signal) + aiter::kLLScratchBytes; }

// ---- Lamport path of all_reduce ----

int64_t lamportBufferSize(int64_t world_size)
{
    return aiter::lamportBufferBytes((int)world_size);
}

void initLamport(fptr_t _fa,
                 int64_t self_ptr,
                 const std::vector<int64_t>& ipc_handle_ptrs,
                 const std::vector<int64_t>& offsets)
{
    auto fa        = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int world_size = ipc_handle_ptrs.size();
    if(world_size != fa->world_size_ || (int)offsets.size() != fa->world_size_)
        throw std::invalid_argument("initLamport: need one IPC handle and one offset per rank");
    std::vector<hipIpcMemHandle_t> ipc_handles(world_size);
    for(int i = 0; i < world_size; i++)
    {
        std::memcpy(&ipc_handles[i], (void*)ipc_handle_ptrs[i], sizeof(hipIpcMemHandle_t));
    }
    fa->initLamport((void*)self_ptr, ipc_handles.data(), offsets.data());
}

// What all_reduce runs for a 2-byte message of numel elements (0 none, 1
// one-shot, 2 two-shot), for tests and tuning.
int64_t lamportKernel(fptr_t _fa, int64_t numel)
{
    return (int64_t)reinterpret_cast<aiter::CustomAllreduce*>(_fa)->lamportKernel(numel);
}

// Runs one lamport kernel (1 one-shot, 2 two-shot) on inp whatever the
// dispatch would pick, for tests and tuning, and is the one-shot that
// CustomAllreduce.custom_all_reduce(out_dtype=torch.float32) runs. inp needs no
// IPC registration. out is inp's dtype, or fp32 on the one-shot: each element
// is then the fp32 sum of the ranks' inputs in rank order, not rounded. inp
// must be 16B aligned and out 16B, or 32B when fp32: the kernels load and store
// whole packs, and a 16B pack of input is 32B of fp32 output.
void lamportAllReduce(fptr_t _fa, const aiter_tensor_t& inp, const aiter_tensor_t& out, int64_t kernel)
{
    // Before the guard: its hipSetDevice aborts on a CPU tensor's device id (-1).
    if(!inp.is_gpu())
        throw std::runtime_error("lamportAllReduce: inp must be on a GPU");
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream        = aiter::getCurrentHIPStream();
    auto fa                   = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    const auto lamport_kernel = static_cast<aiter::LamportKernel>(kernel);
    if(lamport_kernel != aiter::LamportKernel::one_shot &&
       lamport_kernel != aiter::LamportKernel::two_shot)
        throw std::runtime_error("lamportAllReduce: kernel must be 1 (one-shot) or 2 (two-shot)");
    const bool upcast = out.dtype() != inp.dtype();
    if(out.numel() != inp.numel() || out.device_id != inp.device_id ||
       (upcast && out.dtype() != AITER_DTYPE_fp32))
        throw std::runtime_error(
            "lamportAllReduce: out must match the input's size and device, and its dtype or fp32");
    if(!inp.is_contiguous() || !out.is_contiguous())
        throw std::runtime_error("lamportAllReduce: tensors must be contiguous");
    if(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 != 0 ||
       reinterpret_cast<uintptr_t>(out.data_ptr()) % (upcast ? 32 : 16) != 0)
        throw std::runtime_error(
            "lamportAllReduce: inp must be 16B aligned and out 16B, or 32B when fp32");
#define RUN_LAMPORT(T)                                                                   \
    if(upcast)                                                                           \
        fa->runLamport<T, opus::fp32_t>(stream,                                          \
                                        reinterpret_cast<const T*>(inp.data_ptr()),      \
                                        reinterpret_cast<opus::fp32_t*>(out.data_ptr()), \
                                        inp.numel(),                                     \
                                        lamport_kernel);                                 \
    else                                                                                 \
        fa->runLamport<T>(stream,                                                        \
                          reinterpret_cast<const T*>(inp.data_ptr()),                    \
                          reinterpret_cast<T*>(out.data_ptr()),                          \
                          inp.numel(),                                                   \
                          lamport_kernel)
    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT(opus::bf16_t); break;
    default: throw std::runtime_error("lamportAllReduce only supports float16 and bfloat16");
    }
#undef RUN_LAMPORT
}

// out = all-reduce(inp + other) with the add fused into the lamport kernel
// (gfx9, tensor_model_parallel_all_reduce_add): kernel 0 takes the kernel the
// all-reduce dispatch would (lamportKernel) and throws when that is none, 1
// one-shot, 2 two-shot. Bit for bit all_reduce(inp + other). Neither operand
// needs IPC registration; both must be 16B aligned.
void lamportAllReduceAdd(fptr_t _fa,
                         const aiter_tensor_t& inp,
                         const aiter_tensor_t& other,
                         const aiter_tensor_t& out,
                         int64_t kernel)
{
    // Before the guard: its hipSetDevice aborts on a CPU tensor's device id (-1).
    if(!inp.is_gpu())
        throw std::runtime_error("lamportAllReduceAdd: inp must be on a GPU");
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa            = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    for(const aiter_tensor_t* t : {&other, &out})
        if(t->numel() != inp.numel() || t->dtype() != inp.dtype() || t->device_id != inp.device_id)
            throw std::runtime_error(
                "lamportAllReduceAdd: other and out must match the input's size, dtype and device");
    if(!inp.is_contiguous() || !other.is_contiguous() || !out.is_contiguous())
        throw std::runtime_error("lamportAllReduceAdd: tensors must be contiguous");
    for(const aiter_tensor_t* t : {&inp, &other})
        if(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 != 0)
            throw std::runtime_error("lamportAllReduceAdd: inp and other must be 16B aligned");
    auto lamport_kernel = static_cast<aiter::LamportKernel>(kernel);
    if(kernel == 0)
    {
        lamport_kernel = fa->lamportKernel(inp.numel());
        if(lamport_kernel == aiter::LamportKernel::none)
            throw std::runtime_error("lamportAllReduceAdd: " + std::to_string(inp.numel() * 2) +
                                     "B is outside the lamport all-reduce ranges");
    }
    else if(lamport_kernel != aiter::LamportKernel::one_shot &&
            lamport_kernel != aiter::LamportKernel::two_shot)
        throw std::runtime_error(
            "lamportAllReduceAdd: kernel must be 0 (auto), 1 (one-shot) or 2 (two-shot)");
#define RUN_LAMPORT_ADD(T)                                        \
    fa->runLamport<T>(stream,                                     \
                      reinterpret_cast<const T*>(inp.data_ptr()), \
                      reinterpret_cast<T*>(out.data_ptr()),       \
                      inp.numel(),                                \
                      lamport_kernel,                             \
                      reinterpret_cast<const T*>(other.data_ptr()))
    switch(inp.dtype())
    {
    case AITER_DTYPE_fp16: RUN_LAMPORT_ADD(opus::fp16_t); break;
    case AITER_DTYPE_bf16: RUN_LAMPORT_ADD(opus::bf16_t); break;
    default: throw std::runtime_error("lamportAllReduceAdd only supports float16 and bfloat16");
    }
#undef RUN_LAMPORT_ADD
}

// ---- Internal dispatch helpers ----

// Whether _all_reduce takes the fp8 quant kernel instead of allreduce<T>.
static bool useFp8Quant(AiterDtype dtype, int64_t numel, bool open_fp8_quant)
{
    return dtype == AITER_DTYPE_fp16 && open_fp8_quant && numel >= 128 * 2048;
}

// Whether all_reduce can hand inp to _all_reduce without the copy into the
// registered pool: allreduce<T> sends the message to a lamport kernel, which
// reads only this rank's input, and inp is 16B aligned as the kernel loads
// whole 16B packs. Built from the predicates _all_reduce and allreduce<T>
// use themselves. Ranks may differ here (alignment) but not in the kernel
// they run: an unaligned input is copied in and runs the same lamport kernel.
static bool lamportSkipsCopyIn(fptr_t _fa, const void* inp, AiterDtype dtype, int64_t numel,
                               bool use_new, bool open_fp8_quant)
{
    if(useFp8Quant(dtype, numel, open_fp8_quant))
        return false;
    if(dtype != AITER_DTYPE_fp16 && dtype != AITER_DTYPE_bf16)
        return false;
    if(reinterpret_cast<uintptr_t>(inp) % 16 != 0)
        return false;
    const auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    return fa->lamportDispatch(numel, 2, use_new) != aiter::LamportKernel::none;
}

// addend / addend_stage are either both null or both set (see all_reduce_add).
static void _all_reduce(fptr_t _fa, void* inp, void* out,
                        int64_t numel, AiterDtype dtype,
                        bool use_new, bool open_fp8_quant, bool is_broadcast_reg_outptr,
                        const void* addend = nullptr, void* addend_stage = nullptr)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        fa->allreduce<opus::fp32_t>(stream,
                             reinterpret_cast<opus::fp32_t*>(inp),
                             reinterpret_cast<opus::fp32_t*>(out),
                             numel, use_new, is_broadcast_reg_outptr,
                             reinterpret_cast<const opus::fp32_t*>(addend),
                             reinterpret_cast<opus::fp32_t*>(addend_stage));
        break;
    }
    case AITER_DTYPE_fp16: {
        if(useFp8Quant(dtype, numel, open_fp8_quant))
        {
            if(addend != nullptr)
            {
                fa->add_inputs<opus::fp16_t>(stream,
                                             reinterpret_cast<const opus::fp16_t*>(inp),
                                             reinterpret_cast<const opus::fp16_t*>(addend),
                                             reinterpret_cast<opus::fp16_t*>(addend_stage),
                                             numel);
                inp = addend_stage;
            }
            fa->runFp8QuantKernel<opus::fp16_t>(stream,
                                        reinterpret_cast<opus::fp16_t*>(inp),
                                        reinterpret_cast<opus::fp16_t*>(out),
                                        numel);
        }
        else
        {
            fa->allreduce<opus::fp16_t>(stream,
                                reinterpret_cast<opus::fp16_t*>(inp),
                                reinterpret_cast<opus::fp16_t*>(out),
                                numel, use_new, is_broadcast_reg_outptr,
                                reinterpret_cast<const opus::fp16_t*>(addend),
                                reinterpret_cast<opus::fp16_t*>(addend_stage));
        }
        break;
    }
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        fa->allreduce<opus::bf16_t>(stream,
                                      reinterpret_cast<opus::bf16_t*>(inp),
                                      reinterpret_cast<opus::bf16_t*>(out),
                                      numel, use_new, false,
                                      reinterpret_cast<const opus::bf16_t*>(addend),
                                      reinterpret_cast<opus::bf16_t*>(addend_stage));
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
    }
}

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
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        fa->dispatchReduceScatter<opus::bf16_t>(stream,
                                              reinterpret_cast<opus::bf16_t*>(inp),
                                              reinterpret_cast<opus::bf16_t*>(out),
                                              m, n, k, split_dim);
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
    }
}

static void _all_gather(fptr_t _fa, void* inp, void* out,
                        int64_t size, AiterDtype dtype,
                        int64_t last_dim_size, int64_t gather_dim)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        fa->dispatchAllGather<opus::fp32_t>(stream,
                                     reinterpret_cast<opus::fp32_t*>(inp),
                                     reinterpret_cast<opus::fp32_t*>(out),
                                     size, last_dim_size, gather_dim);
        break;
    }
    case AITER_DTYPE_fp16: {
        fa->dispatchAllGather<opus::fp16_t>(stream,
                                    reinterpret_cast<opus::fp16_t*>(inp),
                                    reinterpret_cast<opus::fp16_t*>(out),
                                    size, last_dim_size, gather_dim);
        break;
    }
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        fa->dispatchAllGather<opus::bf16_t>(stream,
                                    reinterpret_cast<opus::bf16_t*>(inp),
                                    reinterpret_cast<opus::bf16_t*>(out),
                                    size, last_dim_size, gather_dim);
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
    }
}

static void _fused_allreduce_rmsnorm(fptr_t _fa,
                                     void* inp,
                                     void* residual_inp,
                                     void* residual_out,
                                     void* out,
                                     void* scale_out,
                                     void* w,
                                     AiterDtype dtype,
                                     float eps,
                                     int m,
                                     int input_n,
                                     int n,
                                     int out_n,
                                     bool use_1stage,
                                     bool gemma_norm,
                                     void* bf16_out     = nullptr,
                                     int num_norm_rows  = -1,
                                     bool skip_residual = false)
{
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    bool use_fp8_per_token_quant = (scale_out != nullptr);

#define DISPATCH_AR_FUSION(DTYPE)                                                        \
    if(!use_fp8_per_token_quant)                                                         \
    {                                                                                    \
        fa->dispatchFusedAllReduceRMSNorm<DTYPE>(stream,                                 \
                                                 reinterpret_cast<DTYPE*>(inp),          \
                                                 reinterpret_cast<DTYPE*>(residual_inp), \
                                                 reinterpret_cast<DTYPE*>(residual_out), \
                                                 reinterpret_cast<DTYPE*>(out),          \
                                                 reinterpret_cast<DTYPE*>(w),            \
                                                 eps,                                    \
                                                 m,                                      \
                                                 input_n,                                \
                                                 n,                                      \
                                                 out_n,                                  \
                                                 use_1stage,                             \
                                                 gemma_norm,                             \
                                                 num_norm_rows,                          \
                                                 skip_residual);                         \
    }                                                                                    \
    else                                                                                 \
    {                                                                                    \
        if(input_n != n)                                                                 \
        {                                                                                \
            throw std::runtime_error(                                                    \
                "fused allreduce rmsnorm quant requires input width == weight width");   \
        }                                                                                \
        fa->dispatchFusedAllReduceRMSNormQuant<DTYPE, fp8_type>(                         \
            stream,                                                                      \
            reinterpret_cast<DTYPE*>(inp),                                               \
            reinterpret_cast<DTYPE*>(residual_inp),                                      \
            reinterpret_cast<DTYPE*>(residual_out),                                      \
            reinterpret_cast<fp8_type*>(out),                                            \
            reinterpret_cast<float*>(scale_out),                                         \
            reinterpret_cast<DTYPE*>(w),                                                 \
            eps,                                                                         \
            m,                                                                           \
            n,                                                                           \
            use_1stage,                                                                  \
            gemma_norm,                                                                  \
            reinterpret_cast<DTYPE*>(bf16_out));                                         \
    }

    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        DISPATCH_AR_FUSION(opus::fp32_t)
        break;
    }
    case AITER_DTYPE_fp16: {
        DISPATCH_AR_FUSION(opus::fp16_t)
        break;
    }
#if(__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        DISPATCH_AR_FUSION(opus::bf16_t)
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
    }

#undef DISPATCH_AR_FUSION
}

static bool _can_pack_2d_last_dim_slice(const aiter_tensor_t& inp, int m, int n)
{
    return inp.dim() == 2 && inp.size(0) == m && inp.size(-1) == n &&
           inp.stride(-1) == 1 && inp.stride(0) >= n && !inp.is_contiguous();
}

static void _copy_input_to_registered_buffer(const aiter_tensor_t& inp,
                                             int m,
                                             int n,
                                             hipStream_t stream,
                                             int64_t reg_ptr,
                                             int64_t reg_bytes)
{
    int64_t data_bytes = inp.numel() * inp.element_size();
    if(data_bytes > reg_bytes)
        throw std::runtime_error("registered buffer is too small to contain the input");

    if(_can_pack_2d_last_dim_slice(inp, m, n))
    {
        size_t row_bytes = static_cast<size_t>(n) * inp.element_size();
        size_t src_pitch = static_cast<size_t>(inp.stride(0)) * inp.element_size();
        HIP_CALL(hipMemcpy2DAsync((void*)reg_ptr,
                                  row_bytes,
                                  inp.data_ptr(),
                                  src_pitch,
                                  row_bytes,
                                  static_cast<size_t>(m),
                                  hipMemcpyDeviceToDevice,
                                  stream));
        return;
    }

    HIP_CALL(hipMemcpyAsync((void*)reg_ptr,
                            inp.data_ptr(),
                            data_bytes,
                            hipMemcpyDeviceToDevice,
                            stream));
}

// ---- Buffer registration ----

void register_input_buffer(fptr_t _fa,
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

void register_output_buffer(fptr_t _fa,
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

void get_graph_buffer_ipc_meta(fptr_t _fa,
                               int64_t handle_out,
                               int64_t offset_out)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    auto [handle_bytes, offsets] = fa->get_graph_buffer_ipc_meta();
    std::memcpy((void*)handle_out, handle_bytes.data(), handle_bytes.size());
    std::memcpy((void*)offset_out, offsets.data(), offsets.size() * sizeof(int64_t));
}

void register_graph_buffers(fptr_t _fa,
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

// ---- ROCm-specific utilities ----

#ifdef USE_ROCM

int64_t allocate_meta_buffer(int64_t size)
{
    int device_index;
    HIP_CALL(hipGetDevice(&device_index));
    HipDeviceGuard device_guard(device_index);
    hipStream_t stream = aiter::getCurrentHIPStream();
    void* buffer;
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    HIP_CALL(hipThreadExchangeStreamCaptureMode(&mode));
    HIP_CALL(hipExtMallocWithFlags((void**)&buffer, size, hipDeviceMallocUncached));
    HIP_CALL(hipMemsetAsync(buffer, 0, size, stream));
    HIP_CALL(hipStreamSynchronize(stream));
    HIP_CALL(hipThreadExchangeStreamCaptureMode(&mode));
    return (int64_t)buffer;
}

void free_meta_buffer(int64_t ptr)
{
    HIP_CALL(hipFree((void*)ptr));
}

int64_t allocate_data_buffer(int64_t size)
{
    // Cached device allocation for the IPC input pool. Unlike the meta buffer
    // (uncached sync flags), this holds bulk data and must be exportable via
    // hipIpcGetMemHandle, so it uses a plain hipMalloc instead of PyTorch's
    // caching allocator (whose expandable-segment pool pointers cannot be
    // exported). Not zero-initialized: the pool is overwritten before use.
    int device_index;
    HIP_CALL(hipGetDevice(&device_index));
    HipDeviceGuard device_guard(device_index);
    void* buffer;
    HIP_CALL(hipMalloc((void**)&buffer, size));
    return (int64_t)buffer;
}

void get_meta_buffer_ipc_handle(int64_t inp_ptr, int64_t out_handle_ptr)
{
    HIP_CALL(hipIpcGetMemHandle((hipIpcMemHandle_t*)out_handle_ptr, (void*)inp_ptr));
}

#endif

// ---- Public collective APIs ----

void all_reduce(fptr_t _fa,
                const aiter_tensor_t& inp,
                const aiter_tensor_t& out,
                bool use_new, bool open_fp8_quant,
                int64_t reg_inp_ptr, int64_t reg_inp_bytes)
{
    // An fp32 out (below): before the guard, whose hipSetDevice aborts on a CPU
    // tensor's device id (-1).
    if(out.dtype() != inp.dtype() && !inp.is_gpu())
        throw std::runtime_error("all_reduce: with an fp32 out, inp must be on a GPU");
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int64_t numel  = inp.numel();
    int64_t data_bytes = numel * inp.element_size();

    void* actual_inp = inp.data_ptr();
    void* actual_out = out.data_ptr();

    // An fp32 out with an fp16 / bf16 inp: the fp32 all-reduce of inp upcast,
    // bit for bit, on the 1-/2-stage upcast kernels
    // (CustomAllreduce::allreduce_upcast), which read the registered input or
    // the copy-in pool and write out directly. open_fp8_quant does not apply,
    // as with an fp32 inp.
    if(out.dtype() != dtype)
    {
        if(out.dtype() != AITER_DTYPE_fp32 ||
           (dtype != AITER_DTYPE_fp16 && dtype != AITER_DTYPE_bf16) || out.numel() != inp.numel())
            throw std::runtime_error("all_reduce: out must match inp's size, and its dtype or, "
                                     "for an fp16 / bf16 inp, fp32");
        if(!use_new)
            throw std::runtime_error("all_reduce: an fp32 out with an fp16 / bf16 inp needs use_new");
        if(out.device_id != inp.device_id)
            throw std::runtime_error("all_reduce: an fp32 out must be on inp's device");
        if(numel > std::numeric_limits<int>::max())
            throw std::runtime_error("all_reduce: an fp32 out takes at most INT_MAX elements");
        // the kernels and the copy into the pool read inp densely
        if(!inp.is_contiguous())
            throw std::runtime_error("all_reduce: with an fp32 out, inp must be contiguous");
        if(!out.is_contiguous())
            throw std::runtime_error("all_reduce: an fp32 out must be contiguous");
        if(reinterpret_cast<uintptr_t>(actual_out) % 16 != 0)
            throw std::runtime_error("all_reduce: an fp32 out must be 16B aligned");
        auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
        fa->check_upcast(numel);
        if(reg_inp_ptr == 0)
        {
            // inp is registered: every rank loads it in place (aiter::bytes_overlap)
            if(reinterpret_cast<uintptr_t>(actual_inp) % aiter::kUpcastLoadBytes != 0)
                throw std::runtime_error("all_reduce: a registered inp with an fp32 out must be " +
                                         std::to_string(aiter::kUpcastLoadBytes) + "B aligned");
            if(aiter::bytes_overlap(actual_inp, data_bytes, actual_out, numel * sizeof(float)))
                throw std::runtime_error(
                    "all_reduce: an fp32 out must not overlap a registered inp");
        }
        else if(data_bytes > reg_inp_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        // As the fused op, nothing to launch for no elements: a grid of 0 blocks
        // fails, and the next launch would report it.
        if(numel == 0)
            return;
        if(reg_inp_ptr != 0)
        {
            HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                    hipMemcpyDeviceToDevice, stream));
            actual_inp = (void*)reg_inp_ptr;
        }
        auto* out32 = reinterpret_cast<opus::fp32_t*>(actual_out);
        if(dtype == AITER_DTYPE_fp16)
            fa->allreduce_upcast<opus::fp16_t>(
                stream, reinterpret_cast<opus::fp16_t*>(actual_inp), out32, numel);
        else
            fa->allreduce_upcast<opus::bf16_t>(
                stream, reinterpret_cast<opus::bf16_t*>(actual_inp), out32, numel);
        return;
    }

    // reg_inp_ptr == 0 means the input tensor itself is IPC-registered
    // (graph mode), so the write-mode kernel can directly write to peer
    // GPUs via IPC-registered output buffers.  In eager mode (reg_inp_ptr
    // != 0) the output is not IPC-registered, kernel uses temp-buffer path.
    bool is_broadcast_reg_outptr = (reg_inp_ptr == 0);

    // The lamport kernels read only this rank's input, so the copy into the
    // registered pool is skipped for the messages they take.
    if(reg_inp_ptr != 0 &&
       !lamportSkipsCopyIn(_fa, actual_inp, dtype, numel, use_new, open_fp8_quant))
    {
        if(data_bytes > reg_inp_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_inp_ptr, actual_inp, data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        actual_inp = (void*)reg_inp_ptr;
    }

    _all_reduce(_fa, actual_inp, actual_out, numel, dtype,
                use_new, open_fp8_quant, is_broadcast_reg_outptr);
}

void all_reduce_add(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& addend,
                    const aiter_tensor_t& out,
                    bool use_new, bool open_fp8_quant,
                    int64_t reg_inp_ptr, int64_t reg_inp_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    if(addend.dtype() != inp.dtype() || addend.numel() != inp.numel() ||
       out.dtype() != inp.dtype() || out.numel() != inp.numel())
        throw std::runtime_error(
            "all_reduce_add: addend and out must match inp dtype and numel");
    if(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 != 0 ||
       reinterpret_cast<uintptr_t>(addend.data_ptr()) % 16 != 0)
        throw std::runtime_error("all_reduce_add: inp and addend must be 16-byte aligned");
    // The registered input buffer stages inp + addend for the paths without a
    // fused add, so it is required even when inp is registered.
    if(reg_inp_ptr == 0)
        throw std::runtime_error("all_reduce_add: requires the registered input buffer");
    if(inp.numel() * inp.element_size() > reg_inp_bytes)
        throw std::runtime_error("registered buffer is too small to contain the input");

    _all_reduce(_fa, inp.data_ptr(), out.data_ptr(), inp.numel(), inp.dtype(),
                use_new, open_fp8_quant, /*is_broadcast_reg_outptr=*/false,
                addend.data_ptr(), (void*)reg_inp_ptr);
}

bool all_reduce_one_shot(fptr_t _fa, const aiter_tensor_t& inp, bool registered_input)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    // Same broadcast flag as all_reduce -> _all_reduce (bf16 never broadcasts).
    bool is_broadcast_reg_outptr = registered_input && inp.dtype() != AITER_DTYPE_bf16;
    return fa->runs_one_shot(inp.numel() * inp.element_size(), inp.element_size(),
                             is_broadcast_reg_outptr);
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

void all_gather_reg(fptr_t _fa,
                    const aiter_tensor_t& inp,
                    const aiter_tensor_t& out,
                    int64_t dim)
{
    HipDeviceGuard device_guard(inp.device_id);
    int64_t last_dim_size = inp.size(-1);
    _all_gather(_fa, inp.data_ptr(), out.data_ptr(), inp.numel(), inp.dtype(),
                last_dim_size, dim);
}

void all_gather_lastdim_add(fptr_t _fa,
                            const aiter_tensor_t& inp,
                            const aiter_tensor_t& out,
                            const aiter_tensor_t& add_b,
                            std::optional<aiter_tensor_t> add_c,
                            int64_t reg_ptr,
                            int64_t reg_bytes)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(inp.dtype() != AITER_DTYPE_bf16 && inp.dtype() != AITER_DTYPE_fp16)
        throw std::runtime_error("all_gather_lastdim_add supports bfloat16 and float16 only");
    if(inp.dim() != 2 || !inp.is_contiguous())
        throw std::runtime_error("all_gather_lastdim_add needs a contiguous 2D inp");
    if(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 != 0)
        throw std::runtime_error("all_gather_lastdim_add: inp must be 16-byte aligned");
    int64_t rows = inp.size(0);
    int64_t last_dim_size = inp.size(-1);
    auto check_full = [&](const aiter_tensor_t& t, const char* name) {
        if(t.dim() != 2 || t.size(0) != rows || t.size(1) != last_dim_size * fa->world_size_ ||
           t.dtype() != inp.dtype() || t.device_id != inp.device_id || !t.is_contiguous())
            throw std::runtime_error(std::string("all_gather_lastdim_add: ") + name +
                                     " must be contiguous [rows, n * world_size] with inp's "
                                     "dtype and device");
        if(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 != 0)
            throw std::runtime_error(std::string("all_gather_lastdim_add: ") + name +
                                     " must be 16-byte aligned");
    };
    check_full(out, "out");
    check_full(add_b, "add_b");
    if(add_c.has_value())
        check_full(*add_c, "add_c");
    if(inp.numel() == 0)
        return;
    if(out.data_ptr() == add_b.data_ptr() ||
       (add_c.has_value() && out.data_ptr() == add_c->data_ptr()))
        throw std::runtime_error("all_gather_lastdim_add: out must not alias add_b or add_c");
    void* src = inp.data_ptr();
    if(reg_ptr != 0)
    {
        // unregistered input: stage it into the registered pool first
        int64_t data_bytes = inp.numel() * inp.element_size();
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync(
            (void*)reg_ptr, inp.data_ptr(), data_bytes, hipMemcpyDeviceToDevice, stream));
        src = (void*)reg_ptr;
    }
    const void* c = add_c.has_value() ? add_c->data_ptr() : nullptr;
    if(inp.dtype() == AITER_DTYPE_bf16)
        fa->dispatchAllGatherLastDimAdd<opus::bf16_t>(
            stream,
            reinterpret_cast<opus::bf16_t*>(src),
            reinterpret_cast<opus::bf16_t*>(out.data_ptr()),
            inp.numel(),
            last_dim_size,
            reinterpret_cast<const opus::bf16_t*>(add_b.data_ptr()),
            reinterpret_cast<const opus::bf16_t*>(c));
    else
        fa->dispatchAllGatherLastDimAdd<opus::fp16_t>(
            stream,
            reinterpret_cast<opus::fp16_t*>(src),
            reinterpret_cast<opus::fp16_t*>(out.data_ptr()),
            inp.numel(),
            last_dim_size,
            reinterpret_cast<const opus::fp16_t*>(add_b.data_ptr()),
            reinterpret_cast<const opus::fp16_t*>(c));
}

void all_gather_unreg(fptr_t _fa,
                      const aiter_tensor_t& inp,
                      int64_t reg_buffer,
                      const aiter_tensor_t& out,
                      int64_t reg_bytes,
                      int64_t dim)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    int64_t data_bytes = inp.numel() * inp.element_size();
    int64_t last_dim_size = inp.size(-1);

    if(data_bytes > reg_bytes)
        throw std::runtime_error("registered buffer is too small to contain the input");
    if(data_bytes != 0)
    {
        HIP_CALL(hipMemcpyAsync(
            (void*)reg_buffer, inp.data_ptr(), data_bytes, hipMemcpyDeviceToDevice, stream));
    }
    _all_gather(_fa, (void*)reg_buffer, out.data_ptr(), inp.numel(), inp.dtype(),
                last_dim_size, dim);
}

void all_gatherv(fptr_t _fa,
                 std::vector<aiter_tensor_t> const& inps,
                 std::vector<aiter_tensor_t> const& outs,
                 std::vector<int64_t> const& sizes,
                 int64_t reg_buffer,
                 int64_t reg_bytes)
{
    auto fa     = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    const int n = static_cast<int>(inps.size());
    AITER_CHECK(n == static_cast<int>(outs.size()), "all_gatherv needs one output per input");
    AITER_CHECK(0 < n && n <= aiter::kAllGatherVMax,
                "all_gatherv takes 1 to ",
                aiter::kAllGatherVMax,
                " tensors");
    AITER_CHECK(static_cast<int>(sizes.size()) == fa->world_size_,
                "all_gatherv needs one size per rank");
    int64_t total_rows = 0, max_rows = 0;
    for(int64_t s : sizes)
    {
        total_rows += s;
        max_rows = std::max(max_rows, s);
    }
    AITER_CHECK(total_rows > 0, "all_gatherv needs at least one row");
    HipDeviceGuard device_guard(outs[0].device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();

    void* in_ptrs[aiter::kAllGatherVMax];
    int64_t in_off[aiter::kAllGatherVMax];
    void* out_ptrs[aiter::kAllGatherVMax];
    int64_t row_bytes[aiter::kAllGatherVMax];
    // reg_buffer != 0: the inputs are copied into that registered buffer, each
    // at an offset every rank computes alike (16-byte aligned, `max_rows` rows
    // apart) since peers read it there; otherwise each is read where it is.
    int64_t staged = 0;
    for(int i = 0; i < n; ++i)
    {
        AITER_CHECK(inps[i].size(0) == sizes[fa->rank_],
                    "all_gatherv input rows differ from this rank's size");
        row_bytes[i] = outs[i].numel() * outs[i].element_size() / total_rows;
        out_ptrs[i]  = outs[i].data_ptr();
        if(reg_buffer == 0)
        {
            in_ptrs[i] = inps[i].data_ptr();
            in_off[i]  = 0;
            continue;
        }
        const int64_t slot = (max_rows * row_bytes[i] + 15) / 16 * 16;
        if(staged + slot > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the inputs");
        const int64_t bytes = inps[i].numel() * inps[i].element_size();
        if(bytes > 0)
            HIP_CALL(hipMemcpyAsync(reinterpret_cast<uint8_t*>(reg_buffer) + staged,
                                    inps[i].data_ptr(),
                                    bytes,
                                    hipMemcpyDeviceToDevice,
                                    stream));
        in_ptrs[i] = reinterpret_cast<void*>(reg_buffer);
        in_off[i]  = staged;
        staged += slot;
    }
    fa->dispatchAllGatherV(stream, n, in_ptrs, in_off, out_ptrs, row_bytes, sizes.data());
}

// Checks the caller's buffers before a fused AR+RMSNorm launch: the
// dispatcher casts every buffer by inp's dtype, on inp's device, and the
// kernels address them as dense rows, writing out_rows rows of out_n to out
// and m rows of n to res_out, and reading m rows of n from res_inp when
// read_res_inp.
static void _check_fused_ar_rms_buffers(const char* op,
                                        const aiter_tensor_t& inp,
                                        const aiter_tensor_t& res_inp,
                                        const aiter_tensor_t& res_out,
                                        const aiter_tensor_t& out,
                                        const aiter_tensor_t& w,
                                        int64_t m,
                                        int64_t n,
                                        int64_t out_n,
                                        int64_t out_rows,
                                        bool read_res_inp)
{
    auto fail = [op](const std::string& what) {
        throw std::runtime_error(std::string(op) + ": " + what);
    };
    if(static_cast<int64_t>(out.numel()) < out_rows * out_n)
        fail("out is smaller than the rows the kernel writes");
    if(static_cast<int64_t>(res_out.numel()) < m * n)
        fail("res_out must hold every input row");
    if(read_res_inp && static_cast<int64_t>(res_inp.numel()) < m * n)
        fail("res_inp must hold every input row");
    for(auto [t, name] : {std::pair{&out, "out"},
                          std::pair{&res_out, "res_out"},
                          std::pair{&res_inp, "res_inp"},
                          std::pair{&w, "w"}})
    {
        if(t == &res_inp && !read_res_inp)
            continue;
        if(t->dtype() != inp.dtype() || t->device_id != inp.device_id)
            fail(std::string(name) + " must match the input's dtype and device");
        if(!t->is_contiguous())
            fail(std::string(name) + " must be contiguous");
    }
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
                             bool gemma_norm,
                             int64_t num_norm_rows,
                             bool skip_residual)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int input_n = (int)inp.size(-1);
    int n = (int)w.numel();
    int m = (int)(inp.numel() / input_n);
    int out_n = (int)out.size(-1);
    if(input_n != n || out_n != n)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm requires input/output width == weight width; "
            "use fused_allreduce_rmsnorm_pad for padded storage or padded outputs");
    }
    // res_inp is not read when skip_residual is set.
    if((!skip_residual && (int)res_inp.size(-1) != n) || (int)res_out.size(-1) != n)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm requires residual input/output width == weight width");
    }
    // The kernels write the first norm_rows rows of out and all m rows of
    // res_out, and read all m rows of res_inp unless skip_residual.
    const int64_t norm_rows = (num_norm_rows < 0 || num_norm_rows > m) ? m : num_norm_rows;
    _check_fused_ar_rms_buffers("fused allreduce rmsnorm",
                                inp,
                                res_inp,
                                res_out,
                                out,
                                w,
                                m,
                                n,
                                n,
                                norm_rows,
                                !skip_residual);

    if(reg_ptr != 0)
    {
        _copy_input_to_registered_buffer(inp, m, input_n, stream, reg_ptr, reg_bytes);
        _fused_allreduce_rmsnorm(_fa,
                                 (void*)reg_ptr,
                                 res_inp.data_ptr(),
                                 res_out.data_ptr(),
                                 out.data_ptr(),
                                 nullptr,
                                 w.data_ptr(),
                                 dtype,
                                 (float)eps,
                                 m,
                                 input_n,
                                 n,
                                 out_n,
                                 use_1stage,
                                 gemma_norm,
                                 nullptr,
                                 (int)num_norm_rows,
                                 skip_residual);
    }
    else
    {
        _fused_allreduce_rmsnorm(_fa,
                                 inp.data_ptr(),
                                 res_inp.data_ptr(),
                                 res_out.data_ptr(),
                                 out.data_ptr(),
                                 nullptr,
                                 w.data_ptr(),
                                 dtype,
                                 (float)eps,
                                 m,
                                 input_n,
                                 n,
                                 out_n,
                                 use_1stage,
                                 gemma_norm,
                                 nullptr,
                                 (int)num_norm_rows,
                                 skip_residual);
    }
}

void fused_allreduce_rmsnorm_pad(fptr_t _fa,
                                 const aiter_tensor_t& inp,
                                 const aiter_tensor_t& res_inp,
                                 const aiter_tensor_t& res_out,
                                 const aiter_tensor_t& out,
                                 const aiter_tensor_t& w,
                                 double eps,
                                 int64_t reg_ptr, int64_t reg_bytes,
                                 bool use_1stage,
                                 bool gemma_norm)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int input_n = (int)inp.size(-1);
    int n = (int)w.numel();
    int m = (int)(inp.numel() / input_n);
    int out_n = (int)out.size(-1);
    if(input_n < n)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm pad requires input width >= weight width");
    }
    if((int)res_inp.size(-1) != n || (int)res_out.size(-1) != n)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm pad requires residual input/output width == weight width");
    }
    // The pad kernels write every row of out and res_out.
    _check_fused_ar_rms_buffers(
        "fused allreduce rmsnorm pad", inp, res_inp, res_out, out, w, m, n, out_n, m, true);

    if(reg_ptr != 0)
    {
        _copy_input_to_registered_buffer(inp, m, input_n, stream, reg_ptr, reg_bytes);
        _fused_allreduce_rmsnorm(_fa,
                                 (void*)reg_ptr, res_inp.data_ptr(), res_out.data_ptr(),
                                 out.data_ptr(), nullptr, w.data_ptr(),
                                 dtype, (float)eps, m, input_n, n, out_n, use_1stage, gemma_norm);
    }
    else
    {
        _fused_allreduce_rmsnorm(_fa,
                                 inp.data_ptr(), res_inp.data_ptr(), res_out.data_ptr(),
                                 out.data_ptr(), nullptr, w.data_ptr(),
                                 dtype, (float)eps, m, input_n, n, out_n, use_1stage, gemma_norm);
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
                                   int64_t reg_ptr, int64_t reg_bytes,
                                   bool use_1stage,
                                   bool gemma_norm,
                                   int64_t bf16_out_ptr)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int input_n = (int)inp.size(-1);
    int n = (int)w.numel();
    int m = (int)(inp.numel() / input_n);
    if(input_n != n)
    {
        throw std::runtime_error(
            "fused allreduce rmsnorm quant requires input width == weight width");
    }

    // bf16_out_ptr is an opaque data pointer (0 = not requested). When non-zero
    // the kernel also writes the pre-quantization bf16/fp16 normed output, used
    // by v32 DSA models (e.g. GLM-5.2) whose indexer GEMMs consume bf16.
    void* bf16_out = reinterpret_cast<void*>(bf16_out_ptr);

    if(reg_ptr != 0)
    {
        _copy_input_to_registered_buffer(inp, m, input_n, stream, reg_ptr, reg_bytes);
        _fused_allreduce_rmsnorm(_fa,
                                 (void*)reg_ptr, res_inp.data_ptr(), res_out.data_ptr(),
                                 out.data_ptr(), scale_out.data_ptr(), w.data_ptr(),
                                 dtype, (float)eps, m, input_n, n, n, use_1stage, gemma_norm,
                                 bf16_out);
    }
    else
    {
        _fused_allreduce_rmsnorm(_fa,
                                 inp.data_ptr(), res_inp.data_ptr(), res_out.data_ptr(),
                                 out.data_ptr(), scale_out.data_ptr(), w.data_ptr(),
                                 dtype, (float)eps, m, input_n, n, n, use_1stage, gemma_norm,
                                 bf16_out);
    }
}

void fused_allreduce_rmsnorm_quant_per_group(fptr_t _fa,
                                             const aiter_tensor_t& inp,
                                             const aiter_tensor_t& res_inp,
                                             const aiter_tensor_t& res_out,
                                             const aiter_tensor_t& out,
                                             const aiter_tensor_t& scale_out,
                                             const aiter_tensor_t& w,
                                             double eps,
                                             int64_t group_size,
                                             int64_t reg_ptr, int64_t reg_bytes,
                                             bool use_1stage,
                                             int64_t bf16_out_ptr,
                                             bool transpose_scale,
                                             bool gemma_norm)
{
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype     = inp.dtype();
    int64_t numel  = inp.numel();
    int64_t data_bytes = numel * inp.element_size();
    int n = (int)w.numel();
    int m = (int)(numel / w.numel());

    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);

    void* inp_ptr = inp.data_ptr();
    if(reg_ptr != 0)
    {
        _copy_input_to_registered_buffer(inp, m, n, stream, reg_ptr, reg_bytes);
        inp_ptr = (void*)reg_ptr;
    }

    // bf16_out_ptr is an opaque data pointer (0 = not requested). When non-zero
    // the fused kernel writes the pre-quantization bf16/fp16 normed output so
    // GDN-style callers can keep an unquantized view without launching a
    // separate per-group quant kernel.
    void* bf16_out = reinterpret_cast<void*>(bf16_out_ptr);

    switch(dtype)
    {
#if(__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        fa->dispatchFusedAllReduceRMSNormQuantPerGroup<opus::bf16_t, fp8_type>(
            stream,
            reinterpret_cast<opus::bf16_t*>(inp_ptr),
            reinterpret_cast<opus::bf16_t*>(res_inp.data_ptr()),
            reinterpret_cast<opus::bf16_t*>(res_out.data_ptr()),
            reinterpret_cast<fp8_type*>(out.data_ptr()),
            reinterpret_cast<float*>(scale_out.data_ptr()),
            reinterpret_cast<opus::bf16_t*>(w.data_ptr()),
            (float)eps, m, n, (int)group_size, use_1stage,
            reinterpret_cast<opus::bf16_t*>(bf16_out), transpose_scale, gemma_norm);
        break;
    }
#endif
    case AITER_DTYPE_fp16: {
        fa->dispatchFusedAllReduceRMSNormQuantPerGroup<opus::fp16_t, fp8_type>(
            stream,
            reinterpret_cast<opus::fp16_t*>(inp_ptr),
            reinterpret_cast<opus::fp16_t*>(res_inp.data_ptr()),
            reinterpret_cast<opus::fp16_t*>(res_out.data_ptr()),
            reinterpret_cast<fp8_type*>(out.data_ptr()),
            reinterpret_cast<float*>(scale_out.data_ptr()),
            reinterpret_cast<opus::fp16_t*>(w.data_ptr()),
            (float)eps, m, n, (int)group_size, use_1stage,
            reinterpret_cast<opus::fp16_t*>(bf16_out), transpose_scale, gemma_norm);
        break;
    }
    default:
        throw std::runtime_error(
            "fused_allreduce_rmsnorm_quant_per_group only supports float16 and bfloat16");
    }
}

void fused_allreduce_rmsnorm_mxfp4_quant(fptr_t _fa,
                                         const aiter_tensor_t& inp,
                                         const aiter_tensor_t& res_inp,
                                         const aiter_tensor_t& res_out,
                                         const aiter_tensor_t& out,
                                         const aiter_tensor_t& scale_out,
                                         const aiter_tensor_t& w,
                                         double eps,
                                         int64_t reg_ptr, int64_t reg_bytes,
                                         bool use_1stage,
                                         int64_t bf16_out_ptr,
                                         bool gemma_norm,
                                         bool hadamard_rotate)
{
    AITER_CHECK(!hadamard_rotate || get_gpu_arch() == "gfx950",
                __func__,
                " hadamard_rotate requires gfx950 hardware FP4 conversion");
    HipDeviceGuard device_guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto dtype         = inp.dtype();
    int64_t numel      = inp.numel();
    int64_t data_bytes = numel * inp.element_size();
    int n              = (int)w.numel();
    int m              = (int)(numel / w.numel());

    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);

    void* inp_ptr = inp.data_ptr();
    if(reg_ptr != 0)
    {
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_ptr, inp.data_ptr(), data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        inp_ptr = (void*)reg_ptr;
    }

    void* bf16_out = reinterpret_cast<void*>(bf16_out_ptr);

    switch(dtype)
    {
#if(__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        fa->dispatchFusedAllReduceRMSNormQuantMXFP4<opus::bf16_t>(
            stream,
            reinterpret_cast<opus::bf16_t*>(inp_ptr),
            reinterpret_cast<opus::bf16_t*>(res_inp.data_ptr()),
            reinterpret_cast<opus::bf16_t*>(res_out.data_ptr()),
            reinterpret_cast<uint8_t*>(out.data_ptr()),
            reinterpret_cast<uint8_t*>(scale_out.data_ptr()),
            reinterpret_cast<opus::bf16_t*>(w.data_ptr()),
            (float)eps, m, n, use_1stage,
            reinterpret_cast<opus::bf16_t*>(bf16_out), gemma_norm, hadamard_rotate);
        break;
    }
#endif
    case AITER_DTYPE_fp16: {
        fa->dispatchFusedAllReduceRMSNormQuantMXFP4<opus::fp16_t>(
            stream,
            reinterpret_cast<opus::fp16_t*>(inp_ptr),
            reinterpret_cast<opus::fp16_t*>(res_inp.data_ptr()),
            reinterpret_cast<opus::fp16_t*>(res_out.data_ptr()),
            reinterpret_cast<uint8_t*>(out.data_ptr()),
            reinterpret_cast<uint8_t*>(scale_out.data_ptr()),
            reinterpret_cast<opus::fp16_t*>(w.data_ptr()),
            (float)eps, m, n, use_1stage,
            reinterpret_cast<opus::fp16_t*>(bf16_out), gemma_norm, hadamard_rotate);
        break;
    }
    default:
        throw std::runtime_error(
            "fused_allreduce_rmsnorm_mxfp4_quant only supports float16 and bfloat16");
    }
}

void fused_qknorm_allreduce(fptr_t _fa,
                            const aiter_tensor_t& qkv_in,
                            const aiter_tensor_t& q_w,
                            const aiter_tensor_t& k_w,
                            const aiter_tensor_t& q_out,
                            const aiter_tensor_t& k_out,
                            const aiter_tensor_t& v_out,
                            double eps,
                            int64_t reg_ptr,
                            int64_t reg_bytes)
{
    HipDeviceGuard device_guard(qkv_in.device_id);
    hipStream_t stream   = aiter::getCurrentHIPStream();
    auto dtype           = qkv_in.dtype();
    int64_t hidden_dim_q = q_w.numel();
    int64_t hidden_dim_k = k_w.numel();
    int64_t token_num    = qkv_in.size(0);
    int64_t hidden_dim_v = qkv_in.size(1) - (hidden_dim_q + hidden_dim_k);
    auto fa              = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int64_t data_bytes   = qkv_in.numel() * qkv_in.element_size();
    void* inp_ptr        = qkv_in.data_ptr();

    if(reg_ptr != 0)
    {
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_ptr, qkv_in.data_ptr(), data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        inp_ptr = (void*)reg_ptr;
    }

#define DISPATCH_AR_FUSION(DTYPE)                                                           \
    {                                                                                       \
        fa->dispatchFusedQKNormAllReduce<DTYPE, false>(stream,                              \
                                                reinterpret_cast<DTYPE*>(inp_ptr),          \
                                                reinterpret_cast<DTYPE*>(q_w.data_ptr()),   \
                                                reinterpret_cast<DTYPE*>(k_w.data_ptr()),   \
                                                reinterpret_cast<DTYPE*>(q_out.data_ptr()), \
                                                reinterpret_cast<DTYPE*>(k_out.data_ptr()), \
                                                reinterpret_cast<DTYPE*>(v_out.data_ptr()), \
                                                token_num,                                  \
                                                hidden_dim_q,                               \
                                                hidden_dim_k,                               \
                                                hidden_dim_v,                               \
                                                eps,                                        \
                                                nullptr,                                    \
                                                nullptr,                                    \
                                                0,                                          \
                                                0);                                         \
    }

    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        DISPATCH_AR_FUSION(opus::fp32_t)
        break;
    }
    case AITER_DTYPE_fp16: {
        DISPATCH_AR_FUSION(opus::fp16_t)
        break;
    }
#if(__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        DISPATCH_AR_FUSION(opus::bf16_t)
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
    }
#undef DISPATCH_AR_FUSION
}

void fused_qknorm_allreduce_rope(fptr_t _fa,
                                 const aiter_tensor_t& qkv_in,
                                 const aiter_tensor_t& q_w,
                                 const aiter_tensor_t& k_w,
                                 const aiter_tensor_t& q_out,
                                 const aiter_tensor_t& k_out,
                                 const aiter_tensor_t& v_out,
                                 const aiter_tensor_t& cos_sin_cache,
                                 const aiter_tensor_t& position_ids,
                                 int64_t head_dim,
                                 int64_t rotary_dim,
                                 double eps,
                                 int64_t reg_ptr,
                                 int64_t reg_bytes)
{
    HipDeviceGuard device_guard(qkv_in.device_id);
    hipStream_t stream   = aiter::getCurrentHIPStream();
    auto dtype           = qkv_in.dtype();
    int64_t hidden_dim_q = q_w.numel();
    int64_t hidden_dim_k = k_w.numel();
    int64_t token_num    = qkv_in.size(0);
    int64_t hidden_dim_v = qkv_in.size(1) - (hidden_dim_q + hidden_dim_k);
    auto fa              = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    int64_t data_bytes   = qkv_in.numel() * qkv_in.element_size();
    void* inp_ptr        = qkv_in.data_ptr();

    if(qkv_in.dtype() != cos_sin_cache.dtype())
        throw std::runtime_error("fused_qknorm_allreduce_rope requires cos_sin_cache dtype to match qkv_in dtype");
    if(position_ids.dtype() != AITER_DTYPE_i64)
        throw std::runtime_error("fused_qknorm_allreduce_rope requires int64 position_ids");
    if(cos_sin_cache.dim() != 2 || cos_sin_cache.size(1) < rotary_dim)
        throw std::runtime_error("fused_qknorm_allreduce_rope expects cos_sin_cache shape [max_pos, rotary_dim]");

    if(reg_ptr != 0)
    {
        if(data_bytes > reg_bytes)
            throw std::runtime_error("registered buffer is too small to contain the input");
        HIP_CALL(hipMemcpyAsync((void*)reg_ptr, qkv_in.data_ptr(), data_bytes,
                                hipMemcpyDeviceToDevice, stream));
        inp_ptr = (void*)reg_ptr;
    }

#define DISPATCH_AR_ROPE_FUSION(DTYPE)                                                               \
    {                                                                                                \
        fa->dispatchFusedQKNormAllReduce<DTYPE, true>(stream,                                        \
                                                reinterpret_cast<DTYPE*>(inp_ptr),                   \
                                                reinterpret_cast<DTYPE*>(q_w.data_ptr()),            \
                                                reinterpret_cast<DTYPE*>(k_w.data_ptr()),            \
                                                reinterpret_cast<DTYPE*>(q_out.data_ptr()),          \
                                                reinterpret_cast<DTYPE*>(k_out.data_ptr()),          \
                                                reinterpret_cast<DTYPE*>(v_out.data_ptr()),          \
                                                token_num,                                           \
                                                hidden_dim_q,                                        \
                                                hidden_dim_k,                                        \
                                                hidden_dim_v,                                        \
                                                eps,                                                 \
                                                reinterpret_cast<DTYPE*>(cos_sin_cache.data_ptr()),  \
                                                reinterpret_cast<int64_t*>(position_ids.data_ptr()), \
                                                head_dim,                                            \
                                                rotary_dim);                                         \
    }

    switch(dtype)
    {
    case AITER_DTYPE_fp32: {
        DISPATCH_AR_ROPE_FUSION(opus::fp32_t)
        break;
    }
    case AITER_DTYPE_fp16: {
        DISPATCH_AR_ROPE_FUSION(opus::fp16_t)
        break;
    }
#if(__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case AITER_DTYPE_bf16: {
        DISPATCH_AR_ROPE_FUSION(opus::bf16_t)
        break;
    }
#endif
    default:
        throw std::runtime_error("custom allreduce rope only supports float32, float16 and bfloat16");
    }
#undef DISPATCH_AR_ROPE_FUSION
}

} // namespace aiter
