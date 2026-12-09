// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1201 paged causal prefill attention. Device code lives in
// paged_prefill_gfx1201_kernel.h and is only compiled for gfx1201; other
// targets get trapping stubs and the Python wrapper never routes them here.

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "paged_prefill_gfx1201.h"
#include "paged_prefill_gfx1201_kernel.h"

namespace {

namespace ppk = pp_gfx1201;

template <bool Q_INT8>
__global__ __launch_bounds__(ppk::NW * 32) void paged_prefill_gfx1201_kernel(ppk::Params P)
{
#if defined(__gfx1201__)
    ppk::fwd_body<Q_INT8>(P);
#else
    __builtin_trap();
#endif
}

__global__ __launch_bounds__(256) void paged_prefill_gfx1201_dequant_kernel(ppk::DequantParams P)
{
#if defined(__gfx1201__)
    ppk::dequant_body(P);
#else
    __builtin_trap();
#endif
}

int log2_exact(int64_t x)
{
    int s = 0;
    while((int64_t(1) << s) < x)
        ++s;
    return (int64_t(1) << s) == x ? s : -1;
}

} // namespace

namespace aiter {

void paged_prefill_gfx1201_fwd(aiter_tensor_t& q,
                               aiter_tensor_t& k_cache,
                               aiter_tensor_t& v_cache,
                               aiter_tensor_t& out,
                               aiter_tensor_t& cu_seqlens_q,
                               aiter_tensor_t& seqused_k,
                               aiter_tensor_t& block_table,
                               float softmax_scale,
                               float q_scale)
{
    AITER_CHECK(q.is_gpu() && k_cache.is_gpu() && v_cache.is_gpu() && out.is_gpu(),
                "tensors must be on GPU");
    const bool q_int8 = q.dtype() == AITER_DTYPE_i8;
    AITER_CHECK(q_int8 || q.dtype() == AITER_DTYPE_bf16, "q must be BF16 or INT8");
    AITER_CHECK(k_cache.dtype() == AITER_DTYPE_bf16 && v_cache.dtype() == AITER_DTYPE_bf16,
                "k_cache/v_cache must be BF16");
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16, "out must be BF16");
    AITER_CHECK(cu_seqlens_q.dtype() == AITER_DTYPE_i32 && seqused_k.dtype() == AITER_DTYPE_i32 &&
                    block_table.dtype() == AITER_DTYPE_i32,
                "cu_seqlens_q/seqused_k/block_table must be INT32");
    AITER_CHECK(q.dim() == 3 && out.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4,
                "q/out must be [tokens, heads, 128], caches [blocks, page, kv_heads, 128]");
    AITER_CHECK(q.size(2) == ppk::D && k_cache.size(3) == ppk::D && v_cache.size(3) == ppk::D &&
                    out.size(2) == ppk::D,
                "head size must be 128");
    AITER_CHECK(out.size(0) == q.size(0) && out.size(1) == q.size(1), "out shape mismatch");
    AITER_CHECK(q.stride(2) == 1 && out.stride(2) == 1 && k_cache.stride(3) == 1 &&
                    v_cache.stride(3) == 1,
                "last dimension must be contiguous");
    AITER_CHECK(k_cache.size(0) == v_cache.size(0) && k_cache.size(1) == v_cache.size(1) &&
                    k_cache.size(2) == v_cache.size(2),
                "k_cache/v_cache shape mismatch");
    const int hq  = static_cast<int>(q.size(1));
    const int hkv = static_cast<int>(k_cache.size(2));
    AITER_CHECK(hkv > 0 && hq % hkv == 0, "query heads must be a multiple of kv heads");
    const int page_shift = log2_exact(k_cache.size(1));
    AITER_CHECK(page_shift >= 6, "page size must be a power of two >= 64");
    const int num_seqs = static_cast<int>(seqused_k.size(0));
    AITER_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.size(0) == num_seqs + 1,
                "cu_seqlens_q must have num_seqs + 1 entries");
    AITER_CHECK(block_table.dim() == 2 && block_table.size(0) == num_seqs &&
                    block_table.stride(1) == 1,
                "block_table must be [num_seqs, pages] with unit last stride");
    const int64_t tokens = q.size(0);
    AITER_CHECK(
        ((q.stride(0) | q.stride(1)) * q.element_size()) % (q_int8 ? 8 : 16) == 0 &&
            ((out.stride(0) | out.stride(1)) * 2) % 16 == 0 &&
            ((k_cache.stride(1) | k_cache.stride(2) | v_cache.stride(1) | v_cache.stride(2)) * 2) %
                    16 ==
                0 &&
            reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 16 == 0,
        "16-byte aligned rows are required");
    AITER_CHECK(k_cache.stride(1) * (int64_t(ppk::KT) - 1) * 2 + ppk::D * 2 < (int64_t(1) << 31) &&
                    v_cache.stride(1) * (int64_t(ppk::KT) - 1) * 2 + ppk::D * 2 <
                        (int64_t(1) << 31),
                "token stride too large for 32-bit tile offsets");
    if(tokens == 0 || num_seqs == 0)
        return;

    ppk::Params P{};
    P.q             = q.data_ptr();
    P.k             = k_cache.data_ptr();
    P.v             = v_cache.data_ptr();
    P.out           = out.data_ptr();
    P.cu_seqlens_q  = reinterpret_cast<const int*>(cu_seqlens_q.data_ptr());
    P.seqused_k     = reinterpret_cast<const int*>(seqused_k.data_ptr());
    P.block_table   = reinterpret_cast<const int*>(block_table.data_ptr());
    P.q_stride_tok  = q.stride(0);
    P.q_stride_head = q.stride(1);
    P.o_stride_tok  = out.stride(0);
    P.o_stride_head = out.stride(1);
    P.k_stride_blk  = k_cache.stride(0);
    P.k_stride_tok  = k_cache.stride(1);
    P.k_stride_head = k_cache.stride(2);
    P.v_stride_blk  = v_cache.stride(0);
    P.v_stride_tok  = v_cache.stride(1);
    P.v_stride_head = v_cache.stride(2);
    P.bt_stride     = static_cast<int>(block_table.stride(0));
    P.num_seqs      = num_seqs;
    P.num_heads_q   = hq;
    P.num_heads_kv  = hkv;
    P.page_shift    = page_shift;
    P.num_q_blocks  = static_cast<int>(tokens / ppk::BM + num_seqs);
    P.scale_log2    = softmax_scale * 1.4426950408889634f;
    P.q_scale       = q_scale;

    HipDeviceGuard device_guard(q.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>(P.num_q_blocks) * hq);
    const dim3 block(ppk::NW * 32);
    if(q_int8)
        hipLaunchKernelGGL(paged_prefill_gfx1201_kernel<true>, grid, block, 0, stream, P);
    else
        hipLaunchKernelGGL(paged_prefill_gfx1201_kernel<false>, grid, block, 0, stream, P);
    HIP_CALL_LAUNCH(hipGetLastError());
}

void paged_prefill_gfx1201_dequant_kv(aiter_tensor_t& k_cache,
                                      aiter_tensor_t& v_cache,
                                      aiter_tensor_t& k_scale,
                                      aiter_tensor_t& v_scale,
                                      aiter_tensor_t& k_out,
                                      aiter_tensor_t& v_out)
{
    AITER_CHECK(k_cache.dtype() == AITER_DTYPE_i8 && v_cache.dtype() == AITER_DTYPE_i8,
                "k_cache/v_cache must be INT8");
    AITER_CHECK(k_out.dtype() == AITER_DTYPE_bf16 && v_out.dtype() == AITER_DTYPE_bf16,
                "outputs must be BF16");
    AITER_CHECK(k_scale.dtype() == AITER_DTYPE_fp32 && v_scale.dtype() == AITER_DTYPE_fp32,
                "scales must be FP32");
    AITER_CHECK(k_cache.dim() == 4 && k_cache.size(3) == ppk::D && k_cache.stride(3) == 1,
                "caches must be [blocks, page, kv_heads, 128] views");
    const int hkv = static_cast<int>(k_cache.size(2));
    AITER_CHECK(k_scale.is_contiguous() && v_scale.is_contiguous() &&
                    k_scale.numel() == static_cast<size_t>(hkv) * ppk::D &&
                    v_scale.numel() == static_cast<size_t>(hkv) * ppk::D,
                "scales must be contiguous [kv_heads, 128]");
    for(int d = 0; d < 4; ++d)
        AITER_CHECK(v_cache.size(d) == k_cache.size(d) && v_cache.stride(d) == k_cache.stride(d) &&
                        k_out.stride(d) == k_cache.stride(d) &&
                        v_out.stride(d) == k_cache.stride(d) && k_out.size(d) == k_cache.size(d) &&
                        v_out.size(d) == k_cache.size(d),
                    "caches and outputs must share shape and strides");
    // dense storage: the strides are a permutation of a packed layout with D innermost
    int64_t span = 1;
    for(int d = 0; d < 4; ++d)
        span += (k_cache.size(d) - 1) * k_cache.stride(d);
    AITER_CHECK(static_cast<size_t>(span) == k_cache.numel() && k_cache.numel() % 16 == 0,
                "caches must be dense in memory");
    const int64_t n16 = static_cast<int64_t>(k_cache.numel()) / 16;
    if(n16 == 0)
        return;
    ppk::DequantParams P{};
    P.src[0]       = reinterpret_cast<const int8_t*>(k_cache.data_ptr());
    P.src[1]       = reinterpret_cast<const int8_t*>(v_cache.data_ptr());
    P.scale[0]     = reinterpret_cast<const float*>(k_scale.data_ptr());
    P.scale[1]     = reinterpret_cast<const float*>(v_scale.data_ptr());
    P.dst[0]       = reinterpret_cast<__bf16*>(k_out.data_ptr());
    P.dst[1]       = reinterpret_cast<__bf16*>(v_out.data_ptr());
    P.n16          = n16;
    P.stride_head  = k_cache.stride(2);
    P.num_heads_kv = hkv;

    HipDeviceGuard device_guard(k_cache.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>((n16 + 255) / 256), 2);
    hipLaunchKernelGGL(paged_prefill_gfx1201_dequant_kernel, grid, dim3(256), 0, stream, P);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
