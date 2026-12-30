// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1201 paged causal prefill attention. Device code lives in
// paged_prefill_gfx1201_kernel.h and is only compiled for gfx1201; other
// targets get trapping stubs and the Python wrapper never routes them here.

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "gfx1201_attention_layout.cuh"
#include "paged_prefill_gfx1201.h"
#include "paged_prefill_gfx1201_kernel.h"

namespace {

namespace ppk = pp_gfx1201;

template <bool Q_INT8, typename QOffset>
__global__ __launch_bounds__(ppk::NW * 32) void paged_prefill_gfx1201_kernel(ppk::Params P)
{
#if defined(__gfx1201__)
    ppk::fwd_body<Q_INT8, QOffset>(P);
#else
    __builtin_trap();
#endif
}

template <bool STRIDED>
__global__ __launch_bounds__(256) void paged_prefill_gfx1201_dequant_kernel(ppk::DequantParams P)
{
#if defined(__gfx1201__)
    ppk::dequant_body<STRIDED>(P);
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
    AITER_CHECK(q.is_gpu() && k_cache.device_id == q.device_id &&
                    v_cache.device_id == q.device_id && out.device_id == q.device_id &&
                    cu_seqlens_q.device_id == q.device_id && seqused_k.device_id == q.device_id &&
                    block_table.device_id == q.device_id,
                "q, K/V caches, out and sequence metadata must be on the same GPU");
    const bool q_int8 = q.dtype() == AITER_DTYPE_i8;
    AITER_CHECK(q_int8 || q.dtype() == AITER_DTYPE_bf16, "q must be BF16 or INT8");
    AITER_CHECK(k_cache.dtype() == AITER_DTYPE_bf16 && v_cache.dtype() == AITER_DTYPE_bf16,
                "k_cache/v_cache must be BF16");
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16, "out must be BF16");
    const bool q_offsets_i64 = cu_seqlens_q.dtype() == AITER_DTYPE_i64;
    AITER_CHECK(q_offsets_i64 || cu_seqlens_q.dtype() == AITER_DTYPE_i32,
                "cu_seqlens_q must be INT32 or INT64");
    AITER_CHECK(seqused_k.dtype() == AITER_DTYPE_i32 && block_table.dtype() == AITER_DTYPE_i32,
                "seqused_k/block_table must be INT32");
    AITER_CHECK(q.dim() == 3 && out.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4,
                "q/out must be [tokens, heads, 128], caches [blocks, page, kv_heads, 128]");
    AITER_CHECK(q.size(2) == ppk::D && k_cache.size(3) == ppk::D && v_cache.size(3) == ppk::D &&
                    out.size(2) == ppk::D,
                "head size must be 128");
    AITER_CHECK(out.size(0) == q.size(0) && out.size(1) == q.size(1), "out shape mismatch");
    AITER_CHECK(output_rows_disjoint(out), "out must have non-overlapping rows");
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
    AITER_CHECK(page_shift >= 5, "page size must be a power of two >= 32");
    AITER_CHECK(softmax_scale > 0.f && softmax_scale < __builtin_inff(),
                "softmax_scale must be positive and finite");
    AITER_CHECK(seqused_k.dim() == 1 && seqused_k.is_contiguous(),
                "seqused_k must be a contiguous one-dimensional tensor");
    const int num_seqs = static_cast<int>(seqused_k.size(0));
    AITER_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.is_contiguous() &&
                    cu_seqlens_q.size(0) == num_seqs + 1,
                "cu_seqlens_q must be a contiguous vector of length num_seqs + 1");
    AITER_CHECK(block_table.dim() == 2 && block_table.size(0) == num_seqs &&
                    block_table.stride(1) == 1,
                "block_table must be [num_seqs, pages] with unit last stride");
    const int64_t tokens = q.size(0);
    AITER_CHECK(
        ((q.stride(0) | q.stride(1)) * q.element_size()) % (q_int8 ? 8 : 16) == 0 &&
            ((out.stride(0) | out.stride(1)) * 2) % 16 == 0 &&
            (k_cache.stride(0) | v_cache.stride(0)) % 8 == 0 &&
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
    AITER_CHECK(tokens == 0 || num_seqs > 0, "nonempty query tokens require sequence metadata");
    if(tokens == 0 || hq == 0)
        return;
    AITER_CHECK(k_cache.size(0) > 0, "nonempty queries require at least one physical cache page");

    ppk::Params P{};
    P.q             = q.data_ptr();
    P.k             = k_cache.data_ptr();
    P.v             = v_cache.data_ptr();
    P.out           = out.data_ptr();
    P.cu_seqlens_q  = cu_seqlens_q.data_ptr();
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
    auto launch = [&](auto offset_type) {
        using QOffset = decltype(offset_type);
        if(q_int8)
            hipLaunchKernelGGL(
                (paged_prefill_gfx1201_kernel<true, QOffset>), grid, block, 0, stream, P);
        else
            hipLaunchKernelGGL(
                (paged_prefill_gfx1201_kernel<false, QOffset>), grid, block, 0, stream, P);
    };
    if(q_offsets_i64)
        launch(int64_t{});
    else
        launch(int32_t{});
    HIP_CALL_LAUNCH(hipGetLastError());
}

void paged_prefill_gfx1201_dequant_kv(aiter_tensor_t& k_cache,
                                      aiter_tensor_t& v_cache,
                                      aiter_tensor_t& k_scale,
                                      aiter_tensor_t& v_scale,
                                      aiter_tensor_t& k_out,
                                      aiter_tensor_t& v_out)
{
    AITER_CHECK(k_cache.is_gpu() && v_cache.device_id == k_cache.device_id &&
                    k_scale.device_id == k_cache.device_id &&
                    v_scale.device_id == k_cache.device_id &&
                    k_out.device_id == k_cache.device_id && v_out.device_id == k_cache.device_id,
                "K/V caches, scales and dequantized outputs must be on the same GPU");
    AITER_CHECK(k_cache.dtype() == AITER_DTYPE_i8 && v_cache.dtype() == AITER_DTYPE_i8,
                "k_cache/v_cache must be INT8");
    AITER_CHECK(k_out.dtype() == AITER_DTYPE_bf16 && v_out.dtype() == AITER_DTYPE_bf16,
                "outputs must be BF16");
    AITER_CHECK(k_scale.dtype() == AITER_DTYPE_fp32 && v_scale.dtype() == AITER_DTYPE_fp32,
                "scales must be FP32");
    AITER_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_out.dim() == 4 && v_out.dim() == 4 &&
                    k_cache.size(3) == ppk::D && k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                "caches must be [blocks, page, kv_heads, 128] views with unit last stride");
    const int hkv        = static_cast<int>(k_cache.size(2));
    const int64_t page   = k_cache.size(1);
    const int page_shift = log2_exact(page);
    AITER_CHECK(hkv > 0 && page_shift >= 5 && page_shift < 31,
                "expected nonzero KV heads and a power-of-two page size >= 32");
    AITER_CHECK(k_scale.is_contiguous() && v_scale.is_contiguous() &&
                    k_scale.numel() == static_cast<size_t>(hkv) * ppk::D &&
                    v_scale.numel() == static_cast<size_t>(hkv) * ppk::D,
                "scales must be contiguous [kv_heads, 128]");
    ppk::DequantParams P{};
    bool strided = false;
    for(int which = 0; which < 2; ++which)
    {
        auto& src = which == 0 ? k_cache : v_cache;
        auto& dst = which == 0 ? k_out : v_out;
        for(int axis = 0; axis < 4; ++axis)
        {
            AITER_CHECK(src.size(axis) == k_cache.size(axis) && dst.size(axis) == src.size(axis),
                        "caches and outputs must share shape");
            strided |= src.stride(axis) != dst.stride(axis);
        }
        const bool nhd = dst.stride(1) == hkv * ppk::D && dst.stride(2) == ppk::D;
        const bool hnd = dst.stride(1) == ppk::D && dst.stride(2) == page * ppk::D;
        AITER_CHECK((nhd || hnd) && dst.stride(0) == page * hkv * ppk::D && dst.stride(3) == 1 &&
                        reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0,
                    "BF16 outputs must be packed NHD or HND and 16-byte aligned");
        P.src[which]             = reinterpret_cast<const int8_t*>(src.data_ptr());
        P.dst[which]             = reinterpret_cast<__bf16*>(dst.data_ptr());
        P.stride_blk[which]      = src.stride(0);
        P.stride_tok[which]      = src.stride(1);
        P.stride_head[which]     = src.stride(2);
        P.dst_stride_tok[which]  = dst.stride(1);
        P.dst_stride_head[which] = dst.stride(2);
    }
    if(k_cache.numel() == 0)
        return;
    P.scale[0]     = reinterpret_cast<const float*>(k_scale.data_ptr());
    P.scale[1]     = reinterpret_cast<const float*>(v_scale.data_ptr());
    P.page_shift   = page_shift;
    P.num_heads_kv = hkv;

    HipDeviceGuard device_guard(k_cache.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>(k_cache.numel() / (256 * 16)), 2);
    if(strided)
        hipLaunchKernelGGL(
            paged_prefill_gfx1201_dequant_kernel<true>, grid, dim3(256), 0, stream, P);
    else
        hipLaunchKernelGGL(
            paged_prefill_gfx1201_dequant_kernel<false>, grid, dim3(256), 0, stream, P);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
