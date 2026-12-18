// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Launchers of the opus MLA sparse prefill kernels, bound to Python through the torch-free
// ctypes C ABI (aiter_tensor_t* + trailing hipStream_t):
//   gfx950  -- v4: 16mx1_16nx4 compiled from opus/gfx950/mla_v4_prefill_a*_16mx1_16nx4.hpp,
//              32mx4_32nx1 prebuilt code objects in hsa/gfx950/mla_opus/;
//              v4.1: 16mx1_16nx4 compiled from opus/gfx950/mla_v41_prefill_a8w{8,4}_16mx1_16nx4.hpp,
//              16mx4_64nx1 prebuilt code objects in hsa/gfx950/mla_opus/.
//   gfx1250 -- v4 and v4.1 (a8w8): prebuilt code objects in hsa/gfx1250/mla_opus/.

#include "aiter_tensor.h"

#include "aiter_ctypes_error.h"

#include "aiter_hip_common.h"

#include "../../cpp_itfs/pa/pa_ps.cuh"
#include "opus/gfx950/mla_v41_prefill_a8w4_16mx1_16nx4.hpp"
#include "opus/gfx950/mla_v41_prefill_a8w8_16mx1_16nx4.hpp"
#include "opus/gfx950/mla_v4_prefill_a16w16_16mx1_16nx4.hpp"
#include "opus/gfx950/mla_v4_prefill_a8w8_16mx1_16nx4.hpp"
#include "opus/gfx950/mla_v4_prefill_a8w8_vllm_16mx1_16nx4.hpp"
#include "opus/mla_prefill_split_mxfp8_reduce.h"

#include <cstddef>

AITER_CTYPES_ERROR_DEF

// ============================================================================
// Shared: split-K and kernel arguments
// ============================================================================

// ---- Split-K (opus/mla_prefill_split.h) ---------------------------------------------------

// The reduce gives each split a lane of one wave, so a wave32 arch caps it.
static constexpr int kOpusMlaPrefillMaxSplits = 32;

static opus_mla_prefill_split_args opus_mla_prefill_split_buffers(aiter_tensor_t* partial_o,
                                                                  aiter_tensor_t* partial_max,
                                                                  aiter_tensor_t* partial_sum,
                                                                  int N,
                                                                  int H,
                                                                  int num_splits)
{
    AITER_CHECK(num_splits >= 1 && num_splits <= kOpusMlaPrefillMaxSplits,
                "num_splits must be in [1, ",
                kOpusMlaPrefillMaxSplits,
                "], got ",
                num_splits);
    if(num_splits == 1)
        return {nullptr, nullptr, nullptr, 1};
    AITER_CHECK(partial_o && partial_max && partial_sum,
                "split-K takes partial_o, partial_max and partial_sum");
    for(aiter_tensor_t* t : {partial_o, partial_max, partial_sum})
        AITER_CHECK(t->dtype() == AITER_DTYPE_fp32 && t->is_contiguous(),
                    "partial_o / partial_max / partial_sum must be contiguous fp32");
    const int64_t rows = static_cast<int64_t>(N) * num_splits * H;
    AITER_CHECK(partial_o->numel() >= rows * 512 && partial_max->numel() >= rows &&
                    partial_sum->numel() >= rows,
                "partial_o must hold [N, num_splits, H, 512], partial_max / partial_sum [N, "
                "num_splits, H]");
    // The reduce addresses partial_o by 32-bit byte offsets.
    AITER_CHECK(rows * 512 * sizeof(float) <= INT32_MAX, "split-K partial_o must stay under 2 GiB");
    return {reinterpret_cast<float*>(partial_o->data_ptr()),
            reinterpret_cast<float*>(partial_max->data_ptr()),
            reinterpret_cast<float*>(partial_sum->data_ptr()),
            num_splits};
}

// A token is a batch row of the reduce, a head a one-query "kv head", a thread one of 512 columns.
template <class D_OUT>
static void opus_mla_prefill_split_reduce(const opus_mla_prefill_split_args& split,
                                          const void* attn_sink,
                                          aiter_tensor_t* out,
                                          int N,
                                          int H,
                                          hipStream_t stream)
{
    const int S = split.num_splits;
    auto reduce = [&](auto parts) {
        constexpr int PARTS = decltype(parts)::value;
        aiter::pa_decode_ps_reduce_hip_kernel<D_OUT, float, float, true, false, 512, 1, PARTS>
            <<<dim3(N, H, 1), 512, 0, stream>>>(reinterpret_cast<D_OUT*>(out->data_ptr()),
                                                split.partial_sum,
                                                split.partial_max,
                                                split.partial_o,
                                                static_cast<const float*>(attn_sink),
                                                static_cast<int>(out->stride(0)),
                                                0,
                                                static_cast<int>(out->stride(1)),
                                                0,
                                                S * H,
                                                1,
                                                H,
                                                S * H * 512,
                                                512,
                                                H * 512,
                                                0,
                                                nullptr);
        HIP_CALL_LAUNCH(hipGetLastError());
    };
    [&]<int... I>(std::integer_sequence<int, I...>) {
        ((S == I + 2 && (reduce(std::integral_constant<int, I + 2>{}), true)) || ...);
    }(std::make_integer_sequence<int, kOpusMlaPrefillMaxSplits - 1>{});
}

// ---- MLA v4 arguments ---------------------------------------------------------------------

// The bf16 kernels' validation and arguments, gfx950 and gfx1250 (`kargs.N` 0: nothing to run).
static opus_mla_v4_prefill_kargs opus_mla_v4_prefill_a16w16_kargs(aiter_tensor_t* q,
                                                                  aiter_tensor_t* unified_kv,
                                                                  aiter_tensor_t* kv_indices_prefix,
                                                                  aiter_tensor_t* kv_indptr_prefix,
                                                                  aiter_tensor_t* kv,
                                                                  aiter_tensor_t* kv_indices_extend,
                                                                  aiter_tensor_t* kv_indptr_extend,
                                                                  aiter_tensor_t* attn_sink,
                                                                  aiter_tensor_t* out,
                                                                  float softmax_scale)
{
    AITER_CHECK(q->dim() == 3, "q must be 3-D [N, H, D], got ndim=", q->dim());
    AITER_CHECK(unified_kv->dim() == 2,
                "unified_kv must be 2-D [total_pages, D], got ndim=",
                unified_kv->dim());
    AITER_CHECK(kv->dim() == 2,
                "kv must be 2-D [total_tokens, D], got ndim=",
                kv->dim());
    AITER_CHECK(out->dim() == 3, "out must be 3-D [N, H, D], got ndim=", out->dim());

    AITER_CHECK(q->dtype() == kv->dtype() && q->dtype() == unified_kv->dtype() &&
                    q->dtype() == out->dtype(),
                "q/unified_kv/kv/out must share dtype");
    AITER_CHECK(q->dtype() == AITER_DTYPE_bf16, "q/unified_kv/kv/out must be bf16");

    AITER_CHECK(kv_indptr_prefix->dtype() == AITER_DTYPE_i32, "kv_indptr_prefix must be int32");
    AITER_CHECK(kv_indices_prefix->dtype() == AITER_DTYPE_i32, "kv_indices_prefix must be int32");
    AITER_CHECK(kv_indptr_extend->dtype() == AITER_DTYPE_i32, "kv_indptr_extend must be int32");
    AITER_CHECK(kv_indices_extend->dtype() == AITER_DTYPE_i32, "kv_indices_extend must be int32");

    const int N = static_cast<int>(q->size(0));
    const int H = static_cast<int>(q->size(1));
    const int D = static_cast<int>(q->size(2));
    AITER_CHECK(D == 512, "Only D=512 is supported, got D=", D);
    AITER_CHECK(unified_kv->size(1) == D, "unified_kv last dim must equal q last dim (D=512)");
    AITER_CHECK(kv->size(1) == D, "kv last dim must equal q last dim (D=512)");
    AITER_CHECK(out->size(0) == N && out->size(1) == H && out->size(2) == D,
                "out shape must match q [N, H, D]");
    if(attn_sink)
        AITER_CHECK(attn_sink->dim() == 1 && attn_sink->size(0) == H &&
                        attn_sink->dtype() == AITER_DTYPE_fp32 && attn_sink->is_contiguous(),
                    "attn_sink must be a contiguous fp32 [H]");
    AITER_CHECK(kv_indptr_prefix->size(0) == N + 1,
                "kv_indptr_prefix length must be N+1");
    AITER_CHECK(kv_indptr_extend->size(0) == N + 1,
                "kv_indptr_extend length must be N+1");

    AITER_CHECK(q->stride(2) == 1 && unified_kv->stride(1) == 1 && kv->stride(1) == 1 &&
                    out->stride(2) == 1,
                "Q/UnifiedKV/KV/O must be contiguous along the head-dim D");

    AITER_CHECK(kv_indices_prefix->is_contiguous() && kv_indptr_prefix->is_contiguous() &&
                    kv_indices_extend->is_contiguous() && kv_indptr_extend->is_contiguous(),
                "kv_indices/kv_indptr (prefix+extend) must be contiguous");

    const int total_pages  = static_cast<int>(unified_kv->size(0));
    const int total_tokens = static_cast<int>(kv->size(0));

    opus_mla_v4_prefill_kargs kargs{};
    kargs.q_ptr             = q->data_ptr();
    kargs.unified_kv_ptr    = unified_kv->data_ptr();
    kargs.kv_ptr            = kv->data_ptr();
    kargs.attn_sink_ptr     = attn_sink ? attn_sink->data_ptr() : nullptr;
    kargs.out_ptr           = out->data_ptr();
    kargs.kv_indptr_prefix  = reinterpret_cast<const int*>(kv_indptr_prefix->data_ptr());
    kargs.kv_indices_prefix = reinterpret_cast<const int*>(kv_indices_prefix->data_ptr());
    kargs.kv_indptr_extend  = reinterpret_cast<const int*>(kv_indptr_extend->data_ptr());
    kargs.kv_indices_extend = reinterpret_cast<const int*>(kv_indices_extend->data_ptr());
    kargs.N                 = N;
    kargs.H                 = H;
    kargs.D                 = D;
    kargs.total_pages       = total_pages;
    kargs.total_tokens      = total_tokens;
    kargs.stride_qo_n       = static_cast<int>(q->stride(0));
    kargs.stride_qo_h       = static_cast<int>(q->stride(1));
    kargs.stride_kv_page    = static_cast<int>(unified_kv->stride(0));
    AITER_CHECK(kargs.stride_kv_page == static_cast<int>(kv->stride(0)),
                "unified_kv and kv must share row stride along the D dim");
    kargs.softmax_scale     = softmax_scale;
    return kargs;
}

// Every a8w8 variant shares the head layout: NoPE fp8 (448 + 14 E8M0 scales + pad = 512 fp8
// slots/row) and RoPE bf16 (64), D_HEAD = 512.
static constexpr int kV4DNopePadded = 512;
static constexpr int kV4DRope       = 64;
static constexpr int kV4DHead       = 512;

// The fp8 kernels' validation and arguments, gfx950 and gfx1250 (`kargs.N` 0: nothing to run).
static opus_mla_v4_prefill_fp8_kargs
opus_mla_v4_prefill_a8w8_kargs(aiter_tensor_t* q_nope,
                               aiter_tensor_t* q_rope,
                               aiter_tensor_t* unified_kv_nope,
                               aiter_tensor_t* unified_kv_rope,
                               aiter_tensor_t* kv_indices_prefix,
                               aiter_tensor_t* kv_indptr_prefix,
                               aiter_tensor_t* kv_nope,
                               aiter_tensor_t* kv_rope,
                               aiter_tensor_t* kv_indices_extend,
                               aiter_tensor_t* kv_indptr_extend,
                               aiter_tensor_t* attn_sink,
                               aiter_tensor_t* out,
                               float softmax_scale)
{
    AITER_CHECK(q_nope->dim() == 3, "q_nope must be 3-D [N, H, 512], got ndim=", q_nope->dim());
    AITER_CHECK(q_rope->dim() == 3, "q_rope must be 3-D [N, H, 64], got ndim=", q_rope->dim());
    AITER_CHECK(unified_kv_nope->dim() == 2,
                "unified_kv_nope must be 2-D [total_pages, 512], got ndim=",
                unified_kv_nope->dim());
    AITER_CHECK(unified_kv_rope->dim() == 2,
                "unified_kv_rope must be 2-D [total_pages, 64], got ndim=",
                unified_kv_rope->dim());
    AITER_CHECK(
        kv_nope->dim() == 2, "kv_nope must be 2-D [total_tokens, 512], got ndim=", kv_nope->dim());
    AITER_CHECK(
        kv_rope->dim() == 2, "kv_rope must be 2-D [total_tokens, 64], got ndim=", kv_rope->dim());
    AITER_CHECK(out->dim() == 3, "out must be 3-D [N, H, 512], got ndim=", out->dim());

    AITER_CHECK(q_nope->dtype() == AITER_DTYPE_fp8 && unified_kv_nope->dtype() == AITER_DTYPE_fp8 &&
                    kv_nope->dtype() == AITER_DTYPE_fp8,
                "q_nope/unified_kv_nope/kv_nope must be fp8");
    AITER_CHECK(q_rope->dtype() == AITER_DTYPE_bf16 &&
                    unified_kv_rope->dtype() == AITER_DTYPE_bf16 &&
                    kv_rope->dtype() == AITER_DTYPE_bf16,
                "q_rope/unified_kv_rope/kv_rope must be bf16");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16, "out must be bf16");

    AITER_CHECK(kv_indptr_prefix->dtype() == AITER_DTYPE_i32, "kv_indptr_prefix must be int32");
    AITER_CHECK(kv_indices_prefix->dtype() == AITER_DTYPE_i32, "kv_indices_prefix must be int32");
    AITER_CHECK(kv_indptr_extend->dtype() == AITER_DTYPE_i32, "kv_indptr_extend must be int32");
    AITER_CHECK(kv_indices_extend->dtype() == AITER_DTYPE_i32, "kv_indices_extend must be int32");

    const int N = static_cast<int>(q_nope->size(0));
    const int H = static_cast<int>(q_nope->size(1));

    AITER_CHECK(q_nope->size(2) == kV4DNopePadded,
                "q_nope last dim must be 512 (NoPE padded + scales)");
    AITER_CHECK(q_rope->size(0) == N && q_rope->size(1) == H && q_rope->size(2) == kV4DRope,
                "q_rope shape must be [N, H, 64]");
    AITER_CHECK(unified_kv_nope->size(1) == kV4DNopePadded, "unified_kv_nope last dim must be 512");
    AITER_CHECK(unified_kv_rope->size(1) == kV4DRope, "unified_kv_rope last dim must be 64");
    AITER_CHECK(kv_nope->size(1) == kV4DNopePadded, "kv_nope last dim must be 512");
    AITER_CHECK(kv_rope->size(1) == kV4DRope, "kv_rope last dim must be 64");
    AITER_CHECK(unified_kv_nope->size(0) == unified_kv_rope->size(0),
                "unified_kv_nope and unified_kv_rope must share total_pages");
    AITER_CHECK(kv_nope->size(0) == kv_rope->size(0),
                "kv_nope and kv_rope must share total_tokens");
    AITER_CHECK(out->size(0) == N && out->size(1) == H && out->size(2) == kV4DHead,
                "out shape must be [N, H, 512]");
    if(attn_sink)
        AITER_CHECK(attn_sink->dim() == 1 && attn_sink->size(0) == H &&
                        attn_sink->dtype() == AITER_DTYPE_fp32 && attn_sink->is_contiguous(),
                    "attn_sink must be a contiguous fp32 [H]");
    AITER_CHECK(kv_indptr_prefix->size(0) == N + 1, "kv_indptr_prefix length must be N+1");
    AITER_CHECK(kv_indptr_extend->size(0) == N + 1, "kv_indptr_extend length must be N+1");

    // The kernel indexes consecutive query heads within a tile by kV4DNopePadded / kV4DRope;
    // Q/KV NoPE/RoPE rows must therefore be densely packed.
    AITER_CHECK(q_nope->stride(2) == 1 && q_nope->stride(1) == kV4DNopePadded,
                "q_nope must be contiguous with row stride 512");
    AITER_CHECK(q_rope->stride(2) == 1 && q_rope->stride(1) == kV4DRope,
                "q_rope must be contiguous with row stride 64");
    AITER_CHECK(unified_kv_nope->stride(1) == 1 && kv_nope->stride(1) == 1,
                "kv_nope/unified_kv_nope must be contiguous along the head-dim");
    AITER_CHECK(unified_kv_rope->stride(1) == 1 && kv_rope->stride(1) == 1,
                "kv_rope/unified_kv_rope must be contiguous along the head-dim");
    AITER_CHECK(out->stride(2) == 1, "out must be contiguous along the head-dim");

    AITER_CHECK(kv_indices_prefix->is_contiguous() && kv_indptr_prefix->is_contiguous() &&
                    kv_indices_extend->is_contiguous() && kv_indptr_extend->is_contiguous(),
                "kv_indices/kv_indptr (prefix+extend) must be contiguous");

    opus_mla_v4_prefill_fp8_kargs kargs{};
    kargs.N = N;
    kargs.H = H;
    if(N == 0)
        return kargs;

    const int stride_kv_nope_page = static_cast<int>(unified_kv_nope->stride(0));
    const int stride_kv_rope_page = static_cast<int>(unified_kv_rope->stride(0));
    AITER_CHECK(stride_kv_nope_page == static_cast<int>(kv_nope->stride(0)),
                "unified_kv_nope and kv_nope must share row stride");
    AITER_CHECK(stride_kv_rope_page == static_cast<int>(kv_rope->stride(0)),
                "unified_kv_rope and kv_rope must share row stride");

    kargs.q_nope_ptr          = q_nope->data_ptr();
    kargs.q_rope_ptr          = q_rope->data_ptr();
    kargs.unified_kv_nope_ptr = unified_kv_nope->data_ptr();
    kargs.unified_kv_rope_ptr = unified_kv_rope->data_ptr();
    kargs.kv_nope_ptr         = kv_nope->data_ptr();
    kargs.kv_rope_ptr         = kv_rope->data_ptr();
    kargs.attn_sink_ptr       = attn_sink ? attn_sink->data_ptr() : nullptr;
    kargs.out_ptr             = out->data_ptr();
    kargs.kv_indptr_prefix    = reinterpret_cast<const int*>(kv_indptr_prefix->data_ptr());
    kargs.kv_indices_prefix   = reinterpret_cast<const int*>(kv_indices_prefix->data_ptr());
    kargs.kv_indptr_extend    = reinterpret_cast<const int*>(kv_indptr_extend->data_ptr());
    kargs.kv_indices_extend   = reinterpret_cast<const int*>(kv_indices_extend->data_ptr());
    kargs.total_pages         = static_cast<int>(unified_kv_nope->size(0));
    kargs.total_tokens        = static_cast<int>(kv_nope->size(0));
    kargs.stride_q_nope_n     = static_cast<int>(q_nope->stride(0));
    kargs.stride_q_nope_h     = static_cast<int>(q_nope->stride(1));
    kargs.stride_q_rope_n     = static_cast<int>(q_rope->stride(0));
    kargs.stride_q_rope_h     = static_cast<int>(q_rope->stride(1));
    kargs.stride_o_n          = static_cast<int>(out->stride(0));
    kargs.stride_o_h          = static_cast<int>(out->stride(1));
    kargs.stride_kv_nope_page = stride_kv_nope_page;
    kargs.stride_kv_rope_page = stride_kv_rope_page;
    kargs.softmax_scale       = softmax_scale;
    return kargs;
}

// ---- MLA v4 direct vLLM 584 B fp8_ds_mla arguments ------------------------------------------

static constexpr int kVllmTokenBytes = 584; // accounting width; the intra-block token stride is 576

// A vLLM paged cache [num_blocks, block_size, 584] uint8: validation and the block geometry the kernels address.
static void opus_mla_v4_vllm_cache_check(const char* name, const aiter_tensor_t* kv, int* block_size, int* block_shift, int* block_stride_bytes)
{
    AITER_CHECK(kv->dim() == 3 && kv->dtype() == AITER_DTYPE_u8 && kv->size(2) == kVllmTokenBytes,
                name,
                " must be a 3-D uint8 [num_blocks, block_size, 584]");
    const int64_t bs = kv->size(1);
    AITER_CHECK(bs > 0 && (bs & (bs - 1)) == 0, name, " block_size must be a power of 2, got ", bs);
    AITER_CHECK(kv->stride(2) == 1 && kv->stride(1) == kVllmTokenBytes,
                name,
                " must be contiguous along [block_size, 584]");
    const int64_t stride_bytes = kv->stride(0);
    AITER_CHECK(stride_bytes >= bs * kVllmTokenBytes && stride_bytes % 16 == 0 && stride_bytes <= INT32_MAX,
                name,
                " block stride must be >= block_size * 584, a multiple of 16 B and < 2 GiB");
    AITER_CHECK(reinterpret_cast<uintptr_t>(kv->data_ptr()) % 16 == 0, name, " base must be 16-byte aligned");
    *block_size         = static_cast<int>(bs);
    *block_shift        = __builtin_ctzll(static_cast<unsigned long long>(bs));
    *block_stride_bytes = static_cast<int>(stride_bytes);
}

// The direct-vLLM kernels' validation and arguments (`kargs.N` 0: nothing to run).
static opus_mla_v4_prefill_vllm_kargs opus_mla_v4_prefill_vllm_kargs_of(aiter_tensor_t* q,
                                                                        aiter_tensor_t* unified_kv,
                                                                        aiter_tensor_t* kv_indices_prefix,
                                                                        aiter_tensor_t* kv_indptr_prefix,
                                                                        aiter_tensor_t* kv,
                                                                        aiter_tensor_t* kv_indices_extend,
                                                                        aiter_tensor_t* kv_indptr_extend,
                                                                        aiter_tensor_t* attn_sink,
                                                                        aiter_tensor_t* out,
                                                                        float softmax_scale)
{
    AITER_CHECK(q->dim() == 3 && q->dtype() == AITER_DTYPE_bf16 && q->size(2) == 512,
                "q must be a 3-D bf16 [N, H, 512]");
    AITER_CHECK(!out || (out->dim() == 3 && out->dtype() == AITER_DTYPE_bf16 && out->size(2) == 512 &&
                         out->size(0) == q->size(0) && out->size(1) == q->size(1)),
                "out must be a bf16 [N, H, 512]");
    AITER_CHECK(q->stride(2) == 1 && q->stride(1) >= 512 && q->stride(1) % 8 == 0 && q->stride(0) <= INT32_MAX &&
                    reinterpret_cast<uintptr_t>(q->data_ptr()) % 16 == 0,
                "q must be contiguous along the head dim with 16-byte aligned rows");
    AITER_CHECK(!out || (out->stride(2) == 1 && out->stride(1) >= 512 && out->stride(0) <= INT32_MAX),
                "out must be contiguous along the head dim");
    for(const aiter_tensor_t* t : {kv_indptr_prefix, kv_indices_prefix, kv_indptr_extend, kv_indices_extend})
        AITER_CHECK(t->dtype() == AITER_DTYPE_i32 && t->is_contiguous(), "kv_indptr/kv_indices must be contiguous int32");

    const int N = static_cast<int>(q->size(0));
    const int H = static_cast<int>(q->size(1));
    AITER_CHECK(kv_indptr_prefix->size(0) == N + 1 && kv_indptr_extend->size(0) == N + 1,
                "kv_indptr length must be N+1");
    if(attn_sink)
        AITER_CHECK(attn_sink->dim() == 1 && attn_sink->size(0) == H && attn_sink->dtype() == AITER_DTYPE_fp32 &&
                        attn_sink->is_contiguous(),
                    "attn_sink must be a contiguous fp32 [H]");

    opus_mla_v4_prefill_vllm_kargs kargs{};
    kargs.N = N;
    kargs.H = H;
    if(N == 0)
        return kargs;
    opus_mla_v4_vllm_cache_check("unified_kv", unified_kv, &kargs.prefix_block_size, &kargs.prefix_block_shift, &kargs.prefix_block_stride_bytes);
    opus_mla_v4_vllm_cache_check("kv", kv, &kargs.extend_block_size, &kargs.extend_block_shift, &kargs.extend_block_stride_bytes);

    kargs.q_ptr             = q->data_ptr();
    kargs.unified_kv_ptr    = unified_kv->data_ptr();
    kargs.kv_ptr            = kv->data_ptr();
    kargs.attn_sink_ptr     = attn_sink ? attn_sink->data_ptr() : nullptr;
    kargs.out_ptr           = out ? out->data_ptr() : nullptr;
    kargs.kv_indptr_prefix  = reinterpret_cast<const int*>(kv_indptr_prefix->data_ptr());
    kargs.kv_indices_prefix = reinterpret_cast<const int*>(kv_indices_prefix->data_ptr());
    kargs.kv_indptr_extend  = reinterpret_cast<const int*>(kv_indptr_extend->data_ptr());
    kargs.kv_indices_extend = reinterpret_cast<const int*>(kv_indices_extend->data_ptr());
    kargs.stride_q_n        = static_cast<int>(q->stride(0));
    kargs.stride_q_h        = static_cast<int>(q->stride(1));
    kargs.stride_o_n        = out ? static_cast<int>(out->stride(0)) : 0;
    kargs.stride_o_h        = out ? static_cast<int>(out->stride(1)) : 0;
    kargs.softmax_scale     = softmax_scale;
    return kargs;
}

// ---- MLA v4.1 arguments -------------------------------------------------------------------

static constexpr int kV41DHead     = 512;
static constexpr int kV41DScale    = kV41DHead / 32;
static constexpr int kV41DScaleFp4 = kV41DHead / 16;

static bool v41_is_e8m0(const aiter_tensor_t* t)
{
    return t->dtype() == AITER_DTYPE_u8 || t->dtype() == AITER_DTYPE_fp8_e8m0;
}

// The kernel moves data rows 16 bytes and scale rows 4 bytes per lane.
static bool v41_aligned(const aiter_tensor_t* t, int64_t row_stride, int bytes)
{
    return reinterpret_cast<uintptr_t>(t->data_ptr()) % bytes == 0 &&
           row_stride * static_cast<int64_t>(t->element_size()) % bytes == 0;
}

static int v41_row_bytes(const aiter_tensor_t* t)
{
    return static_cast<int>(t->stride(0) * static_cast<int64_t>(t->element_size()));
}

// The v4.1 validation and kernel arguments (`kargs.N` 0: nothing to run). A8W4 takes an NVFP4
// prefix source: [total_pages, 256] e2m1 pairs, [total_pages, 32] e4m3 scales.
template <bool A8W4>
static opus_mla_v41_prefill_kargs v41_prefill_kargs(aiter_tensor_t* q,
                                                    aiter_tensor_t* q_scale,
                                                    aiter_tensor_t* unified_kv,
                                                    aiter_tensor_t* unified_kv_scale,
                                                    aiter_tensor_t* kv_indices_prefix,
                                                    aiter_tensor_t* kv_indptr_prefix,
                                                    aiter_tensor_t* kv,
                                                    aiter_tensor_t* kv_scale,
                                                    aiter_tensor_t* kv_indices_extend,
                                                    aiter_tensor_t* kv_indptr_extend,
                                                    aiter_tensor_t* attn_sink,
                                                    aiter_tensor_t* out,
                                                    float softmax_scale)
{
    AITER_CHECK(q->dim() == 3 && q_scale->dim() == 3 && out->dim() == 3,
                "q, q_scale and out must be 3-D [N, H, *]");
    AITER_CHECK(unified_kv->dim() == 2 && unified_kv_scale->dim() == 2 && kv->dim() == 2 &&
                    kv_scale->dim() == 2,
                "unified_kv, unified_kv_scale, kv and kv_scale must be 2-D [rows, *]");

    AITER_CHECK(q->dtype() == AITER_DTYPE_fp8 && kv->dtype() == AITER_DTYPE_fp8,
                "q/kv must be fp8");
    AITER_CHECK(v41_is_e8m0(q_scale) && v41_is_e8m0(kv_scale),
                "q_scale/kv_scale must be E8M0 (uint8 or fp8_e8m0)");
    if constexpr(A8W4)
    {
        AITER_CHECK(unified_kv->dtype() == AITER_DTYPE_fp4x2 ||
                        unified_kv->dtype() == AITER_DTYPE_u8,
                    "unified_kv must be fp4x2 (uint8 bytes)");
        AITER_CHECK(unified_kv_scale->dtype() == AITER_DTYPE_fp8 ||
                        unified_kv_scale->dtype() == AITER_DTYPE_u8,
                    "unified_kv_scale must be e4m3 (fp8 or uint8)");
    }
    else
    {
        AITER_CHECK(unified_kv->dtype() == AITER_DTYPE_fp8, "unified_kv must be fp8");
        AITER_CHECK(v41_is_e8m0(unified_kv_scale),
                    "unified_kv_scale must be E8M0 (uint8 or fp8_e8m0)");
    }
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16, "out must be bf16");
    AITER_CHECK(kv_indptr_prefix->dtype() == AITER_DTYPE_i32 &&
                    kv_indices_prefix->dtype() == AITER_DTYPE_i32 &&
                    kv_indptr_extend->dtype() == AITER_DTYPE_i32 &&
                    kv_indices_extend->dtype() == AITER_DTYPE_i32,
                "kv_indptr/kv_indices (prefix+extend) must be int32");

    const int N = static_cast<int>(q->size(0));
    const int H = static_cast<int>(q->size(1));

    AITER_CHECK(q->size(2) == kV41DHead, "q last dim must be 512");
    AITER_CHECK(q_scale->size(0) == N && q_scale->size(1) == H && q_scale->size(2) == kV41DScale,
                "q_scale shape must be [N, H, 16]");
    AITER_CHECK(kv->size(1) == kV41DHead && kv_scale->size(1) == kV41DScale,
                "kv/kv_scale last dim must be 512/16");
    if constexpr(A8W4)
        AITER_CHECK(unified_kv->size(1) == kV41DHead / 2 &&
                        unified_kv_scale->size(1) == kV41DScaleFp4,
                    "unified_kv/unified_kv_scale last dim must be 256/32");
    else
        AITER_CHECK(unified_kv->size(1) == kV41DHead && unified_kv_scale->size(1) == kV41DScale,
                    "unified_kv/unified_kv_scale last dim must be 512/16");
    AITER_CHECK(unified_kv->size(0) == unified_kv_scale->size(0),
                "unified_kv and unified_kv_scale must share total_pages");
    AITER_CHECK(kv->size(0) == kv_scale->size(0), "kv and kv_scale must share total_tokens");
    AITER_CHECK(out->size(0) == N && out->size(1) == H && out->size(2) == kV41DHead,
                "out shape must be [N, H, 512]");
    if(attn_sink)
        AITER_CHECK(attn_sink->dim() == 1 && attn_sink->size(0) == H &&
                        attn_sink->dtype() == AITER_DTYPE_fp32 && attn_sink->is_contiguous(),
                    "attn_sink must be a contiguous fp32 [H]");
    AITER_CHECK(kv_indptr_prefix->size(0) == N + 1, "kv_indptr_prefix length must be N+1");
    AITER_CHECK(kv_indptr_extend->size(0) == N + 1, "kv_indptr_extend length must be N+1");

    AITER_CHECK(q->stride(2) == 1 && q_scale->stride(2) == 1 && out->stride(2) == 1 &&
                    unified_kv->stride(1) == 1 && unified_kv_scale->stride(1) == 1 &&
                    kv->stride(1) == 1 && kv_scale->stride(1) == 1,
                "Q/KV/scales/out must be contiguous along the last dim");
    AITER_CHECK(kv_indices_prefix->is_contiguous() && kv_indptr_prefix->is_contiguous() &&
                    kv_indices_extend->is_contiguous() && kv_indptr_extend->is_contiguous(),
                "kv_indices/kv_indptr (prefix+extend) must be contiguous");
    opus_mla_v41_prefill_kargs kargs{};
    kargs.N = N;
    kargs.H = H;
    if(N == 0)
        return kargs;

    AITER_CHECK(v41_aligned(q, q->stride(0), 16) && v41_aligned(q, q->stride(1), 16) &&
                    v41_aligned(unified_kv, unified_kv->stride(0), 16) &&
                    v41_aligned(kv, kv->stride(0), 16),
                "q/unified_kv/kv base and row strides must be 16-byte aligned");
    AITER_CHECK(v41_aligned(q_scale, q_scale->stride(0), 4) &&
                    v41_aligned(q_scale, q_scale->stride(1), 4) &&
                    v41_aligned(unified_kv_scale, unified_kv_scale->stride(0), 4) &&
                    v41_aligned(kv_scale, kv_scale->stride(0), 4),
                "q_scale/unified_kv_scale/kv_scale base and row strides must be 4-byte aligned");
    AITER_CHECK(v41_aligned(out, out->stride(0), 16) && v41_aligned(out, out->stride(1), 16),
                "out base and row strides must be 16-byte aligned");

    kargs.q_ptr                  = q->data_ptr();
    kargs.q_scale_ptr            = q_scale->data_ptr();
    kargs.unified_kv_ptr         = unified_kv->data_ptr();
    kargs.unified_kv_scale_ptr   = unified_kv_scale->data_ptr();
    kargs.kv_ptr                 = kv->data_ptr();
    kargs.kv_scale_ptr           = kv_scale->data_ptr();
    kargs.attn_sink_ptr          = attn_sink ? attn_sink->data_ptr() : nullptr;
    kargs.out_ptr                = out->data_ptr();
    kargs.kv_indptr_prefix       = reinterpret_cast<const int*>(kv_indptr_prefix->data_ptr());
    kargs.kv_indices_prefix      = reinterpret_cast<const int*>(kv_indices_prefix->data_ptr());
    kargs.kv_indptr_extend       = reinterpret_cast<const int*>(kv_indptr_extend->data_ptr());
    kargs.kv_indices_extend      = reinterpret_cast<const int*>(kv_indices_extend->data_ptr());
    kargs.total_pages            = static_cast<int>(unified_kv->size(0));
    kargs.total_tokens           = static_cast<int>(kv->size(0));
    kargs.stride_q_n             = static_cast<int>(q->stride(0));
    kargs.stride_q_h             = static_cast<int>(q->stride(1));
    kargs.stride_q_scale_n       = static_cast<int>(q_scale->stride(0));
    kargs.stride_q_scale_h       = static_cast<int>(q_scale->stride(1));
    kargs.stride_o_n             = static_cast<int>(out->stride(0));
    kargs.stride_o_h             = static_cast<int>(out->stride(1));
    kargs.stride_unified_kv_page = v41_row_bytes(unified_kv);
    kargs.stride_unified_kv_scale_page = v41_row_bytes(unified_kv_scale);
    kargs.stride_kv_page               = v41_row_bytes(kv);
    kargs.stride_kv_scale_page         = v41_row_bytes(kv_scale);
    kargs.softmax_scale                = softmax_scale;
    return kargs;
}

// ============================================================================
// gfx950
// ============================================================================

// ---- MLA v4 -------------------------------------------------------------------------------

namespace {

// A workgroup covers one token and Q_TILE_SIZE * T_M heads: 16mx1_16nx4 serves H <= 32, else
// 32mx4_32nx1, whose code objects are built by csrc/kernels/mla/opus/build_co.sh.
template <bool SPLIT = false>
using V4A16W16Traits16mx1 =
    opus_mla_v4_prefill_a16w16_16mx1_16nx4_traits<16, 64, 512, 4, bf16_t, SPLIT>;
template <bool SPLIT = false>
using V4A8W8Traits16mx1 =
    opus_mla_v4_prefill_a8w8_16mx1_16nx4_traits<16, 64, 4, fp8_t, bf16_t, bf16_t, SPLIT>;

template <bool SPLIT = false, bool MXFP8_OUT = false>
using V4A8W8VllmTraits16mx1 =
    opus_mla_v4_prefill_a8w8_vllm_16mx1_16nx4_traits<16, 64, 4, fp8_t, bf16_t, bf16_t, SPLIT, MXFP8_OUT>;
constexpr const char* kV4A16W16Co32mx4 = "mla_opus/opus_mla_v4_prefill_a16w16_32mx4_32nx1.co";
constexpr const char* kV4A8W8Co32mx4   = "mla_opus/opus_mla_v4_prefill_a8w8_32mx4_32nx1.co";
constexpr const char* kV4A8W8VllmCo32mx4 = "mla_opus/opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1.co";

// Launches `<name>_kernel` of `co`, or `<name>_split_kernel` for split-K, over grid
// (N, H blocks, num_splits).
template <class Traits>
void gfx950_v4_launch_32mx4(const std::string& name,
                            const char* co,
                            const typename Traits::kargs_type& kargs,
                            const opus_mla_prefill_split_args& split,
                            hipStream_t stream)
{
    static SynchronizedCache<std::string, AiterAsmKernel> kernels;
    const bool split_k    = split.num_splits > 1;
    const std::string sym = name + (split_k ? "_split_kernel" : "_kernel");
    AiterAsmKernel& impl =
        kernels.get_or_create(sym, [&] { return AiterAsmKernel(sym.c_str(), co); });
    auto launch = [&](auto args) {
        size_t arg_size = sizeof(args);
        impl.launch_kernel({&args,
                            &arg_size,
                            kargs.N,
                            ceil_div(kargs.H, Traits::Q_TILE_SIZE * Traits::T_M),
                            split.num_splits,
                            Traits::BLOCK_SIZE,
                            1,
                            1,
                            stream});
    };
    if(split_k)
        launch(opus_mla_prefill_split_kargs<typename Traits::kargs_type>{kargs, split});
    else
        launch(kargs);
}

} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a16w16_gfx950_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
     kv_indptr_extend, attn_sink, out, softmax_scale, num_splits, partial_o, partial_max,
     partial_sum, stream))
{
    const opus_mla_v4_prefill_kargs kargs = opus_mla_v4_prefill_a16w16_kargs(
        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
        kv_indptr_extend, attn_sink, out, softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if (N == 0) return;

    HipDeviceGuard guard(q->device_id);

    if(H <= 32)
    {
        auto launch = [&](auto traits, const auto& args) {
            using Traits = decltype(traits);
            const dim3 grid(N, ceil_div(H, Traits::Q_TILE_SIZE * Traits::T_M), num_splits);
            opus_mla_v4_prefill_a16w16_16mx1_16nx4_kernel<Traits>
                <<<grid, Traits::BLOCK_SIZE, 0, stream>>>(args);
        };
        if(num_splits > 1)
            launch(V4A16W16Traits16mx1<true>{},
                   opus_mla_prefill_split_kargs<opus_mla_v4_prefill_kargs>{kargs, split});
        else
            launch(V4A16W16Traits16mx1<>{}, kargs);
        HIP_CALL_LAUNCH(hipGetLastError());
    }
    else
    {
        gfx950_v4_launch_32mx4<opus_mla_v4_prefill_a16w16_32mx4_32nx1_traits<>>(
            "opus_mla_v4_prefill_a16w16_32mx4_32nx1", kV4A16W16Co32mx4, kargs, split, stream);
    }
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(
            split, kargs.attn_sink_ptr, out, N, H, stream);
}

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a8w8_gfx950_fwd,
    (aiter_tensor_t* q_nope,
     aiter_tensor_t* q_rope,
     aiter_tensor_t* unified_kv_nope,
     aiter_tensor_t* unified_kv_rope,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv_nope,
     aiter_tensor_t* kv_rope,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q_nope, q_rope, unified_kv_nope, unified_kv_rope, kv_indices_prefix, kv_indptr_prefix,
     kv_nope, kv_rope, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale,
     num_splits, partial_o, partial_max, partial_sum, stream))
{
    const opus_mla_v4_prefill_fp8_kargs kargs = opus_mla_v4_prefill_a8w8_kargs(
        q_nope, q_rope, unified_kv_nope, unified_kv_rope, kv_indices_prefix, kv_indptr_prefix,
        kv_nope, kv_rope, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q_nope->device_id);

    if(H <= 32)
    {
        auto launch = [&](auto traits, const auto& args) {
            using KTraits = decltype(traits);
            const dim3 grid(N, ceil_div(H, KTraits::Q_TILE_SIZE * KTraits::T_M), num_splits);
            opus_mla_v4_prefill_a8w8_16mx1_16nx4_kernel<KTraits>
                <<<grid, KTraits::BLOCK_SIZE, 0, stream>>>(args);
        };
        if(num_splits > 1)
            launch(V4A8W8Traits16mx1<true>{},
                   opus_mla_prefill_split_kargs<opus_mla_v4_prefill_fp8_kargs>{kargs, split});
        else
            launch(V4A8W8Traits16mx1<>{}, kargs);
        HIP_CALL_LAUNCH(hipGetLastError());
    }
    else
    {
        gfx950_v4_launch_32mx4<opus_mla_v4_prefill_a8w8_32mx4_32nx1_traits<>>(
            "opus_mla_v4_prefill_a8w8_32mx4_32nx1", kV4A8W8Co32mx4, kargs, split, stream);
    }
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(
            split, kargs.attn_sink_ptr, out, N, H, stream);
}

// Direct vLLM 584 B fp8_ds_mla caches + bf16 Q (quantized in the kernel prologue); H <= 32 JIT 16mx1, else the
// 32mx4_32nx1 code object.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a8w8_vllm_gfx950_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend, kv_indptr_extend,
     attn_sink, out, softmax_scale, num_splits, partial_o, partial_max, partial_sum, stream))
{
    const opus_mla_v4_prefill_vllm_kargs kargs = opus_mla_v4_prefill_vllm_kargs_of(
        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend, kv_indptr_extend,
        attn_sink, out, softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q->device_id);

    if(H <= 32)
    {
        auto launch = [&](auto traits, const auto& args) {
            using KTraits = decltype(traits);
            const dim3 grid(N, ceil_div(H, KTraits::Q_TILE_SIZE * KTraits::T_M), num_splits);
            opus_mla_v4_prefill_a8w8_vllm_16mx1_16nx4_kernel<KTraits>
                <<<grid, KTraits::BLOCK_SIZE, 0, stream>>>(args);
        };
        if(num_splits > 1)
            launch(V4A8W8VllmTraits16mx1<true>{},
                   opus_mla_prefill_split_kargs<opus_mla_v4_prefill_vllm_kargs>{kargs, split});
        else
            launch(V4A8W8VllmTraits16mx1<>{}, kargs);
        HIP_CALL_LAUNCH(hipGetLastError());
    }
    else
    {
        gfx950_v4_launch_32mx4<opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1_traits<>>(
            "opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1", kV4A8W8VllmCo32mx4, kargs, split, stream);
    }
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(
            split, kargs.attn_sink_ptr, out, N, H, stream);
}

// The fused inverse-RoPE + per-32 UE8M0 MXFP8 output sibling of opus_mla_v4_prefill_a8w8_vllm_gfx950_fwd: the kernels
// write out_data [N, H * 512] e4m3 and out_scale [N, H * 16] E8M0 bytes instead of a bf16 [N, H, 512] tensor.
// `positions` [N] (int64 / int32) and `cos_sin_cache` [P, 64] fp32 = [cos(32) | sin(32)] are both given (the trailing 64
// columns of every head get the inverse GPT-J rotation by cos_sin_cache[positions[token]]) or both null (quantize only).
// Split-K keeps fp32 partials; opus_mla_prefill_split_reduce_mxfp8_kernel merges them, and only then rotates and
// quantizes -- the bf16 reducer is never pointed at an fp8 buffer.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a8w8_vllm_mxfp8_gfx950_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink,     // [H] fp32 (nullable)
     aiter_tensor_t* out_data,      // [N, H * 512] e4m3
     aiter_tensor_t* out_scale,     // [N, H * 16] uint8 (E8M0)
     aiter_tensor_t* positions,     // [N] int64 / int32 (nullable with cos_sin_cache)
     aiter_tensor_t* cos_sin_cache, // [P, 64] fp32 (nullable with positions)
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend, kv_indptr_extend,
     attn_sink, out_data, out_scale, positions, cos_sin_cache, softmax_scale, num_splits, partial_o,
     partial_max, partial_sum, stream))
{
    const opus_mla_v4_prefill_vllm_kargs kargs = opus_mla_v4_prefill_vllm_kargs_of(
        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend, kv_indptr_extend,
        attn_sink, nullptr, softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    AITER_CHECK(out_data->dtype() == AITER_DTYPE_fp8 && out_data->dim() == 2 && out_data->size(0) == N &&
                    out_data->size(1) == static_cast<int64_t>(H) * 512 && out_data->stride(1) == 1 &&
                    out_data->stride(0) <= INT32_MAX && out_data->stride(0) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(out_data->data_ptr()) % 16 == 0,
                "out_data must be an e4m3 [N, H * 512] with 16-byte aligned rows");
    AITER_CHECK((out_scale->dtype() == AITER_DTYPE_u8 || out_scale->dtype() == AITER_DTYPE_fp8_e8m0) &&
                    out_scale->dim() == 2 && out_scale->size(0) == N &&
                    out_scale->size(1) == static_cast<int64_t>(H) * 16 && out_scale->stride(1) == 1 &&
                    out_scale->stride(0) <= INT32_MAX && out_scale->stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(out_scale->data_ptr()) % 4 == 0,
                "out_scale must be a uint8 [N, H * 16] with 4-byte aligned rows");
    AITER_CHECK((positions == nullptr) == (cos_sin_cache == nullptr),
                "positions and cos_sin_cache are both given or both omitted");
    if(cos_sin_cache)
    {
        AITER_CHECK(cos_sin_cache->dtype() == AITER_DTYPE_fp32 && cos_sin_cache->dim() == 2 &&
                        cos_sin_cache->size(1) == 64 && cos_sin_cache->stride(1) == 1 &&
                        cos_sin_cache->stride(0) % 2 == 0 && cos_sin_cache->stride(0) <= INT32_MAX &&
                        reinterpret_cast<uintptr_t>(cos_sin_cache->data_ptr()) % 8 == 0,
                    "cos_sin_cache must be a fp32 [P, 64] = [cos(32) | sin(32)]");
        AITER_CHECK((positions->dtype() == AITER_DTYPE_i64 || positions->dtype() == AITER_DTYPE_i32) &&
                        positions->dim() == 1 && positions->size(0) >= N && positions->stride(0) == 1,
                    "positions must be a contiguous int64 / int32 [N]");
    }

    opus_mla_prefill_mxfp8_args mx{};
    mx.out_data_ptr  = out_data->data_ptr();
    mx.out_scale_ptr = out_scale->data_ptr();
    mx.pos_ptr       = positions ? positions->data_ptr() : nullptr;
    mx.cs_ptr        = cos_sin_cache ? reinterpret_cast<const float*>(cos_sin_cache->data_ptr()) : nullptr;
    mx.stride_data_n  = static_cast<int>(out_data->stride(0));
    mx.stride_scale_n = static_cast<int>(out_scale->stride(0));
    mx.stride_cs_pos  = cos_sin_cache ? static_cast<int>(cos_sin_cache->stride(0)) : 0;
    mx.pos_is_i64     = positions && positions->dtype() == AITER_DTYPE_i64 ? 1 : 0;

    HipDeviceGuard guard(q->device_id);

    if(H <= 32)
    {
        auto launch = [&](auto traits, const auto& args) {
            using KTraits = decltype(traits);
            const dim3 grid(N, ceil_div(H, KTraits::Q_TILE_SIZE * KTraits::T_M), num_splits);
            opus_mla_v4_prefill_a8w8_vllm_16mx1_16nx4_kernel<KTraits>
                <<<grid, KTraits::BLOCK_SIZE, 0, stream>>>(args);
        };
        if(num_splits > 1)
            launch(V4A8W8VllmTraits16mx1<true>{},
                   opus_mla_prefill_split_kargs<opus_mla_v4_prefill_vllm_kargs>{kargs, split});
        else
            launch(V4A8W8VllmTraits16mx1<false, true>{},
                   opus_mla_prefill_mxfp8_kargs<opus_mla_v4_prefill_vllm_kargs>{kargs, mx});
        HIP_CALL_LAUNCH(hipGetLastError());
    }
    else if(num_splits > 1)
    {
        gfx950_v4_launch_32mx4<opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1_traits<>>(
            "opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1", kV4A8W8VllmCo32mx4, kargs, split, stream);
    }
    else
    {
        using Traits = opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1_traits<32, 32, 4, fp8_t, bf16_t, bf16_t, false, true, true>;
        static AiterAsmKernel impl("opus_mla_v4_prefill_a8w8_vllm_32mx4_32nx1_mxfp8_kernel", kV4A8W8VllmCo32mx4);
        opus_mla_prefill_mxfp8_kargs<opus_mla_v4_prefill_vllm_kargs> args{kargs, mx};
        size_t arg_size = sizeof(args);
        impl.launch_kernel({&args,
                            &arg_size,
                            N,
                            ceil_div(H, Traits::Q_TILE_SIZE * Traits::T_M),
                            1,
                            Traits::BLOCK_SIZE,
                            1,
                            1,
                            stream});
    }
    if(num_splits > 1)
    {
        auto reduce = [&](auto parts) {
            constexpr int PARTS = decltype(parts)::value;
            opus_mla_prefill_split_reduce_mxfp8_kernel<PARTS><<<dim3(N, H, 1), 512, 0, stream>>>(
                split, static_cast<const float*>(kargs.attn_sink_ptr), H, mx);
            HIP_CALL_LAUNCH(hipGetLastError());
        };
        [&]<int... I>(std::integer_sequence<int, I...>) {
            ((num_splits == I + 2 && (reduce(std::integral_constant<int, I + 2>{}), true)) || ...);
        }(std::make_integer_sequence<int, kOpusMlaPrefillMaxSplits - 1>{});
    }
}

// ---- MLA v4.1 -----------------------------------------------------------------------------

namespace {

template <bool SPLIT = false>
using V41Traits16mx1 =
    opus_mla_v41_prefill_a8w8_16mx1_16nx4_traits<16, 64, 4, fp8_t, bf16_t, bf16_t, SPLIT>;
template <bool SPLIT = false>
using V41A8W4Traits16mx1 =
    opus_mla_v41_prefill_a8w4_16mx1_16nx4_traits<16, 64, 4, fp8_t, bf16_t, bf16_t, SPLIT>;
using V41Traits16mx4 =
    opus_mla_v41_prefill_a8w8_16mx4_64nx1_traits<16, 64, 4, fp8_t, bf16_t, bf16_t>;

// A workgroup covers one token and Q_TILE_SIZE * T_M heads. On gfx950 16mx1_16nx4 serves H <= 16,
// else 16mx4_64nx1, whose code objects are built by csrc/kernels/mla/opus/build_co.sh.
constexpr int kV41Heads16mx1          = V41Traits16mx1<>::Q_TILE_SIZE * V41Traits16mx1<>::T_M;
constexpr int kV41Heads16mx4          = V41Traits16mx4::Q_TILE_SIZE * V41Traits16mx4::T_M;
constexpr const char* kV41A8W8Co16mx4 = "mla_opus/opus_mla_v41_prefill_a8w8_16mx4_64nx1.co";
constexpr const char* kV41A8W4Co16mx4 = "mla_opus/opus_mla_v41_prefill_a8w4_16mx4_64nx1.co";

template <bool A8W4>
void opus_mla_v41_prefill_gfx950_fwd(aiter_tensor_t* q,
                                     aiter_tensor_t* q_scale,
                                     aiter_tensor_t* unified_kv,
                                     aiter_tensor_t* unified_kv_scale,
                                     aiter_tensor_t* kv_indices_prefix,
                                     aiter_tensor_t* kv_indptr_prefix,
                                     aiter_tensor_t* kv,
                                     aiter_tensor_t* kv_scale,
                                     aiter_tensor_t* kv_indices_extend,
                                     aiter_tensor_t* kv_indptr_extend,
                                     aiter_tensor_t* attn_sink,
                                     aiter_tensor_t* out,
                                     float softmax_scale,
                                     int num_splits,
                                     aiter_tensor_t* partial_o,
                                     aiter_tensor_t* partial_max,
                                     aiter_tensor_t* partial_sum,
                                     hipStream_t stream)
{
    const std::string gfx = get_gpu_arch();
    AITER_CHECK(
        gfx == "gfx950", __func__, ": unsupported GPU arch '", gfx, "' (supported: gfx950).");
    const opus_mla_v41_prefill_kargs kargs = v41_prefill_kargs<A8W4>(q,
                                                                     q_scale,
                                                                     unified_kv,
                                                                     unified_kv_scale,
                                                                     kv_indices_prefix,
                                                                     kv_indptr_prefix,
                                                                     kv,
                                                                     kv_scale,
                                                                     kv_indices_extend,
                                                                     kv_indptr_extend,
                                                                     attn_sink,
                                                                     out,
                                                                     softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q->device_id);

    const opus_mla_prefill_split_kargs<opus_mla_v41_prefill_kargs> split_kargs{kargs, split};
    if(H <= kV41Heads16mx1)
    {
        const dim3 grid(N, ceil_div(H, kV41Heads16mx1), num_splits);
        auto launch = [&](auto traits, const auto& args) {
            using Traits = decltype(traits);
            if constexpr(A8W4)
                opus_mla_v41_prefill_a8w4_16mx1_16nx4_kernel<Traits>
                    <<<grid, Traits::BLOCK_SIZE, 0, stream>>>(args);
            else
                opus_mla_v41_prefill_a8w8_16mx1_16nx4_kernel<Traits>
                    <<<grid, Traits::BLOCK_SIZE, 0, stream>>>(args);
        };
        using Traits16mx1 = std::conditional_t<A8W4, V41A8W4Traits16mx1<>, V41Traits16mx1<>>;
        using SplitTraits16mx1 =
            std::conditional_t<A8W4, V41A8W4Traits16mx1<true>, V41Traits16mx1<true>>;
        if(num_splits > 1)
            launch(SplitTraits16mx1{}, split_kargs);
        else
            launch(Traits16mx1{}, kargs);
        HIP_CALL_LAUNCH(hipGetLastError());
    }
    else
    {
        auto launch = [&](AiterAsmKernel& impl, auto args) {
            size_t arg_size = sizeof(args);
            impl.launch_kernel({&args,
                                &arg_size,
                                N,
                                ceil_div(H, kV41Heads16mx4),
                                num_splits,
                                V41Traits16mx4::BLOCK_SIZE,
                                1,
                                1,
                                stream});
        };
        constexpr const char* co = A8W4 ? kV41A8W4Co16mx4 : kV41A8W8Co16mx4;
        if(num_splits > 1)
        {
            static AiterAsmKernel impl(A8W4 ? "opus_mla_v41_prefill_a8w4_16mx4_64nx1_split_kernel"
                                            : "opus_mla_v41_prefill_a8w8_16mx4_64nx1_split_kernel",
                                       co);
            launch(impl, split_kargs);
        }
        else
        {
            static AiterAsmKernel impl(A8W4 ? "opus_mla_v41_prefill_a8w4_16mx4_64nx1_kernel"
                                            : "opus_mla_v41_prefill_a8w8_16mx4_64nx1_kernel",
                                       co);
            launch(impl, kargs);
        }
    }
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(
            split, kargs.attn_sink_ptr, out, N, H, stream);
}

} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v41_prefill_a8w8_gfx950_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* unified_kv_scale,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_scale,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, q_scale, unified_kv, unified_kv_scale, kv_indices_prefix, kv_indptr_prefix, kv,
     kv_scale, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale, num_splits,
     partial_o, partial_max, partial_sum, stream))
{
    opus_mla_v41_prefill_gfx950_fwd<false>(q,
                                           q_scale,
                                           unified_kv,
                                           unified_kv_scale,
                                           kv_indices_prefix,
                                           kv_indptr_prefix,
                                           kv,
                                           kv_scale,
                                           kv_indices_extend,
                                           kv_indptr_extend,
                                           attn_sink,
                                           out,
                                           softmax_scale,
                                           num_splits,
                                           partial_o,
                                           partial_max,
                                           partial_sum,
                                           stream);
}

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v41_prefill_a8w4_gfx950_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* unified_kv_scale,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_scale,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, q_scale, unified_kv, unified_kv_scale, kv_indices_prefix, kv_indptr_prefix, kv,
     kv_scale, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale, num_splits,
     partial_o, partial_max, partial_sum, stream))
{
    opus_mla_v41_prefill_gfx950_fwd<true>(q,
                                          q_scale,
                                          unified_kv,
                                          unified_kv_scale,
                                          kv_indices_prefix,
                                          kv_indptr_prefix,
                                          kv,
                                          kv_scale,
                                          kv_indices_extend,
                                          kv_indptr_extend,
                                          attn_sink,
                                          out,
                                          softmax_scale,
                                          num_splits,
                                          partial_o,
                                          partial_max,
                                          partial_sum,
                                          stream);
}

// ============================================================================
// gfx1250: prebuilt code objects
// ============================================================================

// The code objects take their kernel argument structs and opus_mla_prefill_split_kargs verbatim
// as kernarg buffers; opus/mla_prefill_kargs.h pins the layout.

namespace {

constexpr int kGfx1250NumWarps  = 4;
constexpr int kGfx1250WarpSize  = 32;
constexpr int kGfx1250BlockSize = kGfx1250NumWarps * kGfx1250WarpSize;

// AiterAsmKernel without its gfx1250 B0-only asm gate: the opus launchers check the arch.
struct PrebuiltKernel : AiterAsmKernel
{
    PrebuiltKernel(const char* kernel_name, const char* hsaco_path)
        : AiterAsmKernel(kernel_name, hsaco_path, AiterAsmKernel::SkipGfx1250Gate{})
    {
    }
};

// Launches `<name>[_split]_kernel` of `co` over grid (N, grid_y, num_splits).
template <class Kargs>
void gfx1250_launch(const std::string& name,
                    const char* co,
                    const Kargs& kargs,
                    const opus_mla_prefill_split_args& split,
                    int grid_y,
                    int cluster_y,
                    hipStream_t stream)
{
    static SynchronizedCache<std::string, PrebuiltKernel> kernels;
    const bool split_k     = split.num_splits > 1;
    const std::string sym  = name + (split_k ? "_split_kernel" : "_kernel");
    PrebuiltKernel& impl   = kernels.get_or_create(sym, [&] { return PrebuiltKernel(sym.c_str(), co); });
    auto launch = [&](auto args) {
        size_t arg_size = sizeof(args);
        impl.launch_kernel({&args,
                            &arg_size,
                            kargs.N,
                            grid_y,
                            split.num_splits,
                            kGfx1250BlockSize,
                            1,
                            1,
                            stream,
                            1,
                            cluster_y,
                            1});
    };
    if(split_k)
        launch(opus_mla_prefill_split_kargs<Kargs>{kargs, split});
    else
        launch(kargs);
}

// Launches `<name>_cluster_kernel` of `co`, a token's num_splits workgroups as one cluster.
template <class Kargs>
void gfx1250_launch_cluster(const std::string& name,
                            const char* co,
                            const Kargs& kargs,
                            const opus_mla_prefill_split_args& split,
                            int grid_y,
                            hipStream_t stream)
{
    static SynchronizedCache<std::string, PrebuiltKernel> kernels;
    const std::string sym = name + "_cluster_kernel";
    PrebuiltKernel& impl  = kernels.get_or_create(sym, [&] { return PrebuiltKernel(sym.c_str(), co); });
    opus_mla_prefill_split_kargs<Kargs> args{kargs, split};
    size_t arg_size = sizeof(args);
    impl.launch_kernel({&args, &arg_size, kargs.N * split.num_splits, grid_y, 1, kGfx1250BlockSize, 1, 1,
                        stream, split.num_splits, 1, 1});
}

} // namespace

// ---- MLA v4 -------------------------------------------------------------------------------

namespace {

// A workgroup covers one token and kGfx1250Heads<tile> heads.
constexpr int kGfx1250Heads16mx1  = 16;
constexpr int kGfx1250Heads32mx1  = 32;
constexpr int kGfx1250Heads16mx4  = 64;
constexpr int kGfx1250MaxClusterY = 2;

// Each symbol name is its code object's file stem plus an optional `_cyN`, `_split` for split-K,
// and `_kernel`.
constexpr const char* kGfx1250A16W16Co16mx4 =
    "mla_opus/opus_mla_v4_prefill_a16w16_16mx4_64nx1.co";
constexpr const char* kGfx1250A16W16Co16mx1 =
    "mla_opus/opus_mla_v4_prefill_a16w16_16mx1_16nx4.co";
constexpr const char* kGfx1250A16W16Co32mx1 =
    "mla_opus/opus_mla_v4_prefill_a16w16_32mx1_16nx4.co";
constexpr const char* kGfx1250A8W8Co16mx4 =
    "mla_opus/opus_mla_v4_prefill_a8w8_16mx4_64nx1.co";
constexpr const char* kGfx1250A8W8Co16mx1 =
    "mla_opus/opus_mla_v4_prefill_a8w8_16mx1_16nx4.co";
constexpr const char* kGfx1250A8W8Co32mx1 =
    "mla_opus/opus_mla_v4_prefill_a8w8_32mx1_16nx4.co";

// Largest cluster width dividing grid.y: a partial cluster would corrupt the tail workgroup.
int gfx1250_pick_cluster_y(int num_h_blocks)
{
    for(int c = kGfx1250MaxClusterY; c > 1; c >>= 1)
        if(num_h_blocks % c == 0)
            return c;
    return 1;
}

template <class Kargs>
void gfx1250_dispatch(const char* co_16mx1,
                      const char* co_32mx1,
                      const char* co_16mx4,
                      const Kargs& kargs,
                      const opus_mla_prefill_split_args& split,
                      hipStream_t stream)
{
    auto stem = [](const char* co) {
        std::string s(co);
        return s.substr(s.rfind('/') + 1, s.size() - s.rfind('/') - 4);
    };
    const int H = kargs.H;
    if(H <= kGfx1250Heads16mx1)
        return gfx1250_launch(
            stem(co_16mx1), co_16mx1, kargs, split, ceil_div(H, kGfx1250Heads16mx1), 1, stream);
    if(H <= kGfx1250Heads32mx1)
        return gfx1250_launch(
            stem(co_32mx1), co_32mx1, kargs, split, ceil_div(H, kGfx1250Heads32mx1), 1, stream);
    const int num_h_blocks = ceil_div(H, kGfx1250Heads16mx4);
    const int cluster_y    = gfx1250_pick_cluster_y(num_h_blocks);
    gfx1250_launch(stem(co_16mx4) + "_cy" + std::to_string(cluster_y),
                   co_16mx4,
                   kargs,
                   split,
                   num_h_blocks,
                   cluster_y,
                   stream);
}

} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a16w16_gfx1250_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
     kv_indptr_extend, attn_sink, out, softmax_scale, num_splits, partial_o, partial_max,
     partial_sum, stream))
{
    const opus_mla_v4_prefill_kargs args = opus_mla_v4_prefill_a16w16_kargs(
        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv, kv_indices_extend,
        kv_indptr_extend, attn_sink, out, softmax_scale);
    const int N = args.N;
    const int H = args.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q->device_id);
    gfx1250_dispatch(
        kGfx1250A16W16Co16mx1, kGfx1250A16W16Co32mx1, kGfx1250A16W16Co16mx4, args, split, stream);
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(split, args.attn_sink_ptr, out, N, H, stream);
}

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v4_prefill_a8w8_gfx1250_fwd,
    (aiter_tensor_t* q_nope,
     aiter_tensor_t* q_rope,
     aiter_tensor_t* unified_kv_nope,
     aiter_tensor_t* unified_kv_rope,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv_nope,
     aiter_tensor_t* kv_rope,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q_nope, q_rope, unified_kv_nope, unified_kv_rope, kv_indices_prefix, kv_indptr_prefix,
     kv_nope, kv_rope, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale,
     num_splits, partial_o, partial_max, partial_sum, stream))
{
    const opus_mla_v4_prefill_fp8_kargs args = opus_mla_v4_prefill_a8w8_kargs(
        q_nope, q_rope, unified_kv_nope, unified_kv_rope, kv_indices_prefix, kv_indptr_prefix,
        kv_nope, kv_rope, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale);
    const int N = args.N;
    const int H = args.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q_nope->device_id);
    gfx1250_dispatch(
        kGfx1250A8W8Co16mx1, kGfx1250A8W8Co32mx1, kGfx1250A8W8Co16mx4, args, split, stream);
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(split, args.attn_sink_ptr, out, N, H, stream);
}

// ---- MLA v4.1 -----------------------------------------------------------------------------

namespace {

// Two 16-head workgroups beat one 64-head one up to H = 32.
constexpr const char* kV41Gfx1250Co16mx1 = "mla_opus/opus_mla_v41_prefill_a8w8_16mx1_16nx4.co";
constexpr const char* kV41Gfx1250Co16mx4 = "mla_opus/opus_mla_v41_prefill_a8w8_16mx4_64nx1.co";
constexpr int kV41Gfx1250Heads16mx1      = 16;
constexpr int kV41Gfx1250Heads16mx4      = 64;
constexpr int kV41Gfx1250NarrowH         = 32;

} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    opus_mla_v41_prefill_a8w8_gfx1250_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* unified_kv,
     aiter_tensor_t* unified_kv_scale,
     aiter_tensor_t* kv_indices_prefix,
     aiter_tensor_t* kv_indptr_prefix,
     aiter_tensor_t* kv,
     aiter_tensor_t* kv_scale,
     aiter_tensor_t* kv_indices_extend,
     aiter_tensor_t* kv_indptr_extend,
     aiter_tensor_t* attn_sink, // [H] fp32 (nullable)
     aiter_tensor_t* out,
     float softmax_scale,
     int num_splits,
     aiter_tensor_t* partial_o,   // [N, num_splits, H, 512] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_max, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     aiter_tensor_t* partial_sum, // [N, num_splits, H] fp32 (nullable if num_splits 1)
     hipStream_t stream),
    (q, q_scale, unified_kv, unified_kv_scale, kv_indices_prefix, kv_indptr_prefix, kv,
     kv_scale, kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale, num_splits,
     partial_o, partial_max, partial_sum, stream))
{
    const std::string gfx = get_gpu_arch();
    AITER_CHECK(
        gfx == "gfx1250", __func__, ": unsupported GPU arch '", gfx, "' (supported: gfx1250).");
    const opus_mla_v41_prefill_kargs kargs = v41_prefill_kargs<false>(q,
                                                                      q_scale,
                                                                      unified_kv,
                                                                      unified_kv_scale,
                                                                      kv_indices_prefix,
                                                                      kv_indptr_prefix,
                                                                      kv,
                                                                      kv_scale,
                                                                      kv_indices_extend,
                                                                      kv_indptr_extend,
                                                                      attn_sink,
                                                                      out,
                                                                      softmax_scale);
    const int N = kargs.N;
    const int H = kargs.H;
    const opus_mla_prefill_split_args split =
        opus_mla_prefill_split_buffers(partial_o, partial_max, partial_sum, N, H, num_splits);
    if(N == 0)
        return;

    HipDeviceGuard guard(q->device_id);
    const bool narrow = H <= kV41Gfx1250NarrowH;
    const char* name  = narrow ? "opus_mla_v41_prefill_a8w8_16mx1_16nx4" : "opus_mla_v41_prefill_a8w8_16mx4_64nx1";
    const char* co    = narrow ? kV41Gfx1250Co16mx1 : kV41Gfx1250Co16mx4;
    const int grid_y  = ceil_div(H, narrow ? kV41Gfx1250Heads16mx1 : kV41Gfx1250Heads16mx4);
    if(opus_mla_prefill_cluster_size_ok(num_splits))
        return gfx1250_launch_cluster(name, co, kargs, split, grid_y, stream);
    gfx1250_launch(name, co, kargs, split, grid_y, 1, stream);
    if(num_splits > 1)
        opus_mla_prefill_split_reduce<__hip_bfloat16>(
            split, kargs.attn_sink_ptr, out, N, H, stream);
}
