// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// ASM paged attention for Muse Spark (gfx1250): decode (q_len 1) and speculative
// verify (q_len 8), full causal or 2048-token sliding window, optional split-KV.
//
// Kernels (hsa/gfx1250/pa_muse_fp8/pa_muse_fp8.csv):
//   attn   : one workgroup per (sequence, KV split) covering every KV head and query
//            row; grid (batch, 1, S), 32 * q_len * kv_heads / 2 threads. Wave 0 streams
//            whole K/V pages into a dynamic-LDS ring of `slots` pages with TDM.
//            Verify uses a software-pipelined page loop (QK of page i + 1 under the
//            softmax of page i) when there is at most one workgroup per CU; both loops
//            give bitwise identical results.
//   reduce : merges the S > 1 partials (O / l in fp32, LSE in the log2 domain) in
//            chunks of 16 splits; S must be a power of two.
//            grid (batch * q_len, kv_heads, 1), 128 threads.
//
// Contract (fixed by the kernels):
//   Q    [batch * q_len, kv_heads * 8, 64] FP8 e4m3fn, contiguous
//   K, V [num_pages, 64 tokens, kv_heads, 64] FP8 e4m3fn, contiguous
//   page_table [batch, table_stride] int32 (row stride may exceed the pages used)
//   kv_lens    [batch] int32, KV length including the q_len new tokens (>= q_len)
//   out  [batch * q_len, kv_heads * 8, 64] BF16
//   Softmax scale 1/8 (= 1/sqrt(64)) and unit per-tensor Q/K/V scales are built in.
//   Row i of a sequence attends to keys [max(0, p_i - window_left), p_i], where
//   p_i = kv_len - q_len + i; window_left = -1 means no window.
//
// Memory-allocation policy: every tensor is caller-allocated; this entry point does
// pointer/stride bookkeeping and the launches only.
#include "aiter_tensor.h"
#include "aiter_ctypes_error.h"
#include "aiter_hip_common.h"
#include "asm_pa_muse_fp8_configs.hpp"
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>

namespace {

// 136-byte argument block shared by both kernels (s_load offsets in the SP3 sources).
struct KernelArgs
{
    void* output;               // 0x00 BF16 O
    const void* query;          // 0x08
    const void* key;            // 0x10
    const void* value;          // 0x18
    const void* page_table;     // 0x20
    const void* kv_lengths;     // 0x28
    const void* unused_sink;    // 0x30 (the reducer adds exp(sink) when non-null; always null here)
    uint32_t q_len;             // 0x38
    int32_t window_left;        // 0x3C
    uint32_t reserved_scale_slots[5];
    uint32_t kv_heads;          // 0x54
    uint32_t table_stride;      // 0x58 (elements)
    uint32_t query_stride_bytes;  // 0x5C
    uint32_t output_stride_bytes; // 0x60
    uint32_t page_stride_bytes;   // 0x64
    uint32_t token_stride_bytes;  // 0x68
    uint32_t ring_slots;          // 0x6C
    uint32_t pipelined_verify;    // 0x70 1: software-pipelined verify loop (q_len 8 only)
    uint32_t log2_splits;         // 0x74
    float* partial_o;             // 0x78
    float* partial_lse;           // 0x80
};
static_assert(sizeof(KernelArgs) == 136, "pa_muse_fp8: KernelArgs must be 136 B");
static_assert(offsetof(KernelArgs, unused_sink) == 0x30 && offsetof(KernelArgs, q_len) == 0x38 &&
                  offsetof(KernelArgs, kv_heads) == 0x54 &&
                  offsetof(KernelArgs, output_stride_bytes) == 0x60 &&
                  offsetof(KernelArgs, ring_slots) == 0x6C &&
                  offsetof(KernelArgs, pipelined_verify) == 0x70 &&
                  offsetof(KernelArgs, log2_splits) == 0x74 &&
                  offsetof(KernelArgs, partial_o) == 0x78 && offsetof(KernelArgs, partial_lse) == 0x80,
              "pa_muse_fp8: KernelArgs offsets");

constexpr int kHeadDim  = 64;
constexpr int kPageSize = 64;
constexpr int kGqa      = 8;
constexpr int kMaxSplits = 128;

const pa_muse_fp8Config& find_kernel(const std::string& arch_id, const char* kind)
{
    for(const auto& el : cfg_pa_muse_fp8)
    {
        const auto& cfg = el.second;
        if(el.first.find(arch_id) == 0 && cfg.kind == kind && cfg.hdim == kHeadDim &&
           cfg.page_size == kPageSize && cfg.gqa == kGqa)
            return cfg;
    }
    AITER_CHECK(false, "pa_muse_fp8_asm: no ", kind, " kernel for arch ", arch_id);
    return cfg_pa_muse_fp8.begin()->second;
}

} // namespace

AITER_CTYPES_ERROR_DEF

// splits: power of two in [1, 128]; with splits > 1 partial_o (fp32, rows * splits * 64)
// and partial_lse (fp32, rows * splits) are required, rows = batch * q_len * kv_heads * 8.
// ring_slots: K/V pages resident in the LDS ring, 3..8 (4 is the tuned default).
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    pa_muse_fp8_asm,
    (aiter_tensor_t* Q,
     aiter_tensor_t* K,
     aiter_tensor_t* V,
     aiter_tensor_t* page_table,
     aiter_tensor_t* kv_lens,
     aiter_tensor_t* out,
     aiter_tensor_t* partial_o,
     aiter_tensor_t* partial_lse,
     int q_len,
     int window_left,
     int splits,
     int ring_slots,
     hipStream_t stream),
    (Q, K, V, page_table, kv_lens, out, partial_o, partial_lse, q_len, window_left, splits,
     ring_slots, stream))
{
    AITER_CHECK(Q && K && V && page_table && kv_lens && out,
                "pa_muse_fp8_asm: Q/K/V/page_table/kv_lens/out must be non-null");
    HipDeviceGuard device_guard{Q->device_id};

    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict",
                "pa_muse_fp8_asm: only supported on gfx1250, got ", arch_id);

    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8 && K->dtype() == AITER_DTYPE_fp8 &&
                    V->dtype() == AITER_DTYPE_fp8,
                "pa_muse_fp8_asm: Q/K/V must be fp8");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16, "pa_muse_fp8_asm: out must be bf16");
    AITER_CHECK(page_table->dtype() == AITER_DTYPE_i32 && kv_lens->dtype() == AITER_DTYPE_i32,
                "pa_muse_fp8_asm: page_table and kv_lens must be int32");
    AITER_CHECK(Q->dim() == 3 && out->dim() == 3 && K->dim() == 4 && V->dim() == 4 &&
                    page_table->dim() == 2 && kv_lens->dim() == 1,
                "pa_muse_fp8_asm: expected Q/out 3-D, K/V 4-D, page_table 2-D, kv_lens 1-D");
    AITER_CHECK(Q->is_contiguous() && K->is_contiguous() && V->is_contiguous() &&
                    out->is_contiguous() && kv_lens->is_contiguous() && page_table->stride(1) == 1,
                "pa_muse_fp8_asm: Q/K/V/out/kv_lens must be contiguous, page_table rows dense");

    const int64_t batch    = page_table->size(0);
    const int64_t kv_heads = K->size(2);
    AITER_CHECK(q_len == 1 || q_len == 8, "pa_muse_fp8_asm: q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(kv_heads == 2 || kv_heads == 4,
                "pa_muse_fp8_asm: kv_heads must be 2 or 4, got ", kv_heads);
    AITER_CHECK(K->size(1) == kPageSize && K->size(3) == kHeadDim &&
                    V->size(0) == K->size(0) && V->size(1) == kPageSize &&
                    V->size(2) == kv_heads && V->size(3) == kHeadDim,
                "pa_muse_fp8_asm: K/V must be [num_pages, 64, kv_heads, 64]");
    AITER_CHECK(batch > 0 && kv_lens->size(0) == batch && Q->size(0) == batch * q_len &&
                    Q->size(1) == kv_heads * kGqa && Q->size(2) == kHeadDim,
                "pa_muse_fp8_asm: Q must be [batch * q_len, kv_heads * 8, 64]");
    AITER_CHECK(out->size(0) == Q->size(0) && out->size(1) == Q->size(1) && out->size(2) == kHeadDim,
                "pa_muse_fp8_asm: out must have Q's shape");
    AITER_CHECK(window_left == -1 || window_left == 2047,
                "pa_muse_fp8_asm: window_left must be -1 or 2047, got ", window_left);
    AITER_CHECK(splits >= 1 && splits <= kMaxSplits && (splits & (splits - 1)) == 0,
                "pa_muse_fp8_asm: splits must be a power of two in [1, ", kMaxSplits, "], got ",
                splits);
    AITER_CHECK(ring_slots >= 3 && ring_slots <= 8,
                "pa_muse_fp8_asm: ring_slots must be in [3, 8], got ", ring_slots);
    const int64_t table_stride = page_table->stride(0);
    AITER_CHECK(table_stride > 0 && table_stride <= INT32_MAX / kPageSize,
                "pa_muse_fp8_asm: invalid page_table row stride ", table_stride);

    const int64_t rows = batch * q_len * kv_heads * kGqa;
    if(splits > 1)
    {
        AITER_CHECK(partial_o && partial_lse && partial_o->dtype() == AITER_DTYPE_fp32 &&
                        partial_lse->dtype() == AITER_DTYPE_fp32,
                    "pa_muse_fp8_asm: splits > 1 needs fp32 partial_o and partial_lse");
        AITER_CHECK((int64_t)partial_o->numel() >= rows * splits * kHeadDim &&
                        (int64_t)partial_lse->numel() >= rows * splits,
                    "pa_muse_fp8_asm: partial buffers too small for ", splits, " splits");
        // Partial offsets are 32-bit in the kernels; keep a 2x margin (S = 128 with 4 GiB of
        // partials faulted on gfx1250).
        AITER_CHECK(rows * splits * kHeadDim * 4 <= (int64_t(1) << 31),
                    "pa_muse_fp8_asm: partial_o exceeds 2 GiB, use fewer splits");
    }

    KernelArgs args{};
    args.output              = out->data_ptr();
    args.query               = Q->data_ptr();
    args.key                 = K->data_ptr();
    args.value               = V->data_ptr();
    args.page_table          = page_table->data_ptr();
    args.kv_lengths          = kv_lens->data_ptr();
    args.q_len               = (uint32_t)q_len;
    args.window_left         = window_left;
    args.kv_heads            = (uint32_t)kv_heads;
    args.table_stride        = (uint32_t)table_stride;
    args.token_stride_bytes  = (uint32_t)(kv_heads * kHeadDim);
    args.page_stride_bytes   = kPageSize * args.token_stride_bytes;
    args.query_stride_bytes  = kGqa * args.token_stride_bytes;
    args.output_stride_bytes = 2 * args.query_stride_bytes;
    args.ring_slots          = (uint32_t)ring_slots;
    args.pipelined_verify    = q_len > 1 && batch * splits <= (int64_t)get_num_cu_func() ? 1 : 0;
    args.log2_splits         = (uint32_t)__builtin_ctz(splits);
    args.partial_o           = splits > 1 ? (float*)partial_o->data_ptr() : nullptr;
    args.partial_lse         = splits > 1 ? (float*)partial_lse->data_ptr() : nullptr;
    size_t arg_size          = sizeof(args);

    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    auto load = [&](const char* kind) -> AiterAsmKernel* {
        const auto& cfg = find_kernel(arch_id, kind);
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();
        return &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    };

    // Ring: `ring_slots` pages of K and V, 64 rows of kv_heads * 64 bytes + 16 bytes padding.
    const unsigned int lds_bytes =
        (unsigned int)(ring_slots * 2 * kPageSize * (kv_heads * kHeadDim + 16));
    AiterAsmKernelArgs attn_args{&args, &arg_size, (int)batch, 1, splits,
                                 (int)(32 * q_len * kv_heads / 2), 1, 1, stream};
    attn_args.smem = lds_bytes;
    load("attn")->launch_kernel(attn_args);

    if(splits > 1)
        load("reduce")->launch_kernel(
            {&args, &arg_size, (int)(batch * q_len), (int)kv_heads, 1, 128, 1, 1, stream});
}
