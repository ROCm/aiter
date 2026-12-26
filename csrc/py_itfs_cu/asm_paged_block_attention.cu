// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1250 asm attention of a drafted block over its paged prefix and itself
// (hsa/gfx1250/paged_block_attention). The README there describes the kernels.
// aiter_ctypes_error.h needs aiter_hip_common.h, which aiter_tensor.h includes.
#include "aiter_tensor.h"

#include "aiter_ctypes_error.h"
#include "asm_paged_block_attention_configs.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <limits>

namespace {

constexpr int64_t BLOCK_ROWS = 8;
constexpr int64_t Q_HEADS    = 16;
constexpr int64_t KV_HEADS   = 2;
constexpr int64_t HEAD_DIM   = 128;
constexpr int64_t PAGE_SIZE  = 64;
constexpr int64_t ROW_TILES  = 4; // of 16 (query row, query head) rows, per KV head
constexpr int64_t WAVES      = 4;
constexpr int64_t WAVE_SIZE  = 32;
// Partial sums of a wave: 4 x 16 bytes of output, then (-ref, denom), per lane.
constexpr int64_t PART_WORDS     = 5 * 128;
constexpr int64_t COUNTER_STRIDE = 32; // int32 words between wave counters

// The kernels preload all of it: 30 dwords.
struct __attribute__((packed)) KernelArgs
{
    const void* q;
    const void* k;
    const void* v;
    const void* k_cache;
    const void* v_cache;
    const void* prefix_lens;
    const void* block_tables;
    void* out;
    union
    {
        void* partials;      // split KV
        uint64_t batch_size; // unsplit: pair the readers of a KV head on one XCD
    };
    void* counters;
    // Strides in bytes.
    uint32_t q_row;
    uint32_t q_head;
    uint32_t k_row;
    uint32_t k_head;
    uint32_t v_row;
    uint32_t v_head;
    uint32_t prefix_stride;
    uint32_t table_row;
    float scale; // softmax scale * log2(e)
    uint32_t window_log2_splits;
};
static_assert(sizeof(KernelArgs) == 120, "the kernels preload 30 dwords");
static_assert(offsetof(KernelArgs, batch_size) == 64, "batch_size offset");
static_assert(offsetof(KernelArgs, q_row) == 80, "q_row offset");
static_assert(offsetof(KernelArgs, scale) == 112, "scale offset");

const paged_block_attentionConfig* find_config(int64_t row_tiles, bool split)
{
    const std::string arch = get_gpu_arch();
    for(const auto& el : cfg_paged_block_attention)
    {
        const auto& cfg = el.second;
        if(cfg.arch == arch && cfg.row_tiles == row_tiles && (cfg.split_kv != 0) == split)
            return &cfg;
    }
    return nullptr;
}

void check_tensor(
    const aiter_tensor_t* t, const aiter_tensor_t* ref, AiterDtype dtype, int dim, const char* name)
{
    AITER_CHECK(t != nullptr, name, " is required");
    AITER_CHECK(t->is_gpu() && t->device_id == ref->device_id, name, " must be on the q device");
    AITER_CHECK(t->dtype() == dtype && t->dim() == dim, name, " has an invalid dtype or rank");
}

uint32_t stride_bytes(const aiter_tensor_t* t, int axis, int64_t element_bytes, const char* name)
{
    const int64_t bytes = t->stride(axis) * element_bytes;
    AITER_CHECK(bytes >= 0 && bytes <= std::numeric_limits<uint32_t>::max(),
                name,
                " has an unsupported stride ",
                t->stride(axis));
    return static_cast<uint32_t>(bytes);
}

} // namespace

AITER_CTYPES_ERROR_DEF

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    paged_block_attention_asm,
    (aiter_tensor_t * out,         // [batch * 8, 16, 128] BF16, contiguous
     aiter_tensor_t* q,            // [batch * 8, 16, 128] BF16, strided rows and heads
     aiter_tensor_t* k,            // [batch * 8, 2, 128] BF16, strided rows and heads
     aiter_tensor_t* v,            // like k
     aiter_tensor_t* k_cache,      // [pages, 64, 2, 128] BF16, contiguous
     aiter_tensor_t* v_cache,      // like k_cache
     aiter_tensor_t* prefix_lens,  // [batch] I32, strided
     aiter_tensor_t* block_tables, // [batch, max_pages] I32, contiguous rows
     aiter_tensor_t* partials,     // FP32 workspace, splits > 1 only
     aiter_tensor_t* counters,     // I32, splits > 1 only: 0 before and after a launch
     float softmax_scale,
     int64_t window,
     int64_t row_tiles,
     int64_t splits,
     hipStream_t stream),
    (out,
     q,
     k,
     v,
     k_cache,
     v_cache,
     prefix_lens,
     block_tables,
     partials,
     counters,
     softmax_scale,
     window,
     row_tiles,
     splits,
     stream))
{
    AITER_CHECK(q != nullptr && q->is_gpu(), "q must be a GPU tensor");
    check_tensor(q, q, AITER_DTYPE_bf16, 3, "q");
    check_tensor(k, q, AITER_DTYPE_bf16, 3, "k");
    check_tensor(v, q, AITER_DTYPE_bf16, 3, "v");
    check_tensor(out, q, AITER_DTYPE_bf16, 3, "out");
    check_tensor(k_cache, q, AITER_DTYPE_bf16, 4, "k_cache");
    check_tensor(v_cache, q, AITER_DTYPE_bf16, 4, "v_cache");
    check_tensor(prefix_lens, q, AITER_DTYPE_i32, 1, "prefix_lens");
    check_tensor(block_tables, q, AITER_DTYPE_i32, 2, "block_tables");

    const int64_t rows  = q->size(0);
    const int64_t batch = rows / BLOCK_ROWS;
    AITER_CHECK(rows % BLOCK_ROWS == 0 && q->size(1) == Q_HEADS && q->size(2) == HEAD_DIM,
                "q must be [batch * 8, 16, 128]");
    for(const aiter_tensor_t* t : {k, v})
        AITER_CHECK(t->size(0) == rows && t->size(1) == KV_HEADS && t->size(2) == HEAD_DIM,
                    "k and v must be [batch * 8, 2, 128]");
    for(const aiter_tensor_t* t : {q, k, v})
        AITER_CHECK(t->stride(2) == 1, "the head_dim axis of q, k and v must be contiguous");
    AITER_CHECK(out->size(0) == rows && out->size(1) == Q_HEADS && out->size(2) == HEAD_DIM &&
                    out->is_contiguous(),
                "out must be contiguous with the shape of q");
    AITER_CHECK(k_cache->size(0) == v_cache->size(0), "the caches must have the same pages");
    for(const aiter_tensor_t* t : {k_cache, v_cache})
        AITER_CHECK(t->size(1) == PAGE_SIZE && t->size(2) == KV_HEADS && t->size(3) == HEAD_DIM &&
                        t->is_contiguous(),
                    "k_cache and v_cache must be contiguous [pages, 64, 2, 128]");
    AITER_CHECK(prefix_lens->size(0) == batch, "prefix_lens must be [batch]");
    AITER_CHECK(block_tables->size(0) == batch &&
                    (block_tables->stride(1) == 1 || block_tables->size(1) == 1) &&
                    block_tables->size(1) > 0,
                "block_tables must be [batch, max_pages] with contiguous rows");
    AITER_CHECK(window >= BLOCK_ROWS && window < (1 << 24), "unsupported window ", window);
    AITER_CHECK(std::isfinite(softmax_scale), "softmax_scale must be finite");
    if(batch == 0)
        return;
    AITER_CHECK(batch <= std::numeric_limits<int32_t>::max() / WAVE_SIZE, "batch is too large");

    AITER_CHECK(splits >= 1 && splits <= 16 && (splits & (splits - 1)) == 0 &&
                    splits * row_tiles <= 16,
                "unsupported splits ",
                splits,
                " for row_tiles ",
                row_tiles);
    const auto* cfg = find_config(row_tiles, splits > 1);
    AITER_CHECK(cfg != nullptr,
                "no paged_block_attention asm kernel for row_tiles=",
                row_tiles,
                ", splits=",
                splits,
                " on ",
                get_gpu_arch());

    const int64_t waves = batch * KV_HEADS * ROW_TILES * WAVES;
    if(splits > 1)
    {
        check_tensor(partials, q, AITER_DTYPE_fp32, 1, "partials");
        check_tensor(counters, q, AITER_DTYPE_i32, 1, "counters");
        AITER_CHECK(partials->is_contiguous() &&
                        static_cast<int64_t>(partials->numel()) >= waves * splits * PART_WORDS,
                    "partials is too small");
        AITER_CHECK(counters->is_contiguous() &&
                        static_cast<int64_t>(counters->numel()) >= waves * COUNTER_STRIDE,
                    "counters is too small");
    }

    uint32_t log2_splits = 0;
    while((int64_t{1} << log2_splits) < splits)
        ++log2_splits;

    KernelArgs args{};
    if(splits > 1)
        args.partials = partials->data_ptr();
    else
        args.batch_size = static_cast<uint64_t>(batch);
    args.q                  = q->data_ptr();
    args.k                  = k->data_ptr();
    args.v                  = v->data_ptr();
    args.k_cache            = k_cache->data_ptr();
    args.v_cache            = v_cache->data_ptr();
    args.prefix_lens        = prefix_lens->data_ptr();
    args.block_tables       = block_tables->data_ptr();
    args.out                = out->data_ptr();
    args.counters           = splits > 1 ? counters->data_ptr() : nullptr;
    args.q_row              = stride_bytes(q, 0, 2, "q");
    args.q_head             = stride_bytes(q, 1, 2, "q");
    args.k_row              = stride_bytes(k, 0, 2, "k");
    args.k_head             = stride_bytes(k, 1, 2, "k");
    args.v_row              = stride_bytes(v, 0, 2, "v");
    args.v_head             = stride_bytes(v, 1, 2, "v");
    args.prefix_stride      = stride_bytes(prefix_lens, 0, 4, "prefix_lens");
    args.table_row          = stride_bytes(block_tables, 0, 4, "block_tables");
    args.scale              = softmax_scale * static_cast<float>(M_LOG2E);
    args.window_log2_splits = static_cast<uint32_t>(window) | log2_splits << 24;
    // The kernels prefetch the table row by its stride: with one request it is the row.
    if(batch == 1)
        args.table_row = static_cast<uint32_t>(
            std::min<int64_t>(block_tables->size(1) * 4, std::numeric_limits<uint32_t>::max()));
    size_t arg_size = sizeof(args);

    const HipDeviceGuard device_guard(q->device_id);
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    AiterAsmKernel* impl_ptr = &impl_ptr_map.get_or_create(cfg->knl_name, [&]() {
        return AiterAsmKernel(cfg->knl_name.c_str(), cfg->co_name.c_str());
    });
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             static_cast<int>(batch),
                             static_cast<int>(KV_HEADS * ROW_TILES / row_tiles),
                             static_cast<int>(splits),
                             static_cast<int>(WAVES * WAVE_SIZE),
                             1,
                             1,
                             stream});
}
