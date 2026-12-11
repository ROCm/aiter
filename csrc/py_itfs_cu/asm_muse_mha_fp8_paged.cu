// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Experimental host entry point for the gfx1250 Muse FP8 paged-MHA prefill
// kernel (hsa/gfx1250/muse_mha_fp8_paged/muse_mha_fp8_paged.co). The kernel
// processes 256-row Q tiles; by default each workgroup runs tile i and its
// causal mirror ceil(q_len/256)-1-i. When the paired grid would leave most
// CUs idle (q_tiles * batch <= 2), the host launches one workgroup per tile
// and sets bit 0 of the opt kernarg to disable the mirrored pass.
#include "aiter_tensor.h"
#include "aiter_ctypes_error.h"
#include "aiter_hip_common.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace {

constexpr int64_t kQHeads = 128;
constexpr int64_t kKvHeads = 16;
constexpr int64_t kHeadDim = 64;
constexpr int64_t kPageSize = 256;
constexpr int64_t kQTile = 256;
constexpr int64_t kKvScaleTile = 128;
constexpr int64_t kGqa = 8;
constexpr int64_t kMaxBatch = 65535;
constexpr int32_t kQTileStride = kQTile * 64;
constexpr int32_t kKernelBdx = 128;
constexpr int32_t kOptUnpaired = 1;
constexpr uint64_t kUnpairedMaxTiles = 2;

#pragma pack(push, 1)
struct KernelArgs
{
    void* ptr_O;
    void* ptr_Q;
    void* ptr_K;
    void* ptr_V;
    void* ptr_LSE;
    float scalar;
    int32_t q_seq_len;
    int32_t stride_q_seq;
    int32_t stride_q_head;
    int32_t stride_q_batch;
    int32_t gqa;
    int32_t stride_k_seq;
    int32_t stride_k_head;
    int32_t stride_k_batch;
    int32_t kv_seq_len;
    int32_t q_head_num;
    int32_t stride_v_seq;
    int32_t stride_v_head;
    int32_t stride_v_batch;
    void* ptr_QScale;
    void* ptr_KScale;
    void* ptr_VScale;
    int32_t stride_q_tg;
    int32_t opt;
    int32_t lse;
    int32_t stride_o_seq;
    int32_t stride_o_head;
    int32_t stride_o_batch;
    int32_t stride_lse_head;
    float value_scale;
    void* page_table;
    int32_t page_table_batch_stride;
    int32_t window_size;
};
#pragma pack(pop)

static_assert(sizeof(KernelArgs) == 168, "Muse paged kernarg ABI size");
static_assert(offsetof(KernelArgs, ptr_O) == 0x00, "ptr_O ABI offset");
static_assert(offsetof(KernelArgs, ptr_Q) == 0x08, "ptr_Q ABI offset");
static_assert(offsetof(KernelArgs, ptr_K) == 0x10, "ptr_K ABI offset");
static_assert(offsetof(KernelArgs, ptr_V) == 0x18, "ptr_V ABI offset");
static_assert(offsetof(KernelArgs, ptr_LSE) == 0x20, "ptr_LSE ABI offset");
static_assert(offsetof(KernelArgs, scalar) == 0x28, "scalar ABI offset");
static_assert(offsetof(KernelArgs, q_seq_len) == 0x2C, "q_seq_len ABI offset");
static_assert(offsetof(KernelArgs, stride_q_seq) == 0x30, "stride_q_seq ABI offset");
static_assert(offsetof(KernelArgs, stride_q_head) == 0x34, "stride_q_head ABI offset");
static_assert(offsetof(KernelArgs, stride_q_batch) == 0x38, "stride_q_batch ABI offset");
static_assert(offsetof(KernelArgs, gqa) == 0x3C, "gqa ABI offset");
static_assert(offsetof(KernelArgs, stride_k_seq) == 0x40, "stride_k_seq ABI offset");
static_assert(offsetof(KernelArgs, stride_k_head) == 0x44, "stride_k_head ABI offset");
static_assert(offsetof(KernelArgs, stride_k_batch) == 0x48, "stride_k_batch ABI offset");
static_assert(offsetof(KernelArgs, kv_seq_len) == 0x4C, "kv_seq_len ABI offset");
static_assert(offsetof(KernelArgs, q_head_num) == 0x50, "q_head_num ABI offset");
static_assert(offsetof(KernelArgs, stride_v_seq) == 0x54, "stride_v_seq ABI offset");
static_assert(offsetof(KernelArgs, stride_v_head) == 0x58, "stride_v_head ABI offset");
static_assert(offsetof(KernelArgs, stride_v_batch) == 0x5C, "stride_v_batch ABI offset");
static_assert(offsetof(KernelArgs, ptr_QScale) == 0x60, "ptr_QScale ABI offset");
static_assert(offsetof(KernelArgs, ptr_KScale) == 0x68, "ptr_KScale ABI offset");
static_assert(offsetof(KernelArgs, ptr_VScale) == 0x70, "ptr_VScale ABI offset");
static_assert(offsetof(KernelArgs, stride_q_tg) == 0x78, "stride_q_tg ABI offset");
static_assert(offsetof(KernelArgs, opt) == 0x7C, "opt ABI offset");
static_assert(offsetof(KernelArgs, lse) == 0x80, "lse ABI offset");
static_assert(offsetof(KernelArgs, stride_o_seq) == 0x84, "stride_o_seq ABI offset");
static_assert(offsetof(KernelArgs, stride_o_head) == 0x88, "stride_o_head ABI offset");
static_assert(offsetof(KernelArgs, stride_o_batch) == 0x8C, "stride_o_batch ABI offset");
static_assert(offsetof(KernelArgs, stride_lse_head) == 0x90, "stride_lse_head ABI offset");
static_assert(offsetof(KernelArgs, value_scale) == 0x94, "value_scale ABI offset");
static_assert(offsetof(KernelArgs, page_table) == 0x98, "page_table ABI offset");
static_assert(offsetof(KernelArgs, page_table_batch_stride) == 0xA0,
              "page_table_batch_stride ABI offset");
static_assert(offsetof(KernelArgs, window_size) == 0xA4, "window_size ABI offset");

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what)
{
    AITER_CHECK(b == 0 || a <= std::numeric_limits<uint64_t>::max() / b,
                "muse_mha_fp8_paged_asm: integer overflow computing ", what);
    return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what)
{
    AITER_CHECK(a <= std::numeric_limits<uint64_t>::max() - b,
                "muse_mha_fp8_paged_asm: integer overflow computing ", what);
    return a + b;
}

int32_t checked_i32(uint64_t value, const char* what)
{
    AITER_CHECK(value <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                "muse_mha_fp8_paged_asm: ", what, " exceeds int32 range");
    return static_cast<int32_t>(value);
}

uint64_t checked_size_product(uint64_t a,
                              uint64_t b,
                              uint64_t c,
                              uint64_t d,
                              const char* what)
{
    return checked_mul_u64(checked_mul_u64(checked_mul_u64(a, b, what), c, what),
                           d,
                           what);
}

void check_tensor_device(const aiter_tensor_t* tensor,
                         int device_id,
                         const char* name)
{
    AITER_CHECK(tensor->data_ptr() != nullptr,
                "muse_mha_fp8_paged_asm: ", name, " data pointer must be non-null");
    AITER_CHECK(tensor->is_gpu() && tensor->device_id == device_id,
                "muse_mha_fp8_paged_asm: ", name,
                " must be on the same GPU as q");
}

} // namespace

AITER_CTYPES_ERROR_DEF

// The caller must guarantee every page_table ID is in [0, physical_pages).
// unit_scales must contain only 0x7f bytes; validating its GPU contents here
// would require an unwanted synchronization/copy.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    muse_mha_fp8_paged_asm,
    (aiter_tensor_t* q,
     aiter_tensor_t* k,
     aiter_tensor_t* v,
     aiter_tensor_t* page_table,
     aiter_tensor_t* unit_scales,
     aiter_tensor_t* out,
     aiter_tensor_t* lse,
     int64_t kv_len,
     float scalar,
     float value_scale,
     int64_t window_size,
     hipStream_t stream),
    (q, k, v, page_table, unit_scales, out, lse,
     kv_len, scalar, value_scale, window_size, stream))
{
    AITER_CHECK(q && k && v && page_table && unit_scales && out && lse,
                "muse_mha_fp8_paged_asm: all tensor arguments must be non-null");
    AITER_CHECK(kv_len > 0 &&
                kv_len <= std::numeric_limits<int32_t>::max() - (kKvScaleTile - 1),
                "muse_mha_fp8_paged_asm: kv_len must be in [1, INT32_MAX-127] "
                "so kv_len + 127 fits int32");
    AITER_CHECK(window_size >= 0 && window_size <= std::numeric_limits<int32_t>::max(),
                "muse_mha_fp8_paged_asm: window_size must be 0 (full causal) or a "
                "positive int32 sliding-window length");
    AITER_CHECK(std::isfinite(scalar) && scalar > 0.0f,
                "muse_mha_fp8_paged_asm: scalar must be finite and positive");
    AITER_CHECK(std::isfinite(value_scale) && value_scale > 0.0f,
                "muse_mha_fp8_paged_asm: value_scale must be finite and positive");

    AITER_CHECK(q->device_id >= 0,
                "muse_mha_fp8_paged_asm: q must reside on a GPU");
    const int device_id = q->device_id;
    check_tensor_device(q, device_id, "q");
    check_tensor_device(k, device_id, "k");
    check_tensor_device(v, device_id, "v");
    check_tensor_device(page_table, device_id, "page_table");
    check_tensor_device(unit_scales, device_id, "unit_scales");
    check_tensor_device(out, device_id, "out");
    check_tensor_device(lse, device_id, "lse");

    HipDeviceGuard device_guard{device_id};
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict",
                "muse_mha_fp8_paged_asm: only supported on gfx1250, got ", arch_id);

    AITER_CHECK(q->dtype() == AITER_DTYPE_fp8 &&
                k->dtype() == AITER_DTYPE_fp8 &&
                v->dtype() == AITER_DTYPE_fp8,
                "muse_mha_fp8_paged_asm: q/k/v must be fp8");
    AITER_CHECK(page_table->dtype() == AITER_DTYPE_i32,
                "muse_mha_fp8_paged_asm: page_table must be int32");
    AITER_CHECK(unit_scales->dtype() == AITER_DTYPE_u8,
                "muse_mha_fp8_paged_asm: unit_scales must be uint8");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16,
                "muse_mha_fp8_paged_asm: out must be bf16");
    AITER_CHECK(lse->dtype() == AITER_DTYPE_fp32,
                "muse_mha_fp8_paged_asm: lse must be float32");

    AITER_CHECK(q->dim() == 4 && out->dim() == 4 &&
                k->dim() == 4 && v->dim() == 4 &&
                page_table->dim() == 2 && unit_scales->dim() == 1 &&
                lse->dim() == 3,
                "muse_mha_fp8_paged_asm: tensor ranks do not match the required layouts");

    const int64_t batch = q->size(0);
    const int64_t q_len = q->size(1);
    AITER_CHECK(batch > 0 && batch <= kMaxBatch && q->size(2) == kQHeads &&
                q->size(3) == kHeadDim && q_len > 0 && q_len <= kv_len,
                "muse_mha_fp8_paged_asm: q must have shape [batch, q_len, 128, 64] "
                "with 1 <= batch <= 65535 and 0 < q_len <= kv_len");
    AITER_CHECK(k->size(1) == kKvHeads && k->size(2) == kPageSize &&
                k->size(3) == kHeadDim && k->size(0) > 0 &&
                k->size(0) <= std::numeric_limits<int32_t>::max(),
                "muse_mha_fp8_paged_asm: k must have shape "
                "[physical_pages, 16, 256, 64]");
    AITER_CHECK(v->size(0) == k->size(0) && v->size(1) == kKvHeads &&
                v->size(2) == kPageSize && v->size(3) == kHeadDim,
                "muse_mha_fp8_paged_asm: v must match k's paged shape");
    AITER_CHECK(out->size(0) == batch && out->size(1) == q_len &&
                out->size(2) == kQHeads && out->size(3) == kHeadDim,
                "muse_mha_fp8_paged_asm: out must have shape [batch, q_len, 128, 64]");
    AITER_CHECK(lse->size(0) == batch && lse->size(1) == kQHeads &&
                lse->size(2) == q_len,
                "muse_mha_fp8_paged_asm: lse must have shape [batch, 128, q_len]");

    const uint64_t q_seq_stride = kHeadDim;
    const uint64_t q_head_stride = checked_mul_u64(
        static_cast<uint64_t>(q_len), kHeadDim, "q head stride");
    const uint64_t q_batch_stride = checked_mul_u64(
        checked_mul_u64(kQHeads, static_cast<uint64_t>(q_len), "q batch stride"),
        kHeadDim,
        "q batch stride");
    const uint64_t out_seq_stride = checked_mul_u64(kHeadDim, sizeof(uint16_t),
                                                     "out sequence stride");
    const uint64_t out_head_stride = checked_mul_u64(q_head_stride, sizeof(uint16_t),
                                                      "out head stride");
    const uint64_t out_batch_stride = checked_mul_u64(q_batch_stride, sizeof(uint16_t),
                                                       "out batch stride");
    const uint64_t lse_head_stride = checked_mul_u64(
        static_cast<uint64_t>(q_len), sizeof(float), "lse head stride");

    AITER_CHECK(q->stride(0) == static_cast<int64_t>(q_batch_stride) &&
                q->stride(1) == static_cast<int64_t>(q_seq_stride) &&
                q->stride(2) == static_cast<int64_t>(q_head_stride) &&
                q->stride(3) == 1,
                "muse_mha_fp8_paged_asm: q must be bshd [batch,q_len,128,64] "
                "with contiguous BHSD physical layout");
    AITER_CHECK(out->stride(0) == q->stride(0) &&
                out->stride(1) == q->stride(1) &&
                out->stride(2) == q->stride(2) &&
                out->stride(3) == q->stride(3),
                "muse_mha_fp8_paged_asm: out must be bshd [batch,q_len,128,64] "
                "with contiguous BHSD physical layout");

    constexpr int64_t kKPageStride = kKvHeads * kPageSize * kHeadDim;
    constexpr int64_t kKHeadStride = kPageSize * kHeadDim;
    const int64_t physical_pages = k->size(0);
    AITER_CHECK(k->is_contiguous() && v->is_contiguous() &&
                k->stride(0) == kKPageStride && k->stride(1) == kKHeadStride &&
                k->stride(2) == kHeadDim && k->stride(3) == 1 &&
                v->stride(0) == kKPageStride && v->stride(1) == kKHeadStride &&
                v->stride(2) == kHeadDim && v->stride(3) == 1,
                "muse_mha_fp8_paged_asm: k/v must be strictly contiguous "
                "[physical_page,16,256,64]");

    const int64_t required_logical_pages = 1 + (kv_len - 1) / kPageSize;
    AITER_CHECK(page_table->size(0) == batch &&
                page_table->size(1) >= required_logical_pages &&
                page_table->stride(0) == page_table->size(1) &&
                page_table->stride(1) == 1 && page_table->is_contiguous(),
                "muse_mha_fp8_paged_asm: page_table must be contiguous "
                "[batch, >=ceil(kv_len/256)]");
    AITER_CHECK(unit_scales->size(0) > 0 &&
                unit_scales->stride(0) == 1 && unit_scales->is_contiguous(),
                "muse_mha_fp8_paged_asm: unit_scales must be 1-D contiguous uint8");
    AITER_CHECK(lse->is_contiguous() &&
                lse->stride(0) == kQHeads * q_len &&
                lse->stride(1) == q_len && lse->stride(2) == 1,
                "muse_mha_fp8_paged_asm: lse must be contiguous [batch,128,q_len]");

    const uint64_t q_numel = checked_size_product(
        static_cast<uint64_t>(batch), static_cast<uint64_t>(q_len), kQHeads, kHeadDim,
        "q element count");
    const uint64_t kv_numel = checked_size_product(
        static_cast<uint64_t>(physical_pages), kKvHeads, kPageSize, kHeadDim,
        "k/v element count");
    const uint64_t lse_numel = checked_size_product(
        static_cast<uint64_t>(batch), kQHeads, static_cast<uint64_t>(q_len), 1,
        "lse element count");
    const uint64_t page_table_numel = checked_mul_u64(
        static_cast<uint64_t>(batch), static_cast<uint64_t>(page_table->size(1)),
        "page_table element count");
    AITER_CHECK(q->numel() == q_numel && out->numel() == q_numel &&
                k->numel() == kv_numel && v->numel() == kv_numel &&
                lse->numel() == lse_numel &&
                page_table->numel() == page_table_numel &&
                unit_scales->numel() == static_cast<uint64_t>(unit_scales->size(0)),
                "muse_mha_fp8_paged_asm: tensor element counts do not match their shapes");

    // The MX scale buffers are indexed per batch: Q by [batch, head, q_tile*256, 2]
    // and K/V by [batch, kv_head, kv_tile*128, 2]; 4096 bytes cover the
    // over-read of the last tile.
    const uint64_t q_tiles = 1 + (static_cast<uint64_t>(q_len) - 1) / kQTile;
    const uint64_t kv_scale_tiles =
        1 + (static_cast<uint64_t>(kv_len) - 1) / kKvScaleTile;
    const uint64_t q_scale_bytes = checked_add_u64(
        checked_mul_u64(
            static_cast<uint64_t>(batch),
            checked_size_product(kQHeads, q_tiles, kQTile, 2, "q scale size"),
            "q scale size"),
        4096,
        "q scale size");
    const uint64_t kv_scale_bytes = checked_add_u64(
        checked_mul_u64(
            static_cast<uint64_t>(batch),
            checked_size_product(kKvHeads, kv_scale_tiles, kKvScaleTile, 2, "kv scale size"),
            "kv scale size"),
        4096,
        "kv scale size");
    const uint64_t required_scale_bytes =
        q_scale_bytes > kv_scale_bytes ? q_scale_bytes : kv_scale_bytes;
    AITER_CHECK(required_scale_bytes <=
                    static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                "muse_mha_fp8_paged_asm: required_scale_bytes exceeds the shader's "
                "int32 address range");
    AITER_CHECK(static_cast<uint64_t>(unit_scales->numel()) >= required_scale_bytes,
                "muse_mha_fp8_paged_asm: unit_scales needs at least ",
                required_scale_bytes, " bytes");

    const int32_t arg_q_len = checked_i32(static_cast<uint64_t>(q_len), "q_len");
    const int32_t arg_kv_len = checked_i32(static_cast<uint64_t>(kv_len), "kv_len");
    const int32_t arg_q_head_stride = checked_i32(q_head_stride, "q head stride");
    const int32_t arg_q_batch_stride = checked_i32(q_batch_stride, "q batch stride");
    const int32_t arg_out_head_stride = checked_i32(out_head_stride, "out head stride");
    const int32_t arg_out_batch_stride = checked_i32(out_batch_stride, "out batch stride");
    const int32_t arg_lse_head_stride = checked_i32(lse_head_stride, "lse head stride");
    const int32_t page_table_batch_stride = checked_i32(
        checked_mul_u64(static_cast<uint64_t>(page_table->size(1)),
                        sizeof(int32_t),
                        "page_table batch stride"),
        "page_table batch stride");
    // The kernel forms batch offsets with 32-bit scalar multiplies.
    const uint64_t batch_u = static_cast<uint64_t>(batch);
    checked_i32(checked_mul_u64(batch_u, q_batch_stride, "q extent"), "q extent");
    checked_i32(checked_mul_u64(batch_u, out_batch_stride, "out extent"), "out extent");
    checked_i32(checked_mul_u64(batch_u,
                                checked_mul_u64(kQHeads, lse_head_stride, "lse extent"),
                                "lse extent"),
                "lse extent");
    checked_i32(checked_mul_u64(batch_u,
                                static_cast<uint64_t>(page_table_batch_stride),
                                "page_table extent"),
                "page_table extent");

    // A paired launch has ceil(q_tiles / 2) * 128 * batch workgroups. With at
    // most two tiles in total, one workgroup per tile fills the GPU better.
    const bool unpaired = q_tiles * batch_u <= kUnpairedMaxTiles;

    KernelArgs args{};
    args.ptr_O = out->data_ptr();
    args.ptr_Q = q->data_ptr();
    args.ptr_K = k->data_ptr();
    args.ptr_V = v->data_ptr();
    args.ptr_LSE = lse->data_ptr();
    args.scalar = scalar;
    args.q_seq_len = arg_q_len;
    args.stride_q_seq = static_cast<int32_t>(q_seq_stride);
    args.stride_q_head = arg_q_head_stride;
    args.stride_q_batch = arg_q_batch_stride;
    args.gqa = static_cast<int32_t>(kGqa);
    args.stride_k_seq = static_cast<int32_t>(kHeadDim);
    args.stride_k_head = static_cast<int32_t>(kKHeadStride);
    args.stride_k_batch = 0; // All batches share one physical page pool.
    args.kv_seq_len = arg_kv_len;
    args.q_head_num = static_cast<int32_t>(kQHeads);
    args.stride_v_seq = static_cast<int32_t>(kHeadDim);
    args.stride_v_head = static_cast<int32_t>(kKHeadStride);
    args.stride_v_batch = 0; // All batches share one physical page pool.
    args.ptr_QScale = unit_scales->data_ptr();
    args.ptr_KScale = unit_scales->data_ptr();
    args.ptr_VScale = unit_scales->data_ptr();
    args.stride_q_tg = kQTileStride;
    args.opt = unpaired ? kOptUnpaired : 0;
    args.lse = 1;
    args.stride_o_seq = static_cast<int32_t>(out_seq_stride);
    args.stride_o_head = arg_out_head_stride;
    args.stride_o_batch = arg_out_batch_stride;
    args.stride_lse_head = arg_lse_head_stride;
    args.value_scale = value_scale;
    args.page_table = page_table->data_ptr();
    args.page_table_batch_stride = page_table_batch_stride;
    args.window_size = static_cast<int32_t>(window_size);

    size_t arg_size = sizeof(args);
    const int32_t gdx = checked_i32(unpaired ? q_tiles : (q_tiles + 1) / 2, "grid.x");
    static AiterAsmKernel kernel("muse_mha_fp8_paged",
                                 "muse_mha_fp8_paged/muse_mha_fp8_paged.co");
    kernel.launch_kernel({&args,
                          &arg_size,
                          gdx,
                          static_cast<int>(kQHeads),
                          static_cast<int>(batch),
                          kKernelBdx,
                          1,
                          1,
                          stream});
}
