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
//   reduce : merges the S > 1 partials (O / l in fp32, LSE in the log2 domain);
//            grid (batch * q_len, kv_heads, 1), 128 threads.
//   ps8 / ps8_q8 / ps8_h2 : persistent-scheduling (PS8 = PS7R + PS7H's Hkv 2 object + cluster
//            launch + WMMA reuse) variant with the split reduce fused into the launch
//            (pa_muse_fp8_ps_metadata / pa_muse_fp8_ps_asm, second half of this file).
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
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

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
    uint32_t reserved_stride;     // 0x70
    uint32_t log2_splits;         // 0x74
    float* partial_o;             // 0x78
    float* partial_lse;           // 0x80
};
static_assert(sizeof(KernelArgs) == 136, "pa_muse_fp8: KernelArgs must be 136 B");
static_assert(offsetof(KernelArgs, unused_sink) == 0x30 && offsetof(KernelArgs, q_len) == 0x38 &&
                  offsetof(KernelArgs, kv_heads) == 0x54 &&
                  offsetof(KernelArgs, output_stride_bytes) == 0x60 &&
                  offsetof(KernelArgs, ring_slots) == 0x6C && offsetof(KernelArgs, log2_splits) == 0x74 &&
                  offsetof(KernelArgs, partial_o) == 0x78 && offsetof(KernelArgs, partial_lse) == 0x80,
              "pa_muse_fp8: KernelArgs offsets");

constexpr int kHeadDim  = 64;
constexpr int kPageSize = 64;
constexpr int kGqa      = 8;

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

// splits: power of two in [1, 32]; with splits > 1 partial_o (fp32, rows * splits * 64)
// and partial_lse (fp32, rows * splits) are required, rows = batch * q_len * kv_heads * 8.
// ring_slots: K/V pages resident in the LDS ring, 2..8 (4 is the tuned default).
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
    AITER_CHECK(splits >= 1 && splits <= 32 && (splits & (splits - 1)) == 0,
                "pa_muse_fp8_asm: splits must be a power of two in [1, 32], got ", splits);
    AITER_CHECK(ring_slots >= 2 && ring_slots <= 8,
                "pa_muse_fp8_asm: ring_slots must be in [2, 8], got ", ring_slots);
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
        AITER_CHECK(rows * splits * kHeadDim * 4 <= (int64_t(1) << 32),
                    "pa_muse_fp8_asm: partial_o exceeds the kernels' 32-bit offsets");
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

// ---------------------------------------------------------------------------------------
// Persistent-scheduling mode: PS8 (PA_MUSE_FP8_PS8.sp3, host reference muse_fp8_ps8.h): PS7R (PS6,
// same attention code and numerics, with a wait mode that stays correct when not every workgroup
// is resident, see "wait" below) + PS7H's Hkv 2 verify object + PS7K's cluster launch + PS7E's WMMA
// operand reuse (bitwise equal).
//
// One launch computes the attention of every work item and merges the split requests (the
// split reduce is fused). Three code objects of the same source (csv kinds ps8 / ps8_q8 / ps8_h2):
//   ps8     : 256 VGPRs, 32 * q_len * kv_heads / 2 threads; decode, Hkv 2 (when ps8_h2 does not
//             run), and Hkv 4 verify when the pipelined loop does not apply (more workers than CUs).
//   ps8_q8  : 512 VGPRs, 8 waves (4 compute waves, the TDM producer, 3 merge-only waves);
//             Hkv 4 q_len 8 with the pipelined verify loop.
//   ps8_h2  : 512 VGPRs, 8 waves, one workgroup per CU; Hkv 2 q_len 8 in wait mode (or without split
//             rows) when ceil(workers / 2) workgroups are resident: workgroup g runs metadata workers
//             2 g and 2 g + 1 (two LDS rings fed by one TDM producer; rows bitwise equal to ps8's on
//             the same metadata). Grid ceil(workers / 2), kernarg 0x74 = workers, 0x6c = its ring
//             (h2_slots, default 5), LDS 2 h2_slots 18432 + 576 bytes. A piece counts 2 waves in the
//             counters; the pair-aware metadata (stall_pages, 8 by default) balances the two halves.
// Cluster launch (cluster = C, 0 = off): clusters of C workgroups (hipDrvLaunchKernelEx with
// hipLaunchAttributeClusterDimension); the kernels take worker id = cluster id * C + rank when
// launched with clusters (IB_STS2), the workgroup id otherwise. The grid must be a multiple of C:
// the metadata pads work_indptr with empty workers (pa_muse_fp8_ps_metadata, work_indptr longer than
// workers + 1), ps8_h2 pads its own grid. Used only on a stream whose CU mask enables every CU
// (hipExtStreamGetCUMask): a cluster launch on a CU-masked stream may never be dispatched. A cluster
// launch also waits for whole free shader engines: a concurrent kernel on another stream that holds
// a few CUs of every SE delays it until that kernel ends (plain launches start on the free CUs).
// Grid (workers, 1, 1), workers = work_indptr.numel() - 1. Worker t walks
// work_info[work_indptr[t] .. work_indptr[t + 1]) (aiter PaWorkInfo: an item covers all KV
// heads, query rows [qo_start, qo_start + q_len) and pages kv_indices[kv_start .. kv_end) of
// request batch_idx). Direct items (partial_qo_loc == -1) write `out`; split items write
// split_o fp16 [split_rows, heads, 64] (O / l) and split_lse fp32 [split_rows, heads]
// (log2-domain LSE) with device-scope stores and arrive on their group's 64-byte counter;
// the mergers of a group then merge it into `out`. Sinks (fp32 [heads], natural log) apply
// to every row. Fuse modes:
//   wait (1): a worker's last item that is a split piece merges a share of its group after
//             all pieces arrived. Fast when every workgroup is resident; the entry point falls
//             back to last when the occupancy says they cannot all be. When fewer are resident
//             at run time (other streams' kernels hold CUs, CU-masked streams), a merger stops
//             polling after `timeout_us` and leaves its share to the group's completion, which
//             then merges the whole group (last-arrival style): the output stays correct, the
//             counters end zero; `status` (optional, 4 int32, zeroed by the caller, the kernel
//             adds) counts [0] timed-out mergers and fallback merges of a whole group [1] by a
//             merger ready after a timeout, [2] by the group's last F add, [3] by a worker's
//             exit check. Needs a merger in every group and at most one non-last split item
//             per worker (pa_muse_fp8_ps_metadata info[5]).
//   last (0): the item whose arrival completes a group merges all of it (always safe, slow
//             for long groups).
//   off  (2): timing only, split rows are not merged.
// Every launch leaves the counters zero: zero them once, reuse them, but never share them
// between launches that may run concurrently.
// The metadata (pa_muse_fp8_ps_metadata, host side) is PS6's cost-aware generator: aiter's
// serial get_pa_metadata_v1 generator (num_heads_k = 1, GQA 8, kv_granularity = block_size
// = 64) or, when its worst worker cost is lower, a greedy fill with a bisected per-worker
// cost cap charging `item_pages` pages per extra item of a worker (PS7S: 16 for verify, 12 for
// decode by default); with stall_pages > 0 (Hkv 2 verify on ps8_h2) PS7H's pair-aware fill: the
// workers 2 g / 2 g + 1 run in lockstep, so an extra item costs stall_pages in both.
// ---------------------------------------------------------------------------------------
namespace {

// 184 bytes: the grid KernelArgs (page_table / table_stride / log2_splits / partial_* unused)
// followed by the PS metadata pointers (muse_fp8_ps.h), then the fused-reduce fields
// (muse_fp8_ps5.h detail::KernelArgs) -> 240 bytes.
struct Ps6KernelArgs
{
    KernelArgs base;
    const void* kv_indptr;          // 0x88
    const void* kv_indices;         // 0x90
    const void* work_indptr;        // 0x98
    const void* work_info;          // 0xa0
    void* split_o;                  // 0xa8 fp16
    void* split_lse;                // 0xb0 fp32
    const void* reduce_indptr;      // 0xb8 (not read by the kernel)
    const void* reduce_partial_map; // 0xc0
    const void* request_table;      // 0xc8 int4 per request
    void* counters;                 // 0xd0 64 B per reduce group
    const float* sinks;             // 0xd8 nullable
    uint32_t mode;                  // 0xe0 0 last, 1 wait, 2 off
    uint32_t timeout;               // 0xe4 poll limit, 10 ns ticks
    uint32_t* status;               // 0xe8 status words (nullable)
};
static_assert(sizeof(Ps6KernelArgs) == 240, "pa_muse_fp8_ps: Ps6KernelArgs must be 240 B");
static_assert(offsetof(Ps6KernelArgs, kv_indptr) == 0x88 &&
                  offsetof(Ps6KernelArgs, kv_indices) == 0x90 &&
                  offsetof(Ps6KernelArgs, work_indptr) == 0x98 &&
                  offsetof(Ps6KernelArgs, work_info) == 0xa0 &&
                  offsetof(Ps6KernelArgs, split_o) == 0xa8 &&
                  offsetof(Ps6KernelArgs, split_lse) == 0xb0 &&
                  offsetof(Ps6KernelArgs, reduce_indptr) == 0xb8 &&
                  offsetof(Ps6KernelArgs, reduce_partial_map) == 0xc0 &&
                  offsetof(Ps6KernelArgs, request_table) == 0xc8 &&
                  offsetof(Ps6KernelArgs, counters) == 0xd0 &&
                  offsetof(Ps6KernelArgs, sinks) == 0xd8 && offsetof(Ps6KernelArgs, mode) == 0xe0 &&
                  offsetof(Ps6KernelArgs, timeout) == 0xe4 && offsetof(Ps6KernelArgs, status) == 0xe8,
              "pa_muse_fp8_ps: Ps6KernelArgs offsets");

constexpr int64_t kMaxPsWorkers     = int64_t(1) << 20;
constexpr int64_t kMaxPsSplitRows   = int64_t(1) << 24;
constexpr int64_t kPsCounterBytes   = 64;
constexpr uint32_t kPsQ8Waves       = 8; // HKV_Q8W of the ps8_q8 object
constexpr uint32_t kPsH2Waves       = 8; // ps8_h2: 4 compute waves, the producer, 3 merge waves
constexpr int64_t kPsH2SlotBytes    = 2 * 64 * (2 * 64 + 16); // one Hkv 2 ring slot (K + V)
constexpr int64_t kPsStatusWords    = 4;
constexpr int kPsMaxCluster         = 16;

// Every CU of the device is enabled in the stream's CU mask (a cluster launch on a CU-masked stream
// may never be dispatched).
bool stream_all_cus(hipStream_t stream)
{
    uint32_t mask[64] = {};
    if(hipExtStreamGetCUMask(stream, 64, mask) != hipSuccess)
        return false;
    int64_t bits = 0;
    for(uint32_t w : mask)
        bits += __builtin_popcount(w);
    return bits >= (int64_t)get_num_cu_func();
}

AiterAsmKernel* load_ps_kernel(const std::string& arch_id, const char* kind)
{
    static SynchronizedCache<std::string_view, AiterAsmKernel> ps_kernels;
    const auto& cfg     = find_kernel(arch_id, kind);
    const char* name    = cfg.knl_name.c_str();
    const char* co_name = cfg.co_name.c_str();
    return &ps_kernels.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
}

// Workgroups of `kernel` resident on the device at once (occupancy per CU x CUs), cached.
uint32_t resident_workgroups(AiterAsmKernel* kernel, int threads, size_t lds_bytes)
{
    static std::mutex lock;
    static std::map<std::tuple<int, const void*, int, size_t>, uint32_t> cache;
    int device = 0;
    HIP_CALL(hipGetDevice(&device));
    const auto key = std::make_tuple(device, (const void*)kernel, threads, lds_bytes);
    std::lock_guard<std::mutex> guard(lock);
    if(auto it = cache.find(key); it != cache.end())
        return it->second;
    // AiterAsmKernel registers its function under its (private) AiterAsmKernelFast base.
    const void* symbol = static_cast<const void*>((AiterAsmKernelFast*)kernel);
    hipFunction_t function = nullptr;
    int per_cu             = 0;
    AITER_CHECK(hipGetFuncBySymbol(&function, symbol) == hipSuccess && function != nullptr,
                "pa_muse_fp8_ps_asm: cannot resolve the PS8 kernel");
    AITER_CHECK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                    &per_cu, function, threads, lds_bytes) == hipSuccess,
                "pa_muse_fp8_ps_asm: occupancy query failed");
    const uint32_t resident = uint32_t(per_cu) * get_num_cu_func();
    cache.emplace(key, resident);
    return resident;
}

void check_dev_i32(const aiter_tensor_t* t, const char* name, int device, int64_t min_numel)
{
    AITER_CHECK(t != nullptr, "pa_muse_fp8_ps_asm: ", name, " must be non-null");
    AITER_CHECK(t->dtype() == AITER_DTYPE_i32 && t->is_contiguous() && t->device_id == device,
                "pa_muse_fp8_ps_asm: ", name,
                " must be a contiguous int32 tensor on the device of Q");
    AITER_CHECK((int64_t)t->numel() >= min_numel, "pa_muse_fp8_ps_asm: ", name, " needs at least ",
                min_numel, " elements, got ", t->numel());
}

// ------------------------------------------------------------ host metadata (PS6)
namespace ps6meta {

struct WorkInfo
{
    int32_t batch_idx, partial_qo_loc, qo_start, qo_end, kv_start, kv_end, kv_offset, q_head_range;
};
static_assert(sizeof(WorkInfo) == 32, "PaWorkInfo is 8 int32");

struct Metadata
{
    std::vector<int32_t> kv_indptr, work_indptr, reduce_indptr, reduce_final_map, reduce_partial_map;
    std::vector<WorkInfo> work_info;
    int32_t split_rows = 0;
};

// aiter's serial generator kn_get_pa_metadata_v1_2 specialised to num_heads_k = 1, GQA 8, causal,
// uniform q_len, kv_granularity = block_size = 64 (muse_fp8_ps_meta.h): identical to
// get_pa_metadata_v1 when `workers` is the CU count.
bool make_serial(const std::vector<int32_t>& context_lens, int32_t q_len, int32_t workers, Metadata& meta)
{
    const int32_t batch = int32_t(context_lens.size());
    meta                = Metadata{};
    meta.kv_indptr.assign(batch + 1, 0);
    std::vector<int32_t> blocks(batch);
    int64_t sum_blocks = 0;
    for(int32_t b = 0; b < batch; ++b)
    {
        if(context_lens[b] < q_len)
            return false;
        blocks[b] = (context_lens[b] + kPageSize - 1) / kPageSize;
        sum_blocks += blocks[b];
        meta.kv_indptr[b + 1] = meta.kv_indptr[b] + blocks[b];
        if(sum_blocks > INT32_MAX / 2)
            return false;
    }
    const int32_t average = int32_t(sum_blocks / workers), reminder = int32_t(sum_blocks % workers);
    const int32_t q_head_range = kGqa << 16;
    meta.work_indptr.assign(workers + 1, 0);
    meta.reduce_indptr.assign(batch + 1, 0);
    int32_t cid = 0, num_works = 0, last_reduce = 0, groups = 0;
    int32_t cur = 0, block = 0, n_split = 0, kv_begin = 0, kv_end = blocks[0], partial = 0;
    auto emit = [&](int32_t consuming, int32_t loc) {
        WorkInfo w{};
        w.batch_idx      = cur;
        w.partial_qo_loc = loc;
        w.qo_start       = cur * q_len;
        w.qo_end         = w.qo_start + q_len;
        w.kv_start       = kv_begin + block;
        w.kv_end         = std::min(w.kv_start + consuming, kv_end);
        w.q_head_range   = q_head_range;
        meta.work_info.push_back(w);
        ++num_works;
        return w;
    };
    while(cid < workers)
    {
        int32_t payload = cid < reminder ? average + 1 : average;
        while(cur < batch)
        {
            const int32_t remain = blocks[cur] - block;
            if(payload >= remain)
            {
                if(n_split > 0)
                {
                    const int32_t splits = n_split + 1;
                    const WorkInfo w     = emit(remain, partial);
                    meta.reduce_indptr[groups + 1] = last_reduce + splits;
                    meta.reduce_final_map.push_back(w.qo_start);
                    meta.reduce_final_map.push_back(w.qo_end);
                    for(int32_t s = 0; s < splits; ++s)
                        meta.reduce_partial_map.push_back(partial - (n_split - s) * q_len);
                    partial += q_len;
                    last_reduce += splits;
                    ++groups;
                }
                else
                    emit(remain, -1);
                payload -= remain;
                if(++cur < batch)
                {
                    kv_begin = kv_end;
                    kv_end   = kv_begin + blocks[cur];
                    block = n_split = 0;
                }
            }
            else
            {
                if(payload > 0)
                {
                    emit(payload, partial);
                    partial += q_len;
                    block += payload;
                    ++n_split;
                }
                break;
            }
        }
        meta.work_indptr[cid + 1] = num_works;
        ++cid;
        if(cur == batch)
            break;
    }
    for(int32_t i = cid; i <= workers; ++i)
        meta.work_indptr[i] = num_works;
    for(int32_t i = groups; i <= batch; ++i)
        meta.reduce_indptr[i] = last_reduce;
    meta.split_rows = partial;
    return true;
}

double max_worker_cost(const Metadata& m, double item_pages)
{
    double worst = 0;
    for(size_t w = 0; w + 1 < m.work_indptr.size(); ++w)
    {
        double cost = 0;
        for(int32_t i = m.work_indptr[w]; i < m.work_indptr[w + 1]; ++i)
            cost += m.work_info[i].kv_end - m.work_info[i].kv_start +
                    (i > m.work_indptr[w] ? item_pages : 0);
        worst = std::max(worst, cost);
    }
    return worst;
}

// muse_fp8_ps6::make_metadata_balanced: greedy fill (workers in KV order, requests cut where a
// worker's cost cap ends, item_pages charged per extra item) with the smallest feasible cap
// (bisection); the serial generator's metadata is kept when its worst worker cost is not higher.
// Returns true if the cost-aware metadata was chosen.
bool make_balanced(const std::vector<int32_t>& context_lens,
                   int32_t q_len,
                   int32_t workers,
                   double item_pages,
                   Metadata& meta)
{
    if(item_pages <= 0)
        return false;
    const int32_t batch                 = int32_t(context_lens.size());
    const std::vector<int32_t> kv_indptr = meta.kv_indptr;
    const double pages                   = kv_indptr[batch];
    struct Cut
    {
        int32_t worker, b, start, end;
    };
    std::vector<Cut> cuts;
    auto fill = [&](double budget) {
        cuts.clear();
        int32_t b = 0, at = kv_indptr[0];
        for(int32_t w = 0; w < workers && b < batch; ++w)
        {
            double left = budget;
            bool first  = true;
            while(b < batch)
            {
                if(!first)
                    left -= item_pages;
                const int32_t take =
                    std::min<int32_t>(kv_indptr[b + 1] - at, int32_t(std::floor(left + 1e-9)));
                if(take <= 0)
                {
                    if(!first)
                        left += item_pages;
                    break;
                }
                cuts.push_back({w, b, at, at + take});
                left -= take;
                at += take;
                first = false;
                if(at == kv_indptr[b + 1])
                    ++b;
                else
                    break;
            }
        }
        return b == batch;
    };
    double lo = pages / workers, hi = pages / workers + item_pages * batch + 2;
    if(!fill(hi))
        return false;
    for(int it = 0; it < 48; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        (fill(mid) ? hi : lo) = mid;
    }
    fill(hi);
    Metadata cost{};
    cost.kv_indptr = kv_indptr;
    cost.work_indptr.assign(workers + 1, 0);
    cost.reduce_indptr.assign(batch + 1, 0);
    std::vector<int32_t> pieces(batch, 0), locs;
    for(const Cut& c : cuts)
        ++pieces[c.b];
    int32_t partial = 0, group = 0, last_reduce = 0;
    for(size_t i = 0; i < cuts.size(); ++i)
    {
        const Cut& c = cuts[i];
        WorkInfo w{};
        w.batch_idx      = c.b;
        w.qo_start       = c.b * q_len;
        w.qo_end         = w.qo_start + q_len;
        w.kv_start       = c.start;
        w.kv_end         = c.end;
        w.q_head_range   = kGqa << 16;
        w.partial_qo_loc = pieces[c.b] > 1 ? partial : -1;
        if(pieces[c.b] > 1)
        {
            locs.push_back(partial);
            partial += q_len;
            if(c.end == kv_indptr[c.b + 1])
            {
                cost.reduce_final_map.push_back(w.qo_start);
                cost.reduce_final_map.push_back(w.qo_end);
                cost.reduce_partial_map.insert(cost.reduce_partial_map.end(), locs.begin(), locs.end());
                last_reduce += int32_t(locs.size());
                cost.reduce_indptr[++group] = last_reduce;
                locs.clear();
            }
        }
        cost.work_info.push_back(w);
        cost.work_indptr[c.worker + 1] = int32_t(i + 1);
    }
    for(int32_t w = 1; w <= workers; ++w)
        cost.work_indptr[w] = std::max(cost.work_indptr[w], cost.work_indptr[w - 1]);
    for(int32_t g = group + 1; g <= batch; ++g)
        cost.reduce_indptr[g] = last_reduce;
    cost.split_rows = partial;
    if(max_worker_cost(cost, item_pages) < max_worker_cost(meta, item_pages))
    {
        meta = std::move(cost);
        return true;
    }
    return false;
}

// muse_fp8_ps7h::make_metadata_h2 (PS7H): PS6's balanced fill over pairs of workers (2 g, 2 g + 1)
// that run in lockstep on the ps8_h2 object: an extra item of a worker costs item_pages in its half
// and stall_pages in both halves (the partner's budget shrinks by stall_pages per extra item of the
// other half; three refills settle a pair). Always replaces the serial metadata (returns true).
bool make_h2(const std::vector<int32_t>& context_lens,
             int32_t q_len,
             int32_t workers,
             double item_pages,
             double stall_pages,
             Metadata& meta)
{
    const int32_t batch                 = int32_t(context_lens.size());
    const std::vector<int32_t> kv_indptr = meta.kv_indptr;
    const double pages                   = kv_indptr[batch];
    struct Cut
    {
        int32_t worker, b, start, end;
    };
    std::vector<Cut> cuts;
    int32_t b = 0, at = 0;
    auto half = [&](int32_t w, double left) {
        int extras = 0;
        bool first = true;
        while(b < batch)
        {
            if(!first)
                left -= item_pages + stall_pages;
            const int32_t take =
                std::min<int32_t>(kv_indptr[b + 1] - at, int32_t(std::floor(left + 1e-9)));
            if(take <= 0)
                break;
            cuts.push_back({w, b, at, at + take});
            left -= take;
            at += take;
            extras += !first;
            first = false;
            if(at == kv_indptr[b + 1])
                ++b;
            else
                break;
        }
        return extras;
    };
    auto fill = [&](double budget) {
        cuts.clear();
        b  = 0;
        at = kv_indptr[0];
        for(int32_t w = 0; w < workers && b < batch; w += 2)
        {
            const int32_t b0 = b, at0 = at;
            const size_t n0  = cuts.size();
            int assumed      = 0;
            for(int it = 0; it < 3; ++it)
            {
                b  = b0;
                at = at0;
                cuts.resize(n0);
                const int ea = half(w, budget - stall_pages * assumed);
                const int eb = w + 1 < workers ? half(w + 1, budget - stall_pages * ea) : 0;
                if(eb == assumed)
                    break;
                assumed = eb;
            }
        }
        return b == batch;
    };
    double lo = pages / workers, hi = pages / workers + (item_pages + 2 * stall_pages) * batch + 2;
    if(!fill(hi))
        return false;
    for(int it = 0; it < 48; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        (fill(mid) ? hi : lo) = mid;
    }
    fill(hi);
    Metadata cost{};
    cost.kv_indptr = kv_indptr;
    cost.work_indptr.assign(workers + 1, 0);
    cost.reduce_indptr.assign(batch + 1, 0);
    std::vector<int32_t> pieces(batch, 0), locs;
    for(const Cut& c : cuts)
        ++pieces[c.b];
    int32_t partial = 0, group = 0, last_reduce = 0;
    for(size_t i = 0; i < cuts.size(); ++i)
    {
        const Cut& c = cuts[i];
        WorkInfo w{};
        w.batch_idx      = c.b;
        w.qo_start       = c.b * q_len;
        w.qo_end         = w.qo_start + q_len;
        w.kv_start       = c.start;
        w.kv_end         = c.end;
        w.q_head_range   = kGqa << 16;
        w.partial_qo_loc = pieces[c.b] > 1 ? partial : -1;
        if(pieces[c.b] > 1)
        {
            locs.push_back(partial);
            partial += q_len;
            if(c.end == kv_indptr[c.b + 1])
            {
                cost.reduce_final_map.push_back(w.qo_start);
                cost.reduce_final_map.push_back(w.qo_end);
                cost.reduce_partial_map.insert(cost.reduce_partial_map.end(), locs.begin(), locs.end());
                last_reduce += int32_t(locs.size());
                cost.reduce_indptr[++group] = last_reduce;
                locs.clear();
            }
        }
        cost.work_info.push_back(w);
        cost.work_indptr[c.worker + 1] = int32_t(i + 1);
    }
    for(int32_t w = 1; w <= workers; ++w)
        cost.work_indptr[w] = std::max(cost.work_indptr[w], cost.work_indptr[w - 1]);
    for(int32_t g = group + 1; g <= batch; ++g)
        cost.reduce_indptr[g] = last_reduce;
    cost.split_rows = partial;
    meta            = std::move(cost);
    return true;
}

} // namespace ps6meta

} // namespace

// Host-side PS8 metadata (no GPU work). All tensors are contiguous int32 on the CPU:
//   context_lens [batch] (KV lengths incl. the q_len new tokens, >= q_len)
//   work_indptr [>= workers + 1]: entries past workers + 1 are empty workers (padding of a cluster
//   launch's grid, = the last value), work_info [>= batch + workers, 8], reduce_indptr [batch + 1],
//   reduce_final_map [batch, 2], reduce_partial_map [>= batch + workers],
//   request_table [batch, 4] = {group (-1: direct), pieces n, reduce_indptr[group], mergers p},
//   info [8] = {work items, split rows, reduce groups, partial-map entries, largest group,
//               wait mode possible (every group has a merger and no worker has more than one
//               split item before its last item), largest items per worker,
//               1 if the cost-aware fill was chosen (0: aiter's serial metadata)}.
// item_pages <= 0 gives aiter's get_pa_metadata_v1 metadata. stall_pages > 0 (with item_pages > 0):
// PS7H's pair-aware fill for the ps8_h2 object. Unused tails are zero.
AITER_CTYPES_DEFINE_ENTRYPOINT(
    pa_muse_fp8_ps_metadata,
    (aiter_tensor_t* context_lens,
     aiter_tensor_t* work_indptr,
     aiter_tensor_t* work_info,
     aiter_tensor_t* reduce_indptr,
     aiter_tensor_t* reduce_final_map,
     aiter_tensor_t* reduce_partial_map,
     aiter_tensor_t* request_table,
     aiter_tensor_t* info,
     int q_len,
     int workers,
     float item_pages,
     float stall_pages,
     hipStream_t stream),
    (context_lens, work_indptr, work_info, reduce_indptr, reduce_final_map, reduce_partial_map,
     request_table, info, q_len, workers, item_pages, stall_pages, stream))
{
    (void)stream;
    constexpr const char* fn = "pa_muse_fp8_ps_metadata";
    const aiter_tensor_t* all[] = {context_lens, work_indptr, work_info, reduce_indptr,
                                   reduce_final_map, reduce_partial_map, request_table, info};
    for(const aiter_tensor_t* t : all)
        AITER_CHECK(t && t->is_cpu() && t->dtype() == AITER_DTYPE_i32 && t->is_contiguous(), fn,
                    ": every tensor must be a contiguous int32 CPU tensor");
    const int64_t batch = context_lens->numel();
    AITER_CHECK(q_len == 1 || q_len == 8, fn, ": q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(batch >= 1 && batch <= INT32_MAX / 16, fn, ": bad batch ", batch);
    AITER_CHECK(workers >= 1 && workers <= kMaxPsWorkers, fn, ": workers must be in [1, ",
                kMaxPsWorkers, "], got ", workers);
    const int64_t cap = batch + workers;
    const int64_t grid_workers = (int64_t)work_indptr->numel() - 1;
    AITER_CHECK(grid_workers >= workers && grid_workers <= kMaxPsWorkers &&
                    (int64_t)work_info->numel() >= 8 * cap &&
                    (int64_t)reduce_indptr->numel() == batch + 1 &&
                    (int64_t)reduce_final_map->numel() >= 2 * batch &&
                    (int64_t)reduce_partial_map->numel() >= cap &&
                    (int64_t)request_table->numel() >= 4 * batch && info->numel() >= 8,
                fn, ": output tensors too small");

    const int32_t* lens = static_cast<const int32_t*>(context_lens->data_ptr());
    const std::vector<int32_t> lengths(lens, lens + batch);
    ps6meta::Metadata m;
    AITER_CHECK(ps6meta::make_serial(lengths, q_len, workers, m), fn,
                ": every context length must be >= q_len (and the total < 2^30 pages)");
    const bool balanced = item_pages > 0 && stall_pages > 0
                              ? ps6meta::make_h2(lengths, q_len, workers, item_pages, stall_pages, m)
                              : ps6meta::make_balanced(lengths, q_len, workers, item_pages, m);
    AITER_CHECK((int64_t)m.work_info.size() <= cap && (int64_t)m.reduce_partial_map.size() <= cap,
                fn, ": internal metadata bound exceeded");

    // Reduce group of each request, mergers (a group's pieces that are their worker's last item).
    const int64_t groups = (int64_t)m.reduce_final_map.size() / 2;
    std::vector<int32_t> group_of(batch, -1), mergers(groups, 0);
    for(int64_t g = 0; g < groups; ++g)
        if(m.reduce_indptr[g + 1] > m.reduce_indptr[g])
            group_of[m.reduce_final_map[2 * g] / q_len] = int32_t(g);
    int32_t max_items = 0, max_deferred = 0;
    for(int32_t w = 0; w < workers; ++w)
    {
        max_items = std::max(max_items, m.work_indptr[w + 1] - m.work_indptr[w]);
        int32_t deferred = 0; // split items before the worker's last item (PS7R's exit check keeps one)
        for(int32_t i = m.work_indptr[w]; i + 1 < m.work_indptr[w + 1]; ++i)
            deferred += m.work_info[i].partial_qo_loc >= 0;
        max_deferred = std::max(max_deferred, deferred);
        const int32_t last = m.work_indptr[w + 1] - 1;
        if(last >= m.work_indptr[w] && m.work_info[last].partial_qo_loc >= 0)
            ++mergers[group_of[m.work_info[last].batch_idx]];
    }
    int32_t max_pieces = 0, all_mergers = 1;
    for(int64_t g = 0; g < groups; ++g)
    {
        max_pieces = std::max(max_pieces, m.reduce_indptr[g + 1] - m.reduce_indptr[g]);
        all_mergers &= mergers[g] > 0;
    }

    std::memcpy(work_indptr->data_ptr(), m.work_indptr.data(), (workers + 1) * sizeof(int32_t));
    for(int64_t w = workers + 1; w <= grid_workers; ++w) // empty padding workers
        static_cast<int32_t*>(work_indptr->data_ptr())[w] = m.work_indptr[workers];
    std::memset(work_info->data_ptr(), 0, work_info->numel() * sizeof(int32_t));
    std::memcpy(work_info->data_ptr(), m.work_info.data(), m.work_info.size() * sizeof(ps6meta::WorkInfo));
    std::memcpy(reduce_indptr->data_ptr(), m.reduce_indptr.data(), (batch + 1) * sizeof(int32_t));
    std::memset(reduce_final_map->data_ptr(), 0, reduce_final_map->numel() * sizeof(int32_t));
    std::memcpy(reduce_final_map->data_ptr(), m.reduce_final_map.data(),
                m.reduce_final_map.size() * sizeof(int32_t));
    std::memset(reduce_partial_map->data_ptr(), 0, reduce_partial_map->numel() * sizeof(int32_t));
    std::memcpy(reduce_partial_map->data_ptr(), m.reduce_partial_map.data(),
                m.reduce_partial_map.size() * sizeof(int32_t));
    int32_t* table = static_cast<int32_t*>(request_table->data_ptr());
    std::memset(table, 0, request_table->numel() * sizeof(int32_t));
    for(int64_t b = 0; b < batch; ++b)
    {
        const int32_t g = group_of[b];
        table[4 * b]    = g;
        if(g < 0)
            continue;
        table[4 * b + 1] = m.reduce_indptr[g + 1] - m.reduce_indptr[g];
        table[4 * b + 2] = m.reduce_indptr[g];
        table[4 * b + 3] = mergers[g];
    }
    int32_t* out = static_cast<int32_t*>(info->data_ptr());
    out[0]       = int32_t(m.work_info.size());
    out[1]       = m.split_rows;
    out[2]       = int32_t(groups);
    out[3]       = int32_t(m.reduce_partial_map.size());
    out[4]       = max_pieces;
    out[5]       = all_mergers && max_deferred <= 1;
    out[6]       = max_items;
    out[7]       = balanced ? 1 : 0;
    return 0;
}

// PS8 attention with the fused split reduce. Returns the launch configuration:
// bits 0-1 = fuse mode used (0 last, 1 wait, 2 off), bit 2 = the ps8_q8 object ran, bit 3 = the
// ps8_h2 object ran, bits 8-12 = cluster size of the launch (0: plain launch).
//   pipe      : -1 auto (pipelined verify loop when workers <= CUs), 0 / 1 forced.
//   fuse_mode : 1 wait (falls back to last when the workers are not all resident; pass 1 only
//               if pa_muse_fp8_ps_metadata's info[5] is 1), 0 last, 2 off (timing only).
//   timeout_us: wait-mode poll limit per merger (then the group's completion merges its share).
//   status    : nullable int32 [>= 4] status words (see the header of this section).
//   use_q8    : -1 auto (Hkv 4, q_len 8 and the pipelined loop), 0 never, 1 whenever Hkv 4 q_len 8.
//   use_h2    : -1 auto (Hkv 2, q_len 8, wait mode or no split rows, ceil(workers / 2) workgroups
//               resident), 0 never.
//   h2_slots  : ring slots of each half of the ps8_h2 object (3..8, 0 = 5).
//   cluster   : cluster size (0 or 1: plain launch, 2..16); the launch is plain when the grid is not
//               a multiple of it, the stream is CU-masked, or the build has no cluster launch.
AITER_CTYPES_DEFINE_ENTRYPOINT(
    pa_muse_fp8_ps_asm,
    (aiter_tensor_t* Q,
     aiter_tensor_t* K,
     aiter_tensor_t* V,
     aiter_tensor_t* context_lens,
     aiter_tensor_t* kv_indptr,
     aiter_tensor_t* kv_indices,
     aiter_tensor_t* work_indptr,
     aiter_tensor_t* work_info,
     aiter_tensor_t* split_o,
     aiter_tensor_t* split_lse,
     aiter_tensor_t* reduce_indptr,
     aiter_tensor_t* reduce_partial_map,
     aiter_tensor_t* request_table,
     aiter_tensor_t* counters,
     aiter_tensor_t* out,
     aiter_tensor_t* sinks,
     aiter_tensor_t* status,
     int q_len,
     int kv_heads,
     int window_left,
     int ring_slots,
     int pipe,
     int fuse_mode,
     int use_q8,
     int timeout_us,
     int use_h2,
     int h2_slots,
     int cluster,
     hipStream_t stream),
    (Q, K, V, context_lens, kv_indptr, kv_indices, work_indptr, work_info, split_o, split_lse,
     reduce_indptr, reduce_partial_map, request_table, counters, out, sinks, status, q_len,
     kv_heads, window_left, ring_slots, pipe, fuse_mode, use_q8, timeout_us, use_h2, h2_slots,
     cluster, stream))
{
    constexpr const char* fn = "pa_muse_fp8_ps_asm";
    AITER_CHECK(Q && K && V && out, fn, ": Q/K/V/out must be non-null");
    HipDeviceGuard device_guard{Q->device_id};
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict", fn,
                ": only supported on gfx1250, got ", arch_id);
    const int device = Q->device_id;

    AITER_CHECK(q_len == 1 || q_len == 8, fn, ": q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(kv_heads == 2 || kv_heads == 4, fn, ": kv_heads must be 2 or 4, got ", kv_heads);
    AITER_CHECK(window_left == -1 || window_left == 2047, fn,
                ": window_left must be -1 or 2047, got ", window_left);
    AITER_CHECK(ring_slots >= 3 && ring_slots <= 8, fn, ": ring_slots must be in [3, 8], got ",
                ring_slots);
    AITER_CHECK(pipe >= -1 && pipe <= 1 && use_q8 >= -1 && use_q8 <= 1 && fuse_mode >= 0 &&
                    fuse_mode <= 2 && timeout_us > 0 && timeout_us <= 40000000 && use_h2 >= -1 &&
                    use_h2 <= 0 && (h2_slots == 0 || (h2_slots >= 3 && h2_slots <= 8)) &&
                    cluster >= 0 && cluster <= kPsMaxCluster,
                fn, ": bad pipe / use_q8 / fuse_mode / timeout_us / use_h2 / h2_slots / cluster");
    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8 && K->dtype() == AITER_DTYPE_fp8 &&
                    V->dtype() == AITER_DTYPE_fp8,
                fn, ": Q/K/V must be fp8");
    AITER_CHECK(Q->dim() == 3 && K->dim() == 4 && V->dim() == 4 && Q->is_contiguous() &&
                    K->is_contiguous() && V->is_contiguous(),
                fn, ": expected contiguous Q 3-D and K/V 4-D");
    AITER_CHECK(K->device_id == device && V->device_id == device && out->device_id == device, fn,
                ": Q/K/V/out must be on the same device");
    AITER_CHECK(K->size(2) == kv_heads, fn, ": kv_heads (", kv_heads,
                ") does not match K.size(2) = ", K->size(2));
    AITER_CHECK(K->size(1) == kPageSize && K->size(3) == kHeadDim && V->size(0) == K->size(0) &&
                    V->size(1) == kPageSize && V->size(2) == kv_heads && V->size(3) == kHeadDim,
                fn, ": K/V must be [num_pages, 64, kv_heads, 64]");
    const int64_t heads = int64_t(kv_heads) * kGqa;
    AITER_CHECK(Q->size(1) == heads && Q->size(2) == kHeadDim, fn,
                ": Q must be [batch * q_len, kv_heads * 8, 64]");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16 && out->dim() == 3 && out->is_contiguous() &&
                    out->size(0) == Q->size(0) && out->size(1) == heads &&
                    out->size(2) == kHeadDim,
                fn, ": out must be contiguous bf16 with Q's shape");

    check_dev_i32(context_lens, "context_lens", device, 1);
    const int64_t batch = context_lens->numel();
    AITER_CHECK(Q->size(0) == batch * q_len, fn, ": Q rows must be context_lens.numel() * q_len");
    check_dev_i32(kv_indptr, "kv_indptr", device, batch + 1);
    check_dev_i32(kv_indices, "kv_indices", device, 1);
    check_dev_i32(work_indptr, "work_indptr", device, 2);
    check_dev_i32(work_info, "work_info", device, 8);
    AITER_CHECK(work_info->dim() == 2 && work_info->size(1) == 8, fn,
                ": work_info must be [num_work, 8]");
    check_dev_i32(reduce_indptr, "reduce_indptr", device, 2);
    check_dev_i32(reduce_partial_map, "reduce_partial_map", device, 1);
    check_dev_i32(request_table, "request_table", device, 4 * batch);
    const int64_t workers = (int64_t)work_indptr->numel() - 1;
    AITER_CHECK(workers <= kMaxPsWorkers, fn, ": at most ", kMaxPsWorkers, " workers");

    AITER_CHECK(split_o && split_lse, fn, ": split_o and split_lse must be non-null");
    AITER_CHECK(split_o->dtype() == AITER_DTYPE_fp16 && split_lse->dtype() == AITER_DTYPE_fp32 &&
                    split_o->is_contiguous() && split_lse->is_contiguous() &&
                    split_o->device_id == device && split_lse->device_id == device,
                fn, ": split_o must be contiguous fp16 and split_lse fp32, on the device of Q");
    AITER_CHECK(split_o->dim() == 3 && split_lse->dim() == 2 && split_o->size(1) == heads &&
                    split_o->size(2) == kHeadDim && split_lse->size(0) == split_o->size(0) &&
                    split_lse->size(1) == heads,
                fn, ": split_o must be [split_rows, ", heads, ", 64] and split_lse [split_rows, ",
                heads, "]");
    const int64_t split_rows = split_o->size(0);
    AITER_CHECK(split_rows >= 1 && split_rows < kMaxPsSplitRows, fn,
                ": split_rows must be in [1, ", kMaxPsSplitRows, ")");
    // Same bound as the reference host (fp32-sized split rows within 2 GiB: 32-bit offsets).
    AITER_CHECK(split_rows * heads * kHeadDim * 4 <= (int64_t(1) << 31), fn,
                ": split buffers exceed the 2 GiB limit; use fewer workers or a smaller batch");
    AITER_CHECK(counters && counters->is_contiguous() && counters->device_id == device, fn,
                ": counters must be a contiguous tensor on the device of Q");
    AITER_CHECK((int64_t)(counters->numel() * counters->element_size()) >=
                    kPsCounterBytes * batch,
                fn, ": counters need 64 bytes per request (", kPsCounterBytes * batch, " B)");
    if(sinks)
        AITER_CHECK(sinks->dtype() == AITER_DTYPE_fp32 && sinks->is_contiguous() &&
                        (int64_t)sinks->numel() == heads && sinks->device_id == device,
                    fn, ": sinks must be contiguous fp32 [kv_heads * 8] on the device of Q");
    if(status)
        check_dev_i32(status, "status", device, kPsStatusWords);

    const int64_t cus     = (int64_t)get_num_cu_func();
    const bool pipelined  = q_len > 1 && (pipe >= 0 ? pipe != 0 : workers <= cus);
    const bool q8         = kv_heads == 4 && q_len == 8 && (use_q8 >= 0 ? use_q8 != 0 : pipelined);
    const int threads     = q8 ? int(32 * kPsQ8Waves) : 32 * q_len * kv_heads / 2;
    const size_t lds_bytes = size_t(ring_slots) * 2 * kPageSize * (kv_heads * kHeadDim + 16);
    AiterAsmKernel* kernel = load_ps_kernel(arch_id, q8 ? "ps8_q8" : "ps8");
    uint32_t mode          = uint32_t(fuse_mode);
    if(mode == 1 && workers > (int64_t)resident_workgroups(kernel, threads, lds_bytes))
        mode = 0;
    // ps8_h2 (Hkv 2 verify): wait mode only (the main object runs last-arrival mode), its
    // ceil(workers / 2) workgroups resident; a requested wait mode the main object could not keep
    // (2 workgroups per CU not all resident) stays wait on ps8_h2.
    const int h2_ring       = h2_slots ? h2_slots : 5;
    const size_t h2_lds     = size_t(2) * h2_ring * kPsH2SlotBytes + 576;
    const int64_t h2_groups = (workers + 1) / 2;
    bool h2                 = false;
    AiterAsmKernel* h2_kernel = nullptr;
    if(use_h2 != 0 && kv_heads == 2 && q_len == 8 && workers > 0 &&
       (fuse_mode == 1 || fuse_mode == 2 || split_rows <= 1))
    {
        h2_kernel = load_ps_kernel(arch_id, "ps8_h2");
        h2 = h2_groups <= (int64_t)resident_workgroups(h2_kernel, int(32 * kPsH2Waves), h2_lds);
    }
    if(h2)
    {
        kernel = h2_kernel;
        mode   = fuse_mode == 2 ? 2u : 1u;
    }
    int64_t grid = h2 ? h2_groups : workers;
    int C        = cluster > 1 ? cluster : 0;
#ifndef AITER_ENABLE_CLUSTER_LAUNCH
    C = 0; // this build has no cluster launch: plain launches (the kernels handle both)
#endif
    if(C && h2)
    {
        const int64_t padded = (grid + C - 1) / C * C;
        if(padded <= (int64_t)resident_workgroups(h2_kernel, int(32 * kPsH2Waves), h2_lds))
            grid = padded;
    }
    if(C && (grid % C || !stream_all_cus(stream)))
        C = 0;

    Ps6KernelArgs args{};
    KernelArgs& a           = args.base;
    a.output                = out->data_ptr();
    a.query                 = Q->data_ptr();
    a.key                   = K->data_ptr();
    a.value                 = V->data_ptr();
    a.kv_lengths            = context_lens->data_ptr();
    a.q_len                 = (uint32_t)q_len;
    a.window_left           = window_left;
    a.kv_heads              = (uint32_t)kv_heads;
    a.token_stride_bytes    = (uint32_t)(kv_heads * kHeadDim);
    a.page_stride_bytes     = kPageSize * a.token_stride_bytes;
    a.query_stride_bytes    = kGqa * a.token_stride_bytes;
    a.output_stride_bytes   = 2 * a.query_stride_bytes;
    a.ring_slots            = h2 ? (uint32_t)h2_ring : (uint32_t)ring_slots;
    a.reserved_stride       = h2 || q8 || pipelined ? 1u : 0u; // PS kernarg 0x70: pipelined verify
    a.log2_splits           = h2 ? (uint32_t)workers : 0u;   // 0x74: ps8_h2's metadata workers
    args.kv_indptr          = kv_indptr->data_ptr();
    args.kv_indices         = kv_indices->data_ptr();
    args.work_indptr        = work_indptr->data_ptr();
    args.work_info          = work_info->data_ptr();
    args.split_o            = split_o->data_ptr();
    args.split_lse          = split_lse->data_ptr();
    args.reduce_indptr      = reduce_indptr->data_ptr();
    args.reduce_partial_map = reduce_partial_map->data_ptr();
    args.request_table      = request_table->data_ptr();
    args.counters           = counters->data_ptr();
    args.sinks              = sinks ? (const float*)sinks->data_ptr() : nullptr;
    args.mode               = mode;
    args.timeout            = (uint32_t)timeout_us * 100;
    args.status             = status ? (uint32_t*)status->data_ptr() : nullptr;
    size_t arg_size         = sizeof(args);

    if(workers > 0)
    {
        AiterAsmKernelArgs launch{&args, &arg_size, (int)grid, 1, 1,
                                  h2 ? int(32 * kPsH2Waves) : threads, 1, 1, stream};
        launch.smem = (unsigned int)(h2 ? h2_lds : lds_bytes);
        if(C)
            launch.cluster_x = C;
        kernel->launch_kernel(launch);
    }
    return int(mode) | (!h2 && q8 ? 4 : 0) | (h2 ? 8 : 0) | (C << 8);
}
