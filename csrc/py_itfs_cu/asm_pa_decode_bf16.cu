// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// ASM Paged-Attention decode (gfx1250) — persistent / split-KV variant.
//
// This module also hosts pa_muse_fp8_asm (Muse Spark FP8 PA, page 64), see the
// second half of this file.
//
// Wraps the SP3 kernel `PA_DECODE_D64_1TG_4W_PS` (see the reference host file
// sched2/pa_ps.cpp).  Key properties of this kernel, distinct from the
// MI300/MI350 PA kernels in asm_pa.cu:
//   * HeadDim = 64, PageSize = 256, GQA = 8, TileQ = 32.
//   * FP8 Q **and** FP8 paged KV cache, bf16 output.
//   * Per-tensor scalar dequant scales for Q/K/V (query_scale / key_scale /
//     value_scale), passed as 1-element fp32 device tensors — NOT the
//     per-token / per-block scale tensors used by asm_pa.cu.  The attention
//     softmax scale (1/sqrt(d)) must be pre-folded into one of these scales by
//     the caller (the kernel forms scl_log2e = query_scale*key_scale*log2e).
//   * Single thread-group per work item, 4 waves of 32 lanes → bdx = 128
//     (wave32), launched persistently with grid.x = CU count.
//   * GPT-OSS style attention sink: per-Q-head fp32 sink logits in the SCALED-
//     logit domain (compared directly to (q.k)*softmax_scale, i.e. exp(sink); the
//     kernel divides by s_eff internally). Sink slot is always read by this kernel.
//
// Memory-allocation policy: every tensor is caller-allocated.  This entry point
// does only pointer + stride bookkeeping and kernel launch — no GPU memory
// allocation, no torch dependency (mirrors asm_fmha_fwd_with_sink.cu).
//
// Kernel argument block — 16-byte-slot padded ABI, 0x170 bytes total.  Offsets
// must match the s_load_dword offsets in the SP3 main (see sched2/pa_ps.cpp
// "Kernel argument layout").  softmax_scale is a by-value f32 kernarg at 0x60.
#include "aiter_tensor.h"
#include "aiter_ctypes_error.h"
#include "aiter_hip_common.h"   // HipDeviceGuard, AiterAsmKernel, p2, p3, get_num_cu_func, ...
#include "asm_pa_decode_bf16_configs.hpp"
#undef ADD_CFG
namespace pa_muse_fp8 {
#include "asm_pa_muse_fp8_configs.hpp"
} // namespace pa_muse_fp8
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>   // offsetof (preload kernarg ABI static_asserts)
#include <cstdint>
#include <limits>    // std::numeric_limits (tile_q selection)
#include <string>

// PA_KARG_PRELOAD must match USE_KARG_PRELOAD in the deployed SP3 / the
// .amdhsa_user_sgpr_kernarg_preload_length of the installed .co (and PA_KARG_PRELOAD
// in sched2/pa_ps.cpp). 1 = tight 0x98 ABI whose first 0x78 (30 dwords) is
// hardware-preloaded into s2..s31; 0 = legacy 0x170 16-byte-slot ABI.
#ifndef PA_KARG_PRELOAD
#define PA_KARG_PRELOAD 1
#endif

#if PA_KARG_PRELOAD
// RSPILL tight preload ABI (matches PA_DECODE_D64_1TG_4W_PS.sp3.willa_fix.preload.rspill).
// First 30 dwords (to 0x78) are CP-preloaded into s2..s31: 8 pointers + 14 scalars
// (incl gqa_ratio and the by-value q/k/v scales) + 4-dword pad. The OUTPUTS —
// ptr_O(R)/SplitO/SplitLSE — are SPILLED (used only by the late store paths) and
// s_load'ed by the kernel, with ptr_Sink. QOIndptr dropped.
// NOT packed: natural alignment. Scales are by-value f32 (s25/s26/s27 in SP3 =
// 0x5C/0x60/0x64); explicit _pad0..3 8-align ptr_O so the sp3cvt parser (which
// sums member sizes) computes matching offsets. static_asserts pin it.
struct KernelArgs
{
    void* ptr_Q;            // 0x00  Q_addr (FP8)
    void* ptr_K;            // 0x08  K_addr (FP8 paged)
    void* ptr_V;            // 0x10  V_addr (FP8 paged)
    void* ptr_KVIndices;    // 0x18  flattened physical page ids
    void* ptr_CL;           // 0x20  context lengths
    void* ptr_KVIndptr;     // 0x28  KVIndptr
    void* ptr_WorkPtr;      // 0x30  WorkPtr
    void* ptr_WorkInfo;     // 0x38  WorkInfo
    unsigned int kv_nheads; // 0x40  kv_head_num
    unsigned int Qs;        // 0x44  bytes per MTP layer in FP8 Q
    unsigned int Bs;        // 0x48  K_blk_stride
    unsigned int KVs;       // 0x4C  K_head_stride
    unsigned int mtp;       // 0x50  mtp
    float softmax_scale;    // 0x54  attention softmax scale (by value)
    unsigned int GQA;       // 0x58  gqa_ratio
    // TSCALE: q/k/v scales are device TENSORS (ptr_QScale/KScale/VScale below); these
    // 3 dwords are now PADDING. Kept (not removed) so the 30-dword preload mapping and
    // all spilled s_load offsets (ptr_O@0x78 ...) stay byte-identical. s25/s26/s27
    // preload these dummies then get overwritten by the kernel's prologue scale deref.
    unsigned int _pad_qscale;  // 0x5C
    unsigned int _pad_kscale;  // 0x60
    unsigned int _pad_vscale;  // 0x64
    unsigned int _pad0;     // 0x68  (pad; preloaded as s28)
    unsigned int _pad1;     // 0x6C  (pad; preloaded as s29)
    unsigned int _pad2;     // 0x70  (pad; preloaded as s30)
    unsigned int _pad3;     // 0x74  (8-aligns ptr_O; preloaded as s31)
    // ---- end preload region (0x78, 30 dwords) ----
    void* ptr_O;            // 0x78  R_addr (output, bf16) — spilled
    void* ptr_SplitO;       // 0x80  SplitO — spilled
    void* ptr_SplitLSE;     // 0x88  SplitLSE — spilled
    void* ptr_Sink;         // 0x90  SinkBuffer (scaled-domain logits, exp(sink)) — spilled
    // TSCALE: per-tensor Q/K/V dequant scales as fp32 DEVICE TENSOR pointers (spilled,
    // s_load'ed + deref'd in the kernel prologue). The by-value floats at 0x5C/0x60/0x64
    // are now dummy (kept so the 30-dword preload layout / s25-s27 are unchanged).
    void* ptr_QScale;       // 0x98  per-tensor Q scale tensor (fp32) — spilled
    void* ptr_KScale;       // 0xA0  per-tensor K scale tensor (fp32) — spilled
    void* ptr_VScale;       // 0xA8  per-tensor V scale tensor (fp32) — spilled
};
static_assert(sizeof(KernelArgs) == 0xB0,
              "asm_pa_decode_bf16: rspill preload+tscale KernelArgs must be 0xB0 (176) B");
static_assert(offsetof(KernelArgs, ptr_QScale)    == 0x98, "QScale offset");
static_assert(offsetof(KernelArgs, ptr_KScale)    == 0xA0, "KScale offset");
static_assert(offsetof(KernelArgs, ptr_VScale)    == 0xA8, "VScale offset");
static_assert(offsetof(KernelArgs, kv_nheads)     == 0x40, "kv_nheads offset");
static_assert(offsetof(KernelArgs, softmax_scale) == 0x54, "softmax_scale offset");
static_assert(offsetof(KernelArgs, GQA)           == 0x58, "GQA offset");
static_assert(offsetof(KernelArgs, ptr_O)         == 0x78, "O offset");
static_assert(offsetof(KernelArgs, ptr_SplitO)    == 0x80, "SplitO offset");
static_assert(offsetof(KernelArgs, ptr_Sink)      == 0x90, "Sink offset");
#else
#pragma pack(push, 1)
struct KernelArgs
{
    void* ptr_O;          p2 _p0;    // 0x000  R_addr (output, bf16)
    void* ptr_Q;          p2 _p1;    // 0x010  Q_addr (FP8)
    void* ptr_K;          p2 _p2;    // 0x020  K_addr (FP8 paged)
    void* ptr_V;          p2 _p3;    // 0x030  V_addr (FP8 paged)
    void* ptr_KVIndices;  p2 _p4;    // 0x040  flattened physical page ids
    void* ptr_CL;         p2 _p5;    // 0x050  context lengths
    float softmax_scale;  p3 _p6;    // 0x060  attention softmax scale (by value)
    void* ptr_QScale;     p2 _p7;    // 0x070  per-tensor Q scale (scalar)
    void* ptr_KScale;     p2 _p8;    // 0x080  per-tensor K scale (scalar)
    void* ptr_VScale;     p2 _p9;    // 0x090  per-tensor V scale (scalar)
    unsigned int kv_nheads; p3 _p10; // 0x0A0  kv_head_num
    unsigned int Qs;      p3 _p11;   // 0x0B0  bytes per MTP layer in FP8 Q
    unsigned int Bs;      p3 _p12;   // 0x0C0  K_blk_stride
    unsigned int KVs;     p3 _p13;   // 0x0D0  K_head_stride
    unsigned int mtp;     p3 _p14;   // 0x0E0  mtp
    unsigned int GQA;     p3 _p15;   // 0x0F0  gqa_ratio
    void* ptr_QOIndptr;   p2 _p16;   // 0x100  QOIndptr (accepted but unused)
    void* ptr_KVIndptr;   p2 _p17;   // 0x110  KVIndptr
    void* ptr_WorkPtr;    p2 _p18;   // 0x120  WorkPtr
    void* ptr_WorkInfo;   p2 _p19;   // 0x130  WorkInfo
    void* ptr_SplitO;     p2 _p20;   // 0x140  SplitO
    void* ptr_SplitLSE;   p2 _p21;   // 0x150  SplitLSE
    void* ptr_Sink;       p2 _p22;   // 0x160  SinkBuffer (scaled-domain logits, exp(sink))
};
#pragma pack(pop)
static_assert(sizeof(KernelArgs) == 0x170,
              "asm_pa_decode_bf16: KernelArgs must be 0x170 B (matches SP3 s_load offsets; "
              "softmax_scale by-value at 0x60)");
#endif

// Kernel-side constants (must match SP3).
static constexpr int PA_HEAD_DIM  = 64;
static constexpr int PA_PAGE_SIZE = 256;
static constexpr int PA_GQA_RATIO = 8;
static constexpr int PA_BDX       = 128;   // 4 waves * 32 lanes (wave32)

// Kernel selection on the small set of keys captured by the csv manifest.
//
// tile_q selection (data-driven from the csv manifest). The manifest currently
// ships ONLY TileQ=16 (1 WMMA M-tile); the TileQ=32 variant was removed, so this
// kernel is tq16-only. A variant is usable only if its query tile holds all (mtp+1)
// MTP layers of every GQA group, i.e. (mtp+1)*gqa <= tile_q. For tq16/gqa=8 that
// means mtp in {0,1}; mtp>=2 finds no usable tile (caller asserts mtp in {0,1}).
// We still pick the SMALLEST usable tile_q (generic; harmless with one variant).
static std::string get_heuristic_kernel_pa_decode_bf16(const std::string& qdtype,
                                                       const std::string& kvdtype,
                                                       int hdim,
                                                       int page_size,
                                                       int gqa,
                                                       int mtp,
                                                       const std::string& arch_id,
                                                       CFG* cfgs)
{
    std::string best_key;
    int best_tile_q = std::numeric_limits<int>::max();
    for(const auto& el : *cfgs)
    {
        if(el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;
        if(cfg.qdtype != qdtype)        continue;
        if(cfg.kvdtype != kvdtype)      continue;
        if(cfg.hdim != hdim)            continue;
        if(cfg.page_size != page_size)  continue;
        if(cfg.gqa != gqa)              continue;
        if((mtp + 1) * gqa > cfg.tile_q) continue;   // tile too small for this mtp
        if(cfg.tile_q < best_tile_q)                 // prefer smallest usable tile
        {
            best_tile_q = cfg.tile_q;
            best_key    = el.first;
        }
    }
    if(!best_key.empty())
        return best_key;
    AITER_CHECK(false,
                "asm_pa_decode_bf16: no kernel for qdtype=", qdtype,
                " kvdtype=", kvdtype, " hdim=", hdim,
                " page_size=", page_size, " gqa=", gqa,
                " mtp=", mtp, " arch=", arch_id);
    return "";
}

AITER_CTYPES_ERROR_DEF

// C ABI: all tensors caller-allocated; no GPU allocation, no torch dependency.
//
// Q       : FP8, layout [batch, mtp_layers, kv_head, gqa, head_dim].
// K/V     : FP8 paged cache (head_dim 64, page_size 256), see pa_ps.cpp.
// out     : bf16, same logical layout as Q.
// kv_indices / kv_indptr / context_lens / qo_indptr : persistent metadata.
// work_indptr / work_info / split_o / split_lse      : persistent work split.
// q_scale / k_scale / v_scale : per-tensor fp32 dequant scales, passed BY VALUE
//           (per-tensor scales only; folded with softmax_scale in-kernel).
// softmax_scale : attention scale (e.g. 1/sqrt(head_dim)), passed BY VALUE at
//           kernarg 0x60.  The kernel folds query_scale*key_scale*softmax_scale
//           *log2(e) into scl_log2e (caller does NOT pre-fold it).
// sink    : fp32 [kv_head*gqa] per-Q-head sink logits (scaled-logit domain); the
//           kernel always reads this slot, so it must be non-null.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    pa_decode_bf16_asm,
    (aiter_tensor_t* Q,
     aiter_tensor_t* K,
     aiter_tensor_t* V,
     aiter_tensor_t* kv_indices,
     aiter_tensor_t* context_lens,
     float           softmax_scale,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* k_scale,
     aiter_tensor_t* v_scale,
     aiter_tensor_t* out,
     aiter_tensor_t* qo_indptr,
     aiter_tensor_t* kv_indptr,
     aiter_tensor_t* work_indptr,
     aiter_tensor_t* work_info,
     aiter_tensor_t* split_o,
     aiter_tensor_t* split_lse,
     aiter_tensor_t* sink,
     int             gqa,
     int             mtp,
     const char*     kernelName_,
     hipStream_t     stream),
    (Q, K, V, kv_indices, context_lens, softmax_scale, q_scale, k_scale, v_scale, out,
     qo_indptr, kv_indptr, work_indptr, work_info, split_o, split_lse, sink,
     gqa, mtp, kernelName_, stream))
{
    // ---- null safety (validate before touching the device) ----------------
    AITER_CHECK(Q && K && V && kv_indices && context_lens && out && kv_indptr && sink
                && q_scale && k_scale && v_scale,
                "pa_decode_bf16_asm: Q/K/V/kv_indices/context_lens/out/kv_indptr/sink/"
                "q_scale/k_scale/v_scale must all be non-null");

    HipDeviceGuard device_guard{Q->device_id};

    // ---- arch + dtype validation ------------------------------------------
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK((arch_id == "gfx1250" || arch_id == "gfx1250-strict"),
                "pa_decode_bf16_asm: only supported on gfx1250, got ", arch_id);

    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8, "pa_decode_bf16_asm: Q must be fp8");
    AITER_CHECK(K->dtype() == AITER_DTYPE_fp8 && V->dtype() == AITER_DTYPE_fp8,
                "pa_decode_bf16_asm: K/V must be fp8");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16, "pa_decode_bf16_asm: out must be bf16");
    AITER_CHECK(sink->dtype() == AITER_DTYPE_fp32, "pa_decode_bf16_asm: sink must be fp32");

    // ---- dimensions -------------------------------------------------------
    // head_dim comes from Q's innermost dim ([batch, mtp, kv_head, gqa, head_dim]).
    // Do NOT derive it from K/V: those use the tiled paged layout
    //   K[num_pages, kv_head, head_dim/16, page, 16] / V[..., page/16, head_dim, 16]
    // (see pa_ps.cpp), whose last dim is the 16-element tile, not head_dim.
    const int kv_head_num = (int)K->size(1);
    const int head_dim    = (int)Q->size(-1);
    const int page_size   = PA_PAGE_SIZE;

    AITER_CHECK(head_dim == PA_HEAD_DIM,
                "pa_decode_bf16_asm: kernel requires head_dim=", PA_HEAD_DIM,
                ", got ", head_dim);
    AITER_CHECK(gqa == PA_GQA_RATIO,
                "pa_decode_bf16_asm: kernel requires gqa=", PA_GQA_RATIO, ", got ", gqa);

    // ---- strides (bytes) --------------------------------------------------
    const int elem_q = (int)Q->element_size();   // fp8 -> 1
    const int elem_k = (int)K->element_size();   // fp8 -> 1

    // Q_mtp_stride: bytes per MTP layer = (kv_head*gqa) * head_dim * sizeof(QT).
    const int stride_Q       = kv_head_num * gqa * head_dim * elem_q;
    // Paged K/V: K[num_pages, kv_heads, head_dim/16, page, 16] (contiguous).
    const int stride_KV_blk  = (int)K->stride(0) * elem_k;
    const int stride_KV_head = (int)K->stride(1) * elem_k;

    // ---- kernel args ------------------------------------------------------
    KernelArgs args;
    memset(&args, 0, sizeof(args));
    args.ptr_O         = out->data_ptr();
    args.ptr_Q         = Q->data_ptr();
    args.ptr_K         = K->data_ptr();
    args.ptr_V         = V->data_ptr();
    args.ptr_KVIndices = kv_indices->data_ptr();
    args.ptr_CL        = context_lens->data_ptr();
    args.softmax_scale = softmax_scale;                 // by-value f32 (unchanged)
    // TSCALE: q/k/v scales are device TENSORS; pass their pointers. (The 0x5C/0x60/0x64
    // dwords are PADDING now — memset(0) above leaves them 0; kernel ignores them.)
#if PA_KARG_PRELOAD
    args.ptr_QScale    = q_scale->data_ptr();
    args.ptr_KScale    = k_scale->data_ptr();
    args.ptr_VScale    = v_scale->data_ptr();
#endif
    args.kv_nheads     = (unsigned int)kv_head_num;
    args.Qs            = (unsigned int)stride_Q;
    args.Bs            = (unsigned int)stride_KV_blk;
    args.KVs           = (unsigned int)stride_KV_head;
    args.mtp           = (unsigned int)mtp;
    args.GQA           = (unsigned int)gqa;
#if !PA_KARG_PRELOAD
    args.ptr_QOIndptr  = (qo_indptr != nullptr) ? qo_indptr->data_ptr() : nullptr;  // dropped in tight ABI
#endif
    args.ptr_KVIndptr  = kv_indptr->data_ptr();
    args.ptr_WorkPtr   = (work_indptr != nullptr) ? work_indptr->data_ptr() : nullptr;
    args.ptr_WorkInfo  = (work_info != nullptr) ? work_info->data_ptr() : nullptr;
    args.ptr_SplitO    = (split_o != nullptr) ? split_o->data_ptr() : nullptr;
    args.ptr_SplitLSE  = (split_lse != nullptr) ? split_lse->data_ptr() : nullptr;
    args.ptr_Sink      = sink->data_ptr();

    size_t arg_size = sizeof(args);

    // ---- kernel selection -------------------------------------------------
    CFG* config_map = &cfg_pa_decode_bf16;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;

    std::string kernel_key = (kernelName_ != nullptr)
                                 ? (arch_id + std::string(kernelName_))
                                 : get_heuristic_kernel_pa_decode_bf16(
                                       "fp8", "fp8", head_dim, page_size, gqa,
                                       mtp, arch_id, config_map);
    auto it = config_map->find(kernel_key);
    AITER_CHECK(it != config_map->end(),
                "pa_decode_bf16_asm: kernel not found in CFG: ", kernel_key);

    const char* name    = it->second.knl_name.c_str();
    const char* co_name = it->second.co_name.c_str();
    AiterAsmKernel* impl_ptr = &impl_ptr_map.get_or_create(
        name, [&]() { return AiterAsmKernel(name, co_name); });

    // ---- launch (persistent) ----------------------------------------------
    // grid.x MUST equal the available_tgs the work metadata was built for: each
    // TG t processes work_indptr[t]..work_indptr[t+1].  The metadata is generated
    // (Python) for a specific TG count, so derive grid.x from work_indptr's length
    // (= available_tgs + 1) rather than get_num_cu_func() — those can differ on
    // gfx1250 (HIP CU count vs the count used to build the metadata), and a grid
    // larger than the metadata makes extra TGs read work_indptr OOB -> they pick up
    // garbage work and overwrite O with zeros.  Falls back to CU count if no metadata.
    const int gdx = (work_indptr != nullptr)
                        ? (int)(work_indptr->size(0) - 1)
                        : (int)get_num_cu_func();
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             gdx,      // gdx
                             1,        // gdy
                             1,        // gdz
                             PA_BDX,   // bdx: 4 wv32
                             1,        // bdy
                             1,        // bdz
                             stream});
}

// ============================================================================================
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
namespace pa_muse_fp8 {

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

} // namespace pa_muse_fp8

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
    using pa_muse_fp8::find_kernel;
    using pa_muse_fp8::KernelArgs;
    using pa_muse_fp8::kGqa;
    using pa_muse_fp8::kHeadDim;
    using pa_muse_fp8::kMaxSplits;
    using pa_muse_fp8::kPageSize;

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
