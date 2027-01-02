// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// ASM Paged-Attention decode (gfx1250) — persistent / split-KV variant.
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
#include "pa_decode_bf16_locality.h"
#include "pa_decode_bf16_ps_meta.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>   // offsetof (preload kernarg ABI static_asserts)
#include <cstdint>
#include <cstring>
#include <limits>    // std::numeric_limits (tile_q selection)
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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
        if(cfg.head_major != 0)         continue;   // head_major objects: pa_decode_bf16_hm_*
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
    AITER_CHECK(it->second.head_major == 0,
                "pa_decode_bf16_asm: kernel ", kernel_key,
                " is a head_major kernel, not a default-layout one");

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

// =======================================================================================
// kv_layout "head_major": decode (q_len 1) and speculative verify (q_len 8) on a page-256 FP8 KV
// cache with contiguous KV heads, optionally fusing out = head_RMSNorm(o) * sigmoid(gate) into the
// output stores.
//
// Kernels (pa_decode_bf16.csv rows with head_major 1, selected by variant):
//   main / q8 / h2: persistent, split merge fused into the launch; metadata from
//       pa_decode_bf16_hm_metadata_gpu (device) or pa_decode_bf16_hm_metadata (host reference).
//       Entry pa_decode_bf16_hm_asm.
//   q1_auto / q1_paired: full single-token decode with complementary head records.
//       q1_paired runs one wave per group; q1_auto runs two and can use the four-head loop.
//       Entry pa_decode_bf16_hm_routed_asm.
//   swa_plain / swa_rs / swa_rv / swa_q4: sliding-window verify, no metadata. Entry
//   pa_decode_bf16_hm_swa_asm.
//
// SP3 release sources (SHA-256 prefixes) and generator settings for these objects:
//   main / h2: PS17  (239cad902cea), build_ps17.sh final
//   q8:        PS37  (8f8b90409fa7), build_ps37.sh release
//   q1_auto / q1_paired: PS37 (9086c515462e), build_ps37.sh auto-q1 / paired-q1
//   all SWA:   PS30W (3c75703766b3), build_ps30.sh release
//
// Contract:
//   Q    [batch * q_len, kv_heads * 8, 64] fp8 e4m3fn, contiguous
//   K, V [num_pages, kv_heads, 16384] fp8 views kv_cache[:, 0] / kv_cache[:, 1] of one
//        [num_pages, 2, kv_heads, 16384] buffer (V = K + kv_heads * 16 KiB)
//   context_lens [batch] int32, KV length incl. the q_len new tokens (>= q_len)
//   out  [batch * q_len, kv_heads * 8, 64] bf16
//   gate (optional) bf16 rows of kv_heads * 8 * 64 (contiguous last dim, any row stride):
//        out = bf16(rms(o) * sigmoid(gate)), rms(o) = o * rsqrt(mean(o^2) + eps) per head
//        (torch.compile op order).
//   Query row i attends to keys [max(0, p_i - window_left), p_i], p_i = kv_len - q_len + i;
//   window_left = -1: no window.
// =======================================================================================
namespace {

// 136-byte argument block (s_load offsets in the SP3 sources; extended by HmPsKernelArgs below).
struct HmKernelArgs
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
    float scales[4];            // 0x40 softmax, q, k, v (0.0 = 1/8, 1, 1, 1)
    uint32_t chunk_stride;      // 0x50 KV chunk stride (4096)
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
static_assert(sizeof(HmKernelArgs) == 136, "pa_decode_bf16_hm: HmKernelArgs must be 136 B");
static_assert(offsetof(HmKernelArgs, unused_sink) == 0x30 && offsetof(HmKernelArgs, q_len) == 0x38 &&
                  offsetof(HmKernelArgs, scales) == 0x40 && offsetof(HmKernelArgs, chunk_stride) == 0x50 &&
                  offsetof(HmKernelArgs, kv_heads) == 0x54 &&
                  offsetof(HmKernelArgs, output_stride_bytes) == 0x60 &&
                  offsetof(HmKernelArgs, ring_slots) == 0x6C && offsetof(HmKernelArgs, log2_splits) == 0x74 &&
                  offsetof(HmKernelArgs, partial_o) == 0x78 && offsetof(HmKernelArgs, partial_lse) == 0x80,
              "pa_decode_bf16_hm: HmKernelArgs offsets");

constexpr int kHeadDim  = 64;
constexpr int kPageSize = 64; // work-item granularity: 64-token chunks (4 per 256-token page)
constexpr int kGqa      = 8;

} // namespace


// ---------------------------------------------------------------------------------------
// Persistent kernels (objects main / q8 / h2, built from one SP3 source). One launch computes
// every work item and merges the split requests.
//   main: 256 VGPRs, 32 * q_len * kv_heads / 2 threads. Decode, Hkv 2 verify when h2 does not run,
//         Hkv 4 verify when q8 does not run (short requests / few pages per CU, or more workers
//         than CUs).
//   q8  : 512 VGPRs, 8 waves (4 compute, 4 TDM producers: K / V of even / odd pages), 6-slot ring;
//         Hkv 4 q_len 8 with the pipelined loop. Reads its first item from the records at kernarg
//         0x78 when non-null.
//   h2  : 512 VGPRs, 8 waves, one workgroup per CU; Hkv 2 q_len 8 in wait mode (or without split
//         rows) when ceil(workers / 2) workgroups are resident. Workgroup g runs metadata workers 2g
//         and 2g + 1 (two LDS rings fed by one TDM producer); rows are bitwise equal to main's on the
//         same metadata. Grid ceil(workers / 2), kernarg 0x74 = workers, 0x6c = ring slots (default
//         5), LDS 2 * slots * 18432 + 576 B. A piece counts 2 waves in the counters.
// Cluster launch (cluster = C > 1, hipLaunchAttributeClusterDimension): worker id = cluster id * C +
// rank, else the workgroup id. The grid must be a multiple of C (the metadata pads work_indptr with
// empty workers; h2 pads its own grid). Only used when the stream's CU mask enables every CU: a
// cluster launch on a CU-masked stream may never be dispatched. A cluster launch also waits for
// whole free shader engines, so a concurrent kernel holding a few CUs of every SE delays it.
// Grid (workers, 1, 1), workers = work_indptr.numel() - 1. Worker t runs
// work_info[work_indptr[t] .. work_indptr[t + 1]) (aiter PaWorkInfo: request batch_idx, all KV
// heads, query rows [qo_start, qo_start + q_len), 64-token chunks [kv_start, kv_end) numbered like
// kv_indptr: chunk c is chunk c % 4 of page kv_indices[c / 4]). Direct items (partial_qo_loc == -1)
// write `out`; split items write split_o fp16 [split_rows, heads, 64] (O / l) and split_lse fp32
// [split_rows, heads] (log2 LSE) with device-scope stores and arrive on their group's 64-byte
// counter. Sinks (fp32 [heads], natural log) apply to every row. Fuse modes:
//   wait (1): a worker whose last item is a split piece merges a share of its group once all pieces
//             arrived. Needs every workgroup resident (the entry point falls back to last when the
//             occupancy says otherwise). A merger that polls longer than timeout_us (CUs held by
//             other streams, CU masks) leaves its share to the group's completion, which merges the
//             whole group: output stays correct, counters end zero. Needs a merger in every group and
//             at most one non-last split item per worker (pa_decode_bf16_hm_metadata info[5]).
//   last (0): the item that completes a group merges all of it (always safe, slow for long groups).
//   off  (2): timing only, split rows are not merged.
// status (optional int32 [4], zeroed by the caller, the kernel adds): [0] timed-out mergers; whole-group
// fallback merges by [1] a merger ready after a timeout, [2] the group's last arrival, [3] a worker's
// exit check.
// Every launch leaves the counters zero: zero them once and reuse them, but never share them between
// launches that may run concurrently.
// Metadata (device and host generators write identical tables where both apply): aiter's serial
// get_pa_metadata_v1 split (num_heads_k = 1, GQA 8, kv_granularity = 64) or, when its worst worker
// cost is lower, a greedy fill with a bisected per-worker cost cap charging `item_pages` per extra
// item of a worker (16 verify, 12 decode by default). stall_pages > 0 (h2, host only): pair-aware
// fill, workers 2g / 2g + 1 run in lockstep so an extra item costs stall_pages in both. With
// window_left >= 0 the fills cover only the chunks the query rows can see (the kernel clips every row
// to its window). Both write fixed-capacity device buffers, so CUDA graphs stay valid across updates:
// the GPU generator reads context_lens on the device (one workgroup, ~10 us); the host generator
// writes a pinned staging buffer and issues one async copy.
// ---------------------------------------------------------------------------------------
namespace {

// 256 bytes: HmKernelArgs (page_table / table_stride unused; 0x70 / 0x74 / 0x78 reused, see ps_launch
// and pa_decode_bf16_hm_asm), then the metadata pointers, the fused-reduce fields and the epilogue.
struct HmPsKernelArgs
{
    HmKernelArgs base;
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
    const void* gate;               // 0xf0 bf16 gate rows (nullable: no epilogue)
    uint32_t gate_stride;           // 0xf8 bytes between gate rows (token rows of out)
    float eps;                      // 0xfc RMSNorm epsilon
};
static_assert(sizeof(HmPsKernelArgs) == 256, "pa_decode_bf16_hm: HmPsKernelArgs must be 256 B");
static_assert(offsetof(HmPsKernelArgs, kv_indptr) == 0x88 &&
                  offsetof(HmPsKernelArgs, kv_indices) == 0x90 &&
                  offsetof(HmPsKernelArgs, work_indptr) == 0x98 &&
                  offsetof(HmPsKernelArgs, work_info) == 0xa0 &&
                  offsetof(HmPsKernelArgs, split_o) == 0xa8 &&
                  offsetof(HmPsKernelArgs, split_lse) == 0xb0 &&
                  offsetof(HmPsKernelArgs, reduce_indptr) == 0xb8 &&
                  offsetof(HmPsKernelArgs, reduce_partial_map) == 0xc0 &&
                  offsetof(HmPsKernelArgs, request_table) == 0xc8 &&
                  offsetof(HmPsKernelArgs, counters) == 0xd0 &&
                  offsetof(HmPsKernelArgs, sinks) == 0xd8 && offsetof(HmPsKernelArgs, mode) == 0xe0 &&
                  offsetof(HmPsKernelArgs, timeout) == 0xe4 && offsetof(HmPsKernelArgs, status) == 0xe8 &&
                  offsetof(HmPsKernelArgs, gate) == 0xf0 && offsetof(HmPsKernelArgs, gate_stride) == 0xf8 &&
                  offsetof(HmPsKernelArgs, eps) == 0xfc,
              "pa_decode_bf16_hm: HmPsKernelArgs offsets");

constexpr int64_t kMaxPsWorkers     = int64_t(1) << 20;
constexpr int64_t kMaxPsSplitRows   = int64_t(1) << 24;
constexpr int64_t kPsCounterBytes   = 64;
constexpr uint32_t kPsQ8Waves       = 8; // HKV_Q8W of the q8 object
constexpr uint32_t kPsH2Waves       = 8; // h2: 4 compute waves, the producer, 3 merge waves
constexpr int64_t kPsTwoHeadSlotBytes = 2 * kPageSize * (2 * kHeadDim + 16); // H2 or Q1 pair
constexpr int64_t kPsStatusWords    = 4;
constexpr int kPsMaxCluster         = 16;
// KV layout (pa_decode_bf16_hm_asm): 256-token pages [K: kv_heads x 16 KiB][V: kv_heads x 16 KiB], every head
// block 4 chunks of 64 tokens x 4 KiB.
constexpr int kKvPage             = 256;
constexpr int64_t kKvHeadBytes    = int64_t(kKvPage) * kHeadDim;  // 16384
constexpr uint32_t kKvChunkStride = uint32_t(kPageSize * kHeadDim); // kernarg 0x50: 4096
constexpr int kRecordDwords     = 16;                             // kernarg 0x78: 64 B per grid worker
constexpr int kQ8Slots          = 6; // q8 ring slots (the only validated value)
constexpr int kPairRingSlots      = 6; // fixed per wave on the paired reader

int64_t device_cus(int device);

// Every CU of the device is enabled in the stream's CU mask (a cluster launch on a CU-masked stream
// may never be dispatched).
bool stream_all_cus(hipStream_t stream, int64_t cus)
{
    uint32_t mask[64] = {};
    if(hipExtStreamGetCUMask(stream, 64, mask) != hipSuccess)
        return false;
    int64_t bits = 0;
    for(uint32_t w : mask)
        bits += __builtin_popcount(w);
    return bits >= cus;
}

// Resolve the generated manifest only on a cache miss. All head_major variants share the same
// dtype and geometry but have different launch contracts, so a match must be unique.
AiterAsmKernel* load_hm_kernel(const std::string& arch_id, const char* variant)
{
    static SynchronizedCache<std::string, AiterAsmKernel> kernels;
    return &kernels.get_or_create(arch_id + ":" + variant, [&]() {
        const pa_decode_bf16Config* match = nullptr;
        for(const auto& [key, cfg] : cfg_pa_decode_bf16)
        {
            if(cfg.arch != arch_id || cfg.head_major != 1 || cfg.variant != variant ||
               cfg.qdtype != "fp8" || cfg.kvdtype != "fp8" || cfg.hdim != kHeadDim ||
               cfg.page_size != kKvPage || cfg.gqa != kGqa)
                continue;
            AITER_CHECK(!match, "pa_decode_bf16_hm: duplicate variant ", variant, " for ", arch_id);
            match = &cfg;
        }
        AITER_CHECK(match, "pa_decode_bf16_hm: missing variant ", variant, " for ", arch_id);
        return AiterAsmKernel(match->knl_name.c_str(), match->co_name.c_str());
    });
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
                "pa_decode_bf16_hm_asm: cannot resolve the PS kernel");
    AITER_CHECK(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                    &per_cu, function, threads, lds_bytes) == hipSuccess,
                "pa_decode_bf16_hm_asm: occupancy query failed");
    const uint32_t resident = uint32_t(per_cu) * uint32_t(device_cus(device));
    cache.emplace(key, resident);
    return resident;
}

void check_dev_i32(const aiter_tensor_t* t, const char* name, int device, int64_t min_numel)
{
    AITER_CHECK(t != nullptr, "pa_decode_bf16_hm_asm: ", name, " must be non-null");
    AITER_CHECK(t->dtype() == AITER_DTYPE_i32 && t->is_contiguous() && t->device_id == device,
                "pa_decode_bf16_hm_asm: ", name,
                " must be a contiguous int32 tensor on the device of Q");
    AITER_CHECK((int64_t)t->numel() >= min_numel, "pa_decode_bf16_hm_asm: ", name, " needs at least ",
                min_numel, " elements, got ", t->numel());
}

// Fused epilogue gate (nullable): bf16 [rows, heads * 64] or [rows, heads, 64] with the head dimension contiguous
// and any row stride (e.g. a column slice of a fused qkvg projection); 16-byte aligned rows (the kernels read it
// with b128 loads). Returns the row stride in bytes (0: no gate).
uint32_t gate_stride_bytes(const char* fn, const aiter_tensor_t* gate, int64_t rows, int64_t heads, int device)
{
    if(!gate)
        return 0;
    AITER_CHECK(gate->dtype() == AITER_DTYPE_bf16 && gate->device_id == device, fn,
                ": gate must be a bf16 tensor on the device of Q");
    const bool d2 = gate->dim() == 2 && gate->size(1) == heads * kHeadDim && gate->stride(1) == 1;
    const bool d3 = gate->dim() == 3 && gate->size(1) == heads && gate->size(2) == kHeadDim &&
                    gate->stride(2) == 1 && (gate->stride(1) == kHeadDim || heads == 1);
    AITER_CHECK((d2 || d3) && gate->size(0) == rows, fn, ": gate must be [", rows, ", ", heads * kHeadDim,
                "] (or [", rows, ", ", heads, ", 64]) with a contiguous last dimension");
    const int64_t stride = rows > 1 ? gate->stride(0) * 2 : heads * kHeadDim * 2;
    AITER_CHECK(stride >= heads * kHeadDim * 2 && stride % 16 == 0 && stride < (int64_t(1) << 24) &&
                    (reinterpret_cast<uintptr_t>(gate->data_ptr()) & 15) == 0 &&
                    (rows - 1) * stride + heads * kHeadDim * 2 <= (int64_t(1) << 32),
                fn, ": gate rows must be 16-byte aligned with a row stride (", stride,
                " B) of at least one row and below 16 MiB, the whole gate within 4 GiB");
    return uint32_t(stride);
}

// The head_major KV cache as K / V views of one [num_pages, 2, kv_heads, 16384] fp8 buffer: K = kv_cache[:, 0],
// V = kv_cache[:, 1] (V = K + kv_heads 16 KiB, page stride 2 kv_heads 16 KiB, every head block contiguous).
void check_hm_kv(const char* fn, const aiter_tensor_t* K, const aiter_tensor_t* V, int kv_heads, int device)
{
    AITER_CHECK(K && V, fn, ": K/V must be non-null");
    for(const aiter_tensor_t* t : {K, V})
        AITER_CHECK(t->dtype() == AITER_DTYPE_fp8 && t->dim() == 3 && t->device_id == device &&
                        t->size(0) == K->size(0) && t->size(1) == kv_heads && t->size(2) == kKvHeadBytes &&
                        t->stride(2) == 1 && (kv_heads == 1 || t->stride(1) == kKvHeadBytes) &&
                        (t->size(0) <= 1 || t->stride(0) == 2 * kv_heads * kKvHeadBytes),
                    fn, ": K / V must be the views kv_cache[:, 0] / kv_cache[:, 1] of a contiguous fp8 [num_pages, 2, "
                        "kv_heads (", kv_heads, "), 16384] KV cache on the device of Q");
    AITER_CHECK(static_cast<const char*>(V->data_ptr()) ==
                    static_cast<const char*>(K->data_ptr()) + kv_heads * kKvHeadBytes,
                fn, ": V must be kv_cache[:, 1] of the KV cache whose kv_cache[:, 0] is K");
}

// ------------------------------------------------------------ host metadata generator (reference)
namespace hm_host_meta {

struct WorkInfo
{
    int32_t batch_idx, partial_qo_loc, qo_start, qo_end, kv_start, kv_end, kv_offset, q_head_range;
};
static_assert(sizeof(WorkInfo) == 32, "PaWorkInfo is 8 int32");

// 64-token chunks of each request as kv_indptr positions: request b starts at kv_indptr[b] = 4 x the
// cumsum of ceil(len / 256) (its own 256-token pages) and ends at hi[b] = kv_indptr[b] + ceil(len / 64).
// Its query rows only see [lo[b], hi[b]), lo[b] = kv_indptr[b] + max(0, len - q_len - window_left) / 64
// (row 0's window; kv_indptr[b] without a window). Work items cover [lo[b], hi[b]) and are split at
// 64-token chunks (an item may start / end inside a page).
struct Pages
{
    std::vector<int32_t> lo, hi, start; // start: kv_indptr[0 .. batch]
    int64_t total = 0;                  // sum of hi - lo
};

bool make_pages(const int32_t* lens, int32_t batch, int32_t q_len, int32_t window_left, Pages& p)
{
    p.lo.resize(batch);
    p.hi.resize(batch);
    p.start.assign(batch + 1, 0);
    p.total     = 0;
    int64_t end = 0;
    for(int32_t b = 0; b < batch; ++b)
    {
        if(lens[b] < q_len)
            return false;
        const int64_t first =
            window_left < 0 ? 0
                            : std::max<int64_t>(0, int64_t(lens[b]) - q_len - window_left) / kPageSize;
        p.lo[b] = int32_t(end + first);
        p.hi[b] = int32_t(end + (int64_t(lens[b]) + kPageSize - 1) / kPageSize);
        end += (int64_t(lens[b]) + kKvPage - 1) / kKvPage * (kKvPage / kPageSize);
        if(end > INT32_MAX / 2)
            return false;
        p.start[b + 1] = int32_t(end);
        p.total += p.hi[b] - p.lo[b];
    }
    return true;
}

struct Metadata
{
    std::vector<int32_t> work_indptr, reduce_indptr, reduce_final_map, reduce_partial_map;
    std::vector<WorkInfo> work_info;
    int32_t split_rows = 0;
};

// aiter's serial generator kn_get_pa_metadata_v1_2 specialised to num_heads_k = 1, GQA 8, causal,
// uniform q_len, kv_granularity = block_size = 64 over the pages [lo, hi) of every request:
// identical to get_pa_metadata_v1 when `workers` is the CU count and there is no window.
void make_serial(const Pages& p, int32_t q_len, int32_t workers, Metadata& meta)
{
    const int32_t batch = int32_t(p.lo.size());
    meta                = Metadata{};
    meta.work_info.reserve(batch + workers);
    meta.reduce_partial_map.reserve(batch + workers);
    const int32_t average = int32_t(p.total / workers), reminder = int32_t(p.total % workers);
    const int32_t q_head_range = kGqa << 16;
    meta.work_indptr.assign(workers + 1, 0);
    meta.reduce_indptr.assign(batch + 1, 0);
    int32_t cid = 0, num_works = 0, last_reduce = 0, groups = 0;
    int32_t cur = 0, block = 0, n_split = 0, kv_begin = p.lo[0], kv_end = p.hi[0], partial = 0;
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
            const int32_t remain = kv_end - kv_begin - block;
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
                    kv_begin = p.lo[cur];
                    kv_end   = p.hi[cur];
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

struct Cut
{
    int32_t worker, b, start, end;
};

// Metadata of a fill (cuts in KV order): a request cut into more than one piece is a reduce group.
void from_cuts(const std::vector<Cut>& cuts, const Pages& p, int32_t q_len, int32_t workers, Metadata& m)
{
    const int32_t batch = int32_t(p.lo.size());
    m                   = Metadata{};
    m.work_info.reserve(cuts.size());
    m.work_indptr.assign(workers + 1, 0);
    m.reduce_indptr.assign(batch + 1, 0);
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
            if(c.end == p.hi[c.b])
            {
                m.reduce_final_map.push_back(w.qo_start);
                m.reduce_final_map.push_back(w.qo_end);
                m.reduce_partial_map.insert(m.reduce_partial_map.end(), locs.begin(), locs.end());
                last_reduce += int32_t(locs.size());
                m.reduce_indptr[++group] = last_reduce;
                locs.clear();
            }
        }
        m.work_info.push_back(w);
        m.work_indptr[c.worker + 1] = int32_t(i + 1);
    }
    for(int32_t w = 1; w <= workers; ++w)
        m.work_indptr[w] = std::max(m.work_indptr[w], m.work_indptr[w - 1]);
    for(int32_t g = group + 1; g <= batch; ++g)
        m.reduce_indptr[g] = last_reduce;
    m.split_rows = partial;
}

// Whole chunks a remaining budget `left` allows.
inline int64_t whole(double left) { return int64_t(std::floor(left + 1e-9)); }

// Bisection of the budget: 48 halvings of (lo, hi] in double precision (fill(hi) must succeed), then
// the fill that records the cuts with the final budget. The GPU generator reproduces this bit for bit,
// including budgets just below an integer where floor(budget - S + 1e-9) rounds differently per S.
template <class Fill>
void fill_min_budget(Fill&& fill, double lo, double hi)
{
    for(int it = 0; it < 48; ++it)
    {
        const double mid = 0.5 * (lo + hi);
        (fill(mid, false) ? hi : lo) = mid;
    }
    fill(hi, true);
}

// Cost-aware fill: greedy (workers in KV order, requests cut where a worker's cost cap ends,
// item_pages charged per extra item) with the smallest feasible cap; the serial metadata is kept
// unless this lowers the worst worker cost. Returns true if the cost-aware metadata was chosen.
bool make_balanced(const Pages& p, int32_t q_len, int32_t workers, double item_pages, Metadata& meta)
{
    if(item_pages <= 0)
        return false;
    const int32_t batch = int32_t(p.lo.size());
    std::vector<Cut> cuts;
    cuts.reserve(batch + workers);
    auto fill = [&](auto budget, bool record) {
        using T = decltype(budget);
        const T charge = T(item_pages);
        cuts.clear();
        int32_t b = 0, at = p.lo[0];
        for(int32_t w = 0; w < workers && b < batch; ++w)
        {
            T left     = budget;
            bool first = true;
            while(b < batch)
            {
                if(!first)
                    left -= charge;
                const int32_t take = int32_t(std::min<int64_t>(p.hi[b] - at, whole(left)));
                if(take <= 0)
                    break;
                if(record)
                    cuts.push_back({w, b, at, at + take});
                left -= take;
                at += take;
                first = false;
                if(at < p.hi[b])
                    break;
                if(++b < batch)
                    at = p.lo[b];
            }
        }
        return b == batch;
    };
    const double pages = double(p.total), hi = pages / workers + item_pages * batch + 2;
    if(!fill(hi, false))
        return false;
    fill_min_budget(fill, pages / workers, hi);
    Metadata cost;
    from_cuts(cuts, p, q_len, workers, cost);
    if(max_worker_cost(cost, item_pages) < max_worker_cost(meta, item_pages))
    {
        meta = std::move(cost);
        return true;
    }
    return false;
}

// Pair-aware cost-aware fill for the h2 object: workers (2g, 2g + 1) run in lockstep, so an extra
// item of a worker costs item_pages in its half and stall_pages in both (the partner's budget shrinks
// by stall_pages per extra item of the other half; three refills settle a pair). Always replaces the
// serial metadata (returns true).
bool make_h2(const Pages& p,
             int32_t q_len,
             int32_t workers,
             double item_pages,
             double stall_pages,
             Metadata& meta)
{
    const int32_t batch = int32_t(p.lo.size());
    std::vector<Cut> cuts;
    cuts.reserve(batch + workers);
    int32_t b = 0, at = 0;
    auto fill = [&](auto budget, bool record) {
        using T = decltype(budget);
        const T charge = T(item_pages + stall_pages), stall = T(stall_pages);
        auto half      = [&](int32_t w, T left) {
            int extras = 0;
            bool first = true;
            while(b < batch)
            {
                if(!first)
                    left -= charge;
                const int32_t take = int32_t(std::min<int64_t>(p.hi[b] - at, whole(left)));
                if(take <= 0)
                    break;
                if(record)
                    cuts.push_back({w, b, at, at + take});
                left -= take;
                at += take;
                extras += !first;
                first = false;
                if(at < p.hi[b])
                    break;
                if(++b < batch)
                    at = p.lo[b];
            }
            return extras;
        };
        cuts.clear();
        b  = 0;
        at = p.lo[0];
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
                const int ea = half(w, budget - stall * assumed);
                const int eb = w + 1 < workers ? half(w + 1, budget - stall * ea) : 0;
                if(eb == assumed)
                    break;
                assumed = eb;
            }
        }
        return b == batch;
    };
    const double pages = double(p.total);
    const double hi    = pages / workers + (item_pages + 2 * stall_pages) * batch + 2;
    if(!fill(hi, false))
        return false;
    fill_min_budget(fill, pages / workers, hi);
    from_cuts(cuts, p, q_len, workers, meta);
    return true;
}

} // namespace hm_host_meta

} // namespace

namespace {

// Metadata buffer of the persistent kernels (int32 offsets, every array 64-byte aligned; Python mirrors it in
// _pa_hm_layout) for the capacities max_batch = Bc and grid_workers = G:
//   work_indptr [G + 1]: the metadata workers, then empty workers (= the last value: padding of a cluster
//   launch's grid, or a grid sized for more workers than this metadata uses),
//   work_info [Bc + G, 8], reduce_indptr [Bc + 1], reduce_final_map [Bc, 2], reduce_partial_map [Bc + G],
//   request_table [Bc, 4] = {group (-1: direct), pieces n, reduce_indptr[group], mergers p},
//   records [G, 16]: the q8 object's first-item record of every grid worker w (kernarg 0x78):
//   {work_info[work_indptr[w]] (8), work_indptr[w], work_indptr[w + 1], kv_indptr[b], context_lens[b], 0 x 4}
//   (a worker without items: dwords 8 / 9 only),
//   kv_indptr [Bc + 1]: 64-token chunks, 4 x the cumsum of ceil(context_lens / 256) (the kernel's kv_indptr, 0x88),
//   info [32]: {status, split rows, items, groups, largest items per worker, 1 if the cost-aware fill was chosen,
//   ...} (written by both generators; the GPU generator's status != 0 means it wrote an empty schedule).
struct MetaLayout
{
    int64_t work_indptr, work_info, reduce_indptr, reduce_final_map, reduce_partial_map, request_table,
        records, kv_indptr, info, total;
};
constexpr int64_t kMetaInfoWords = 32;
MetaLayout meta_layout(int64_t max_batch, int64_t grid_workers)
{
    auto up             = [](int64_t x) { return (x + 15) / 16 * 16; };
    const int64_t cap   = max_batch + grid_workers;
    MetaLayout l{};
    int64_t o            = 0;
    l.work_indptr        = o;
    o                    = up(o + grid_workers + 1);
    l.work_info          = o;
    o                    = up(o + 8 * cap);
    l.reduce_indptr      = o;
    o                    = up(o + max_batch + 1);
    l.reduce_final_map   = o;
    o                    = up(o + 2 * max_batch);
    l.reduce_partial_map = o;
    o                    = up(o + cap);
    l.request_table      = o;
    o                    = up(o + 4 * max_batch);
    l.records            = o;
    o                    = up(o + kRecordDwords * grid_workers);
    l.kv_indptr          = o;
    o                    = up(o + max_batch + 1);
    l.info               = o;
    l.total              = o + kMetaInfoWords;
    return l;
}

} // namespace

// Host metadata generator (reference): fills `staging` (contiguous int32 CPU tensor, pinned) in the layout
// meta_layout(max_batch, grid_workers) and copies it to `dst` (int32 device tensor of the same size) with one
// hipMemcpyAsync on the stream; no device allocation. Each call first waits (one event per staging buffer) for
// the previous copy out of the same buffer, so the host never overwrites data still being copied. Unused tails
// are zero (reduce_indptr / kv_indptr: entries past batch repeat the last value).
// context_lens: CPU [batch <= Bc] KV lengths incl. the q_len new tokens (>= q_len).
// window_left >= 0: items cover only the chunks the query rows can see (see Pages); the launch must use
// the same window_left. -1: whole contexts.
// info [>= 9] (CPU) = {work items, split rows, reduce groups, partial-map entries, largest group,
//               wait mode possible (every group has a merger and no worker has more than one
//               split item before its last item), largest items per worker,
//               1 if the cost-aware fill was chosen (0: aiter's serial metadata), pages covered}.
// item_pages <= 0: aiter's get_pa_metadata_v1 split. stall_pages > 0 (with item_pages > 0): the
// pair-aware fill for the h2 object.
AITER_CTYPES_DEFINE_ENTRYPOINT(
    pa_decode_bf16_hm_metadata,
    (aiter_tensor_t* dst,
     aiter_tensor_t* context_lens,
     aiter_tensor_t* staging,
     aiter_tensor_t* info,
     int q_len,
     int window_left,
     int workers,
     int max_batch,
     int grid_workers,
     float item_pages,
     float stall_pages,
     int kv_heads,
     hipStream_t stream),
    (dst, context_lens, staging, info, q_len, window_left, workers, max_batch, grid_workers,
     item_pages, stall_pages, kv_heads, stream))
{
    constexpr const char* fn = "pa_decode_bf16_hm_metadata";
    const aiter_tensor_t* host[] = {context_lens, staging, info};
    for(const aiter_tensor_t* t : host)
        AITER_CHECK(t && t->is_cpu() && t->dtype() == AITER_DTYPE_i32 && t->is_contiguous(), fn,
                    ": context_lens / staging / info must be contiguous int32 CPU tensors");
    const int64_t batch = context_lens->numel();
    AITER_CHECK(q_len == 1 || q_len == 8, fn, ": q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(window_left >= -1, fn, ": window_left must be >= -1, got ", window_left);
    AITER_CHECK(batch >= 1 && batch <= max_batch && max_batch <= INT32_MAX / 16, fn, ": bad batch ",
                batch, " (max_batch ", max_batch, ")");
    AITER_CHECK(workers >= 1 && workers <= grid_workers && grid_workers <= kMaxPsWorkers, fn,
                ": need 1 <= workers <= grid_workers <= ", kMaxPsWorkers, ", got ", workers, " / ",
                grid_workers);
    const MetaLayout L  = meta_layout(max_batch, grid_workers);
    const int64_t total = L.total;
    AITER_CHECK((int64_t)staging->numel() == total && info->numel() >= 9, fn, ": staging must hold ",
                total, " int32 and info 9");
    AITER_CHECK(dst && !dst->is_cpu() && dst->dtype() == AITER_DTYPE_i32 && dst->is_contiguous() &&
                    (int64_t)dst->numel() == total,
                fn, ": dst must be a contiguous int32 device tensor like staging");

    HipDeviceGuard device_guard{dst->device_id};
    hipEvent_t copied = nullptr;
    {
        static std::mutex lock;
        static std::map<std::pair<int, const void*>, hipEvent_t> events;
        std::lock_guard<std::mutex> guard(lock);
        hipEvent_t& e = events[{dst->device_id, staging->data_ptr()}];
        if(!e)
            HIP_CALL(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        copied = e;
    }
    HIP_CALL(hipEventSynchronize(copied)); // the previous copy out of `staging` has finished

    hm_host_meta::Pages pages;
    AITER_CHECK(hm_host_meta::make_pages(static_cast<const int32_t*>(context_lens->data_ptr()),
                                    int32_t(batch), q_len, window_left, pages),
                fn, ": every context length must be >= q_len (and the total < 2^30 pages)");
    hm_host_meta::Metadata m;
    AITER_CHECK(kv_heads == 2 || kv_heads == 4, fn, ": kv_heads must be 2 or 4, got ", kv_heads);
    hm_host_meta::make_serial(pages, q_len, workers, m);
    const bool balanced = item_pages > 0 && stall_pages > 0
                              ? hm_host_meta::make_h2(pages, q_len, workers, item_pages, stall_pages, m)
                              : hm_host_meta::make_balanced(pages, q_len, workers, item_pages, m);
    // at most two split items per worker (its first and its last): the split buffers' capacity
    AITER_CHECK((int64_t)m.work_info.size() <= batch + workers &&
                    (int64_t)m.reduce_partial_map.size() <= batch + workers &&
                    m.split_rows <= 2 * int64_t(q_len) * workers,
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
        int32_t deferred = 0; // split items before the worker's last item (wait mode allows one)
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

    int32_t* w_indptr = static_cast<int32_t*>(staging->data_ptr());
    int32_t* w_info   = w_indptr + L.work_info;
    int32_t* r_indptr = w_indptr + L.reduce_indptr;
    int32_t* f_map    = w_indptr + L.reduce_final_map;
    int32_t* p_map    = w_indptr + L.reduce_partial_map;
    int32_t* table    = w_indptr + L.request_table;
    std::memset(w_indptr, 0, total * sizeof(int32_t));
    std::memcpy(w_indptr, m.work_indptr.data(), (workers + 1) * sizeof(int32_t));
    std::fill(w_indptr + workers + 1, w_indptr + grid_workers + 1, m.work_indptr[workers]);
    std::memcpy(w_info, m.work_info.data(), m.work_info.size() * sizeof(hm_host_meta::WorkInfo));
    std::memcpy(r_indptr, m.reduce_indptr.data(), (batch + 1) * sizeof(int32_t));
    std::fill(r_indptr + batch + 1, r_indptr + max_batch + 1, m.reduce_indptr[batch]);
    std::memcpy(f_map, m.reduce_final_map.data(), m.reduce_final_map.size() * sizeof(int32_t));
    std::memcpy(p_map, m.reduce_partial_map.data(), m.reduce_partial_map.size() * sizeof(int32_t));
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
    out[8]       = int32_t(pages.total);
    int32_t* dev_info = w_indptr + L.info; // the device copy of the GPU generator's info words
    dev_info[1]       = m.split_rows;
    dev_info[2]       = int32_t(m.work_info.size());
    dev_info[3]       = int32_t(groups);
    dev_info[4]       = max_items;
    dev_info[5]       = balanced ? 1 : 0;
    {
        const int32_t* lens = static_cast<const int32_t*>(context_lens->data_ptr());
        int32_t* records    = w_indptr + L.records;
        for(int64_t w = 0; w < grid_workers; ++w)
        {
            int32_t* d        = records + kRecordDwords * w;
            const int32_t one = w_indptr[w];
            d[8]              = one;
            d[9]              = w_indptr[w + 1];
            if(d[9] <= one)
                continue;
            const hm_host_meta::WorkInfo& item = m.work_info[one];
            std::memcpy(d, &item, sizeof(item));
            d[10] = pages.start[item.batch_idx];
            d[11] = lens[item.batch_idx];
        }
        int32_t* kv_indptr = w_indptr + L.kv_indptr;
        std::memcpy(kv_indptr, pages.start.data(), (batch + 1) * sizeof(int32_t));
        std::fill(kv_indptr + batch + 1, kv_indptr + max_batch + 1, pages.start[batch]);
    }

    HIP_CALL(hipMemcpyAsync(dst->data_ptr(), w_indptr, total * sizeof(int32_t),
                            hipMemcpyHostToDevice, stream));
    HIP_CALL(hipEventRecord(copied, stream));
    return 0;
}

// GPU metadata (pa_decode_bf16_ps_meta::meta_kernel, one workgroup of 256 threads): the host generator's tables for
// stall_pages 0, computed from context_lens on the device into `dst` (layout meta_layout(max_batch, grid_workers)).
// No host work, no allocation, no sync: capture it in a CUDA graph (or launch it before the graph) once per step;
// every PA launch of the step reads the same tables.
//   context_lens : device int32 [capacity <= max_batch]; the first entry <= 0 ends the batch (CUDA-graph padding
//                  must use length 0), num_requests (nullable device int32 [1]) bounds it too. A request of the
//                  batch the kernels cannot run (length in [1, q_len), or above row_stride pages) is dropped: no
//                  work (its rows are not written), the others scheduled; info[0] = 6. The host generator raises.
//   workers      : metadata workers; the grid is grid_workers = round_up(workers, pad) (pad = cluster size).
//   item_pages   : integral charge per extra item (16 verify, 12 decode; <= 0: aiter's serial generator only).
//   row_stride   : 0: kv_indptr = 4 x cumsum(ceil(len / 256)) (flattened page table, like the host generator);
//                  > 0: kv_indptr[b] = 4 b row_stride (kv_indices is a [capacity, row_stride] block table;
//                  a request above row_stride pages is dropped).
// info (device, dst[info..]): {status (0 ok; 6 requests dropped, the rest scheduled; else the kernel wrote an empty
// schedule: 1 invalid arguments or overlong request, 2 no feasible cap, 4 work-item capacity exceeded), split
// rows, items, groups, largest items per worker, cost-aware fill chosen, K*, flags, clocks, ..., [18] dropped
// requests, [19] first dropped request (-1)}.
AITER_CTYPES_DEFINE_ENTRYPOINT(
    pa_decode_bf16_hm_metadata_gpu,
    (aiter_tensor_t* dst,
     aiter_tensor_t* context_lens,
     aiter_tensor_t* num_requests,
     int q_len,
     int window_left,
     int workers,
     int pad,
     int max_batch,
     int grid_workers,
     float item_pages,
     int row_stride,
     hipStream_t stream),
    (dst, context_lens, num_requests, q_len, window_left, workers, pad, max_batch, grid_workers, item_pages,
     row_stride, stream))
{
    namespace pm             = pa_decode_bf16_ps_meta;
    constexpr const char* fn = "pa_decode_bf16_hm_metadata_gpu";
    AITER_CHECK(dst && !dst->is_cpu() && dst->dtype() == AITER_DTYPE_i32 && dst->is_contiguous(), fn,
                ": dst must be a contiguous int32 device tensor");
    const int device = dst->device_id;
    check_dev_i32(context_lens, "context_lens", device, 1);
    if(num_requests)
        check_dev_i32(num_requests, "num_requests", device, 1);
    const int64_t capacity = context_lens->numel();
    pad                    = pad > 1 ? pad : 1;
    AITER_CHECK(q_len == 1 || q_len == 8, fn, ": q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(window_left >= -1, fn, ": window_left must be >= -1, got ", window_left);
    AITER_CHECK(capacity <= max_batch && max_batch <= pm::kMaxBatch, fn, ": context_lens holds ", capacity,
                " requests, max_batch ", max_batch, " (at most ", pm::kMaxBatch, ")");
    AITER_CHECK(workers >= 1 && (workers + pad - 1) / pad * pad == grid_workers &&
                    grid_workers <= pm::kMaxWorkers,
                fn, ": need grid_workers = round_up(workers, pad) <= ", pm::kMaxWorkers, ", got ", workers,
                " / ", pad, " / ", grid_workers);
    AITER_CHECK(item_pages <= 0 || (item_pages == std::floor(item_pages) && item_pages < (1 << 20)), fn,
                ": item_pages must be integral (or <= 0), got ", item_pages);
    AITER_CHECK(row_stride >= 0, fn, ": row_stride must be >= 0");
    // kv_indptr[b] = 4 b row_stride is an int32 chunk index
    AITER_CHECK(int64_t(kKvPage / kPageSize) * max_batch * row_stride <= INT32_MAX, fn,
                ": 4 * max_batch * row_stride must fit in int32, got ", max_batch, " x ", row_stride);
    const MetaLayout L = meta_layout(max_batch, grid_workers);
    AITER_CHECK((int64_t)dst->numel() == L.total, fn, ": dst must hold ", L.total, " int32");

    HipDeviceGuard device_guard{device};
    {
        static std::mutex lock;
        static std::vector<int> ready;
        std::lock_guard<std::mutex> guard(lock);
        if(std::find(ready.begin(), ready.end(), device) == ready.end())
        {
            for(auto kernel : {pm::meta_kernel<false>, pm::meta_kernel<true>})
                HIP_CALL(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                             hipFuncAttributeMaxDynamicSharedMemorySize,
                                             int(pm::lds_bytes())));
            ready.push_back(device);
        }
    }
    int32_t* base = static_cast<int32_t*>(dst->data_ptr());
    pm::Args a{};
    a.context_lens       = static_cast<const int32_t*>(context_lens->data_ptr());
    a.batch_dev          = num_requests ? static_cast<const int32_t*>(num_requests->data_ptr()) : nullptr;
    a.batch              = int32_t(capacity);
    a.q_len              = q_len;
    a.workers            = workers;
    a.pad                = pad;
    a.gqa                = kGqa;
    a.chunks             = kKvPage / kPageSize;
    a.row_stride         = row_stride;
    a.cap_items          = int32_t(max_batch + grid_workers);
    a.window_left        = window_left;
    a.item_pages         = item_pages > 0 ? double(item_pages) : 0.0;
    a.kv_indptr          = base + L.kv_indptr;
    a.work_indptr        = base + L.work_indptr;
    a.work_info          = base + L.work_info;
    a.reduce_indptr      = base + L.reduce_indptr;
    a.reduce_final_map   = base + L.reduce_final_map;
    a.reduce_partial_map = base + L.reduce_partial_map;
    a.request_table      = base + L.request_table;
    a.records            = base + L.records;
    a.info               = base + L.info;
    // Capacity is fixed at capture; the device still determines the active batch on every replay.
    if(capacity <= pm::kSmallBatch)
        hipLaunchKernelGGL(pm::meta_kernel<true>, dim3(1), dim3(pm::kThreads),
                           uint32_t(pm::lds_bytes()), stream, a.context_lens, a);
    else
        hipLaunchKernelGGL(pm::meta_kernel<false>, dim3(1), dim3(pm::kThreads),
                           uint32_t(pm::lds_bytes()), stream, a.context_lens, a);
    HIP_CALL(hipGetLastError());
    return 0;
}

// Two launches for all layers sharing one block table, once per decode step.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    pa_decode_bf16_hm_routed_records,
    (aiter_tensor_t * base,
     aiter_tensor_t* indices,
     aiter_tensor_t* colors,
     aiter_tensor_t* scores,
     aiter_tensor_t* records,
     aiter_tensor_t* table,
     aiter_tensor_t* selected,
     int64_t max_batch,
     int64_t policy,
     hipStream_t stream),
    (base, indices, colors, scores, records, table, selected, max_batch, policy, stream))
{
    namespace loc         = pa_q1;
    constexpr int workers = loc::kWorkers;
    static_assert(loc::kChunks == kKvPage / kPageSize);
    static_assert(loc::kRecordVecs * sizeof(int4) == kRecordDwords * sizeof(int32_t));
    static_assert(loc::kHeads == 2 * loc::kReadersPerWorker);
    AITER_CHECK(base && !base->is_cpu() && max_batch >= 1 &&
                    max_batch <= pa_decode_bf16_ps_meta::kMaxBatch && policy >= loc::Fixed &&
                    policy <= loc::Auto,
                "local Q1: invalid metadata, batch or policy");
    const int device = base->device_id;
    HipDeviceGuard guard{device};
    const auto layout = meta_layout(max_batch, workers);
    check_dev_i32(base, "base", device, layout.total);
    check_dev_i32(indices, "indices", device, 1);
    check_dev_i32(colors, "colors", device, 1);
    AITER_CHECK(base->numel() == layout.total && colors->dim() == 2 && colors->size(0) <= 65535 &&
                    colors->size(1) <= INT32_MAX && indices->numel() <= INT32_MAX,
                "local Q1: expected GPU metadata for 256 workers and colors [layers, pages]");
    const int64_t layers = colors->size(0);
    check_dev_i32(scores, "scores", device, layers * workers * 4);
    check_dev_i32(records,
                  "paired records",
                  device,
                  layers * workers * loc::kReadersPerWorker * kRecordDwords);
    check_dev_i32(selected, "selected", device, layers);
    if(policy != loc::Auto)
        check_dev_i32(table, "paired table", device, 4 * max_batch);
    int* data   = static_cast<int*>(base->data_ptr());
    auto* votes = static_cast<int4*>(scores->data_ptr());
    hipLaunchKernelGGL(loc::score_pages,
                       dim3(workers, layers),
                       dim3(loc::kScoreThreads),
                       0,
                       stream,
                       data + layout.work_indptr,
                       reinterpret_cast<int4*>(data + layout.work_info),
                       static_cast<const int*>(indices->data_ptr()),
                       indices->numel(),
                       static_cast<const int*>(colors->data_ptr()),
                       colors->size(1),
                       votes);
    HIP_CALL(hipGetLastError());
    hipLaunchKernelGGL(loc::emit_pairs,
                       dim3(1, layers),
                       dim3(workers),
                       0,
                       stream,
                       votes,
                       reinterpret_cast<int4*>(data + layout.records),
                       reinterpret_cast<int4*>(data + layout.request_table),
                       data + layout.info,
                       max_batch,
                       static_cast<int4*>(records->data_ptr()),
                       table ? static_cast<int4*>(table->data_ptr()) : nullptr,
                       static_cast<int*>(selected->data_ptr()),
                       policy);
    HIP_CALL(hipGetLastError());
}

namespace {

// Checks of everything but the KV cache; returns {requests (context_lens.numel()), workers, split_rows}.
struct PsShape
{
    int64_t batch, workers, split_rows;
};
PsShape ps_check(const char* fn,
                 const aiter_tensor_t* Q,
                 const aiter_tensor_t* context_lens,
                 const aiter_tensor_t* kv_indptr,
                 const aiter_tensor_t* kv_indices,
                 const aiter_tensor_t* work_indptr,
                 const aiter_tensor_t* work_info,
                 const aiter_tensor_t* split_o,
                 const aiter_tensor_t* split_lse,
                 const aiter_tensor_t* reduce_indptr,
                 const aiter_tensor_t* reduce_partial_map,
                 const aiter_tensor_t* request_table,
                 const aiter_tensor_t* counters,
                 const aiter_tensor_t* out,
                 const aiter_tensor_t* sinks,
                 const aiter_tensor_t* status,
                 int64_t q_len,
                 int64_t kv_heads,
                 int64_t window_left,
                 int64_t ring_slots,
                 int64_t pipe,
                 int64_t fuse_mode,
                 int64_t use_q8,
                 int64_t timeout_us,
                 int64_t use_h2,
                 int64_t h2_slots,
                 int64_t cluster,
                 const float (&scales)[4])
{
    const int device = Q->device_id;
    AITER_CHECK(q_len == 1 || q_len == 8, fn, ": q_len must be 1 or 8, got ", q_len);
    AITER_CHECK(kv_heads == 2 || kv_heads == 4, fn, ": kv_heads must be 2 or 4, got ", kv_heads);
    AITER_CHECK(window_left == -1 || window_left == 2047, fn,
                ": window_left must be -1 or 2047, got ", window_left);
    AITER_CHECK(ring_slots >= 3 && ring_slots <= 8, fn, ": ring_slots must be in [3, 8], got ",
                ring_slots);
    for(const float sc : scales)
        AITER_CHECK(std::isfinite(sc) && sc >= 0.0f, fn,
                    ": scales must be finite and > 0 (0 = default), got ", sc);
    AITER_CHECK(pipe >= -1 && pipe <= 1 && use_q8 >= -1 && use_q8 <= 1 && fuse_mode >= 0 &&
                    fuse_mode <= 2 && timeout_us > 0 && timeout_us <= 40000000 && use_h2 >= -1 &&
                    use_h2 <= 0 && (h2_slots == 0 || (h2_slots >= 3 && h2_slots <= 8)) &&
                    cluster >= 0 && cluster <= kPsMaxCluster,
                fn, ": bad pipe / use_q8 / fuse_mode / timeout_us / use_h2 / h2_slots / cluster");
    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8 && Q->dim() == 3 && Q->is_contiguous(), fn,
                ": Q must be contiguous fp8 3-D");
    AITER_CHECK(out->device_id == device, fn, ": Q/out must be on the same device");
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
    // fp32-sized split rows must fit in 2 GiB (32-bit offsets).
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
    return {batch, workers, split_rows};
}

// Object choice, schedule-dependent kernel arguments and the launch. `args`
// holds every pointer / stride / scale. Returns the launch code of pa_decode_bf16_hm_asm.
int ps_launch(const std::string& arch_id,
              HmPsKernelArgs& args,
              int64_t workers,
              int64_t split_rows,
              int q_len,
              int kv_heads,
              int ring_slots,
              int q8_slots,
              int pipe,
              int fuse_mode,
              int use_q8,
              int timeout_us,
              int use_h2,
              int h2_slots,
              int cluster,
              hipStream_t stream)
{
    const int64_t cus     = (int64_t)get_num_cu_func();
    const bool pipelined  = q_len > 1 && (pipe >= 0 ? pipe != 0 : workers <= cus);
    const bool q8         = kv_heads == 4 && q_len == 8 && (use_q8 >= 0 ? use_q8 != 0 : pipelined);
    const int threads     = q8 ? int(32 * kPsQ8Waves) : 32 * q_len * kv_heads / 2;
    const int slots       = q8 && q8_slots ? q8_slots : ring_slots;
    const size_t lds_bytes = size_t(slots) * 2 * kPageSize * (kv_heads * kHeadDim + 16);
    AiterAsmKernel* kernel = load_hm_kernel(arch_id, q8 ? "q8" : "main");
    uint32_t mode          = uint32_t(fuse_mode);
    if(mode == 1 && workers > (int64_t)resident_workgroups(kernel, threads, lds_bytes))
        mode = 0;
    // h2 object (Hkv 2 verify): wait mode only (the main object runs last-arrival mode), its
    // ceil(workers / 2) workgroups resident; a requested wait mode the main object could not keep
    // (2 workgroups per CU not all resident) stays wait on the h2 object.
    const int h2_ring       = h2_slots ? h2_slots : 5;
    const size_t h2_lds       = size_t(2) * h2_ring * kPsTwoHeadSlotBytes + 576;
    const int64_t h2_groups = (workers + 1) / 2;
    bool h2                 = false;
    AiterAsmKernel* h2_kernel = nullptr;
    if(use_h2 != 0 && kv_heads == 2 && q_len == 8 && workers > 0 &&
       (fuse_mode == 1 || fuse_mode == 2 || split_rows <= 1))
    {
        h2_kernel = load_hm_kernel(arch_id, "h2");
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
    if(C && (grid % C || !stream_all_cus(stream, cus)))
        C = 0;

    HmKernelArgs& a      = args.base;
    a.table_stride     = 0u;
    a.ring_slots       = h2 ? (uint32_t)h2_ring : (uint32_t)slots;
    a.reserved_stride  = h2 || q8 || pipelined ? 1u : 0u; // kernarg 0x70: pipelined verify
    a.log2_splits      = h2 ? (uint32_t)workers : 0u;   // 0x74: the h2 object's metadata workers
    args.mode          = mode;
    args.timeout       = (uint32_t)timeout_us * 100;
    size_t arg_size    = sizeof(args);

    if(workers > 0)
    {
        const int block = h2 ? int(32 * kPsH2Waves) : threads;
        AiterAsmKernelArgs launch{&args, &arg_size, (int)grid, 1, 1, block, 1, 1, stream};
        launch.smem = (unsigned int)(h2 ? h2_lds : lds_bytes);
        if(C)
            launch.cluster_x = C;
        kernel->launch_kernel(launch);
    }
    return int(mode) | (!h2 && q8 ? 4 : 0) | (h2 ? 8 : 0) | (C << 8);
}

// Kernel arguments of the metadata / output / reduce tensors.
void ps_fill_args(HmPsKernelArgs& args,
                  const aiter_tensor_t* Q,
                  const aiter_tensor_t* context_lens,
                  const aiter_tensor_t* kv_indptr,
                  const aiter_tensor_t* kv_indices,
                  const aiter_tensor_t* work_indptr,
                  const aiter_tensor_t* work_info,
                  const aiter_tensor_t* split_o,
                  const aiter_tensor_t* split_lse,
                  const aiter_tensor_t* reduce_indptr,
                  const aiter_tensor_t* reduce_partial_map,
                  const aiter_tensor_t* request_table,
                  const aiter_tensor_t* counters,
                  const aiter_tensor_t* out,
                  const aiter_tensor_t* sinks,
                  const aiter_tensor_t* status,
                  int q_len,
                  int kv_heads,
                  int window_left,
                  const float (&scales)[4])
{
    HmKernelArgs& a           = args.base;
    a.output                = out->data_ptr();
    a.query                 = Q->data_ptr();
    a.kv_lengths            = context_lens->data_ptr();
    a.q_len                 = (uint32_t)q_len;
    a.window_left           = window_left;
    for(int i = 0; i < 4; ++i)
        a.scales[i] = scales[i];
    a.kv_heads              = (uint32_t)kv_heads;
    a.token_stride_bytes    = (uint32_t)(kv_heads * kHeadDim);
    a.query_stride_bytes    = kGqa * a.token_stride_bytes;
    a.output_stride_bytes   = 2 * a.query_stride_bytes;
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
    args.status             = status ? (uint32_t*)status->data_ptr() : nullptr;
}

void ps_set_kv_and_gate(const char* fn,
                        HmPsKernelArgs& args,
                        const aiter_tensor_t* Q,
                        const aiter_tensor_t* K,
                        const aiter_tensor_t* V,
                        const aiter_tensor_t* records,
                        int64_t record_count,
                        const aiter_tensor_t* gate,
                        float eps)
{
    auto& a          = args.base;
    const int device = Q->device_id;
    check_hm_kv(fn, K, V, a.kv_heads, device);
    if(records)
    {
        check_dev_i32(records, "records", device, kRecordDwords * record_count);
        AITER_CHECK((reinterpret_cast<uintptr_t>(records->data_ptr()) & 63) == 0,
                    fn,
                    ": records must be 64-byte aligned");
        a.partial_o = static_cast<float*>(records->data_ptr());
    }
    AITER_CHECK(std::isfinite(eps) && eps >= 0.0f, fn, ": eps must be finite and >= 0, got ", eps);
    a.key               = K->data_ptr();
    a.value             = V->data_ptr();
    a.chunk_stride      = kKvChunkStride;
    a.page_stride_bytes = 2 * a.kv_heads * kKvHeadBytes;
    args.gate_stride    = gate_stride_bytes(fn, gate, Q->size(0), a.kv_heads * kGqa, device);
    args.gate           = gate ? gate->data_ptr() : nullptr;
    args.eps            = eps;
}

// Cache device properties, never the current stream's CU mask.
bool local_q1_supported(int device, hipStream_t stream)
{
#ifdef AITER_ENABLE_CLUSTER_LAUNCH
    static SynchronizedCache<int, bool> devices;
    const bool supported = devices.get_or_create(device, [device]() {
        hipDeviceProp_t props{};
        HIP_CALL(hipGetDeviceProperties(&props, device));
        return gfx1250_stepping(props) == Gfx1250Stepping::B0OrLater &&
               props.multiProcessorCount == pa_q1::kWorkers && is_gfx1250_asm_supported();
    });
    return supported && stream_all_cus(stream, pa_q1::kWorkers);
#else
    return false;
#endif
}

} // namespace

// Persistent head_major attention with the fused split reduce (and optionally the fused epilogue), one launch.
// Returns the launch configuration: bits 0-1 = fuse mode used (0 last, 1 wait, 2 off), bit 2 = the q8 object
// ran, bit 3 = the h2 object ran, bits 8-12 = cluster size of the launch (0: plain launch).
//   pipe      : -1 auto (pipelined verify loop when workers <= CUs), 0 / 1 forced.
//   fuse_mode : 1 wait (falls back to last when the workers are not all resident; pass 1 only
//               if pa_decode_bf16_hm_metadata's info[5] is 1), 0 last, 2 off (timing only).
//   timeout_us: wait-mode poll limit per merger (then the group's completion merges its share).
//   status    : nullable int32 [>= 4] status words (see the header of this section).
//   use_q8    : -1 auto (Hkv 4, q_len 8 and the pipelined loop), 0 never, 1 whenever Hkv 4 q_len 8.
//   use_h2    : -1 auto (Hkv 2, q_len 8, wait mode or no split rows, ceil(workers / 2) workgroups
//               resident), 0 never.
//   h2_slots  : ring slots of each half of the h2 object (3..8, 0 = 5).
//   cluster   : cluster size (0 or 1: plain launch, 2..16); the launch is plain when the grid is not
//               a multiple of it, the stream is CU-masked, or the build has no cluster launch.
//   softmax_scale / q_scale / k_scale / v_scale: kernarg 0x40..0x4c (0.0 = the default 1/8, 1, 1, 1):
//               score = softmax_scale q_scale k_scale (q . k) (log2 domain inside the kernel, also the
//               LSE / sink units), out = v_scale sum_j p_j v_j.
//   K / V      : the layer's KV cache kv_cache, fp8 [num_pages, 2, kv_heads, 16384], as the views
//                K = kv_cache[:, 0], V = kv_cache[:, 1] (see check_hm_kv): page e holds 256 tokens;
//                K[e, h] / V[e, h] is 4 chunks of 64 tokens x 4096 bytes in WMMA fragment order
//                (V transposed). Byte offsets: aiter.pa_decode_bf16_kv_offsets; writer
//                aiter.pa_decode_bf16_write_kv.
//   kv_indptr  : 64-token chunks, request b at 4 x the cumsum of ceil(context_lens / 256) (the
//                metadata's kv_indptr); kv_indices: one int32 per 256-token page,
//                request b's pages at kv_indices[kv_indptr[b] / 4 ..].
//   records    : nullable int32 [grid workers, 16], 64-byte aligned: the q8 object's first-item
//                records (kernarg 0x78, from the metadata); null: the kernel's chained loads,
//                bitwise the same output.
//   q8_slots   : ring of the q8 object (0 = 6, the validated value).
//   gate / eps : fused epilogue (nullable gate, see gate_stride_bytes): every output row o of a head is stored as
//                bf16(o rsqrt(mean(o^2) + eps) sigmoid(gate)) (kernarg 0xf0 / 0xf8 / 0xfc); null: plain output.
// Objects: main / q8 / h2. On the same split points every object gives bitwise equal
// rows, and verify rows equal decode rows bitwise.
AITER_CTYPES_DEFINE_ENTRYPOINT(pa_decode_bf16_hm_asm,
                               (aiter_tensor_t * Q,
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
                                aiter_tensor_t* records,
                                aiter_tensor_t* out,
                                aiter_tensor_t* sinks,
                                aiter_tensor_t* status,
                                aiter_tensor_t* gate,
                                int64_t q_len,
                                int64_t kv_heads,
                                int64_t window_left,
                                int64_t ring_slots,
                                int64_t q8_slots,
                                int64_t pipe,
                                int64_t fuse_mode,
                                int64_t use_q8,
                                int64_t timeout_us,
                                int64_t use_h2,
                                int64_t h2_slots,
                                int64_t cluster,
                                float softmax_scale,
                                float q_scale,
                                float k_scale,
                                float v_scale,
                                float eps,
                                hipStream_t stream),
                               (Q,
                                K,
                                V,
                                context_lens,
                                kv_indptr,
                                kv_indices,
                                work_indptr,
                                work_info,
                                split_o,
                                split_lse,
                                reduce_indptr,
                                reduce_partial_map,
                                request_table,
                                counters,
                                records,
                                out,
                                sinks,
                                status,
                                gate,
                                q_len,
                                kv_heads,
                                window_left,
                                ring_slots,
                                q8_slots,
                                pipe,
                                fuse_mode,
                                use_q8,
                                timeout_us,
                                use_h2,
                                h2_slots,
                                cluster,
                                softmax_scale,
                                q_scale,
                                k_scale,
                                v_scale,
                                eps,
                                stream))
{
    constexpr const char* fn = "pa_decode_bf16_hm_asm";
    AITER_CHECK(Q && K && V && out, fn, ": Q/K/V/out must be non-null");
    HipDeviceGuard device_guard{Q->device_id};
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict", fn,
                ": only supported on gfx1250, got ", arch_id);
    const float scales[4] = {softmax_scale, q_scale, k_scale, v_scale};
    const PsShape shape   = ps_check(fn, Q, context_lens, kv_indptr, kv_indices, work_indptr,
                                     work_info, split_o, split_lse, reduce_indptr,
                                     reduce_partial_map, request_table, counters, out, sinks,
                                     status, q_len, kv_heads, window_left, ring_slots, pipe,
                                     fuse_mode, use_q8, timeout_us, use_h2, h2_slots, cluster,
                                     scales);
    AITER_CHECK(q8_slots == 0 || (q8_slots >= 3 && q8_slots <= 8), fn,
                ": q8_slots must be 0 or in [3, 8], got ", q8_slots);
    HmPsKernelArgs args{};
    ps_fill_args(args, Q, context_lens, kv_indptr, kv_indices, work_indptr, work_info, split_o,
                 split_lse, reduce_indptr, reduce_partial_map, request_table, counters, out, sinks,
                 status, q_len, kv_heads, window_left, scales);
    ps_set_kv_and_gate(fn, args, Q, K, V, records, shape.workers, gate, eps);
    return ps_launch(arch_id, args, shape.workers, shape.split_rows, q_len, kv_heads,
                     ring_slots, q8_slots ? q8_slots : kQ8Slots, pipe, fuse_mode, use_q8,
                     timeout_us, use_h2, h2_slots, cluster, stream);
}

AITER_CTYPES_DEFINE_ENTRYPOINT(pa_decode_bf16_hm_local_supported, (hipStream_t stream), (stream))
{
    int device;
    HIP_CALL(hipGetDevice(&device));
    return local_q1_supported(device, stream);
}

AITER_CTYPES_DEFINE_ENTRYPOINT(pa_decode_bf16_hm_routed_asm,
                               (aiter_tensor_t * Q,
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
                                aiter_tensor_t* records,
                                aiter_tensor_t* out,
                                aiter_tensor_t* sinks,
                                aiter_tensor_t* status,
                                aiter_tensor_t* gate,
                                int64_t ring_slots,
                                int64_t fuse_mode,
                                int64_t timeout_us,
                                int automatic,
                                float softmax_scale,
                                float q_scale,
                                float k_scale,
                                float v_scale,
                                float eps,
                                hipStream_t stream),
                               (Q,
                                K,
                                V,
                                context_lens,
                                kv_indptr,
                                kv_indices,
                                work_indptr,
                                work_info,
                                split_o,
                                split_lse,
                                reduce_indptr,
                                reduce_partial_map,
                                request_table,
                                counters,
                                records,
                                out,
                                sinks,
                                status,
                                gate,
                                ring_slots,
                                fuse_mode,
                                timeout_us,
                                automatic,
                                softmax_scale,
                                q_scale,
                                k_scale,
                                v_scale,
                                eps,
                                stream))
{
    constexpr const char* fn = "pa_decode_bf16_hm_routed_asm";
    constexpr int workers = pa_q1::kWorkers, heads = pa_q1::kHeads;
    constexpr int readers = pa_q1::kReadersPerWorker * workers;
    AITER_CHECK(Q && Q->is_gpu() && out && records &&
                    (automatic ? ring_slots <= kPairRingSlots : ring_slots == kPairRingSlots) &&
                    (fuse_mode == 0 || fuse_mode == 1),
                fn,
                ": invalid Q1 launch configuration");
    const int device = Q->device_id;
    HipDeviceGuard guard{device};
    AITER_CHECK(local_q1_supported(device, stream), fn, ": unsupported device, build or CU mask");
    const float scales[4] = {softmax_scale, q_scale, k_scale, v_scale};
    const PsShape shape   = ps_check(fn,
                                   Q,
                                   context_lens,
                                   kv_indptr,
                                   kv_indices,
                                   work_indptr,
                                   work_info,
                                   split_o,
                                   split_lse,
                                   reduce_indptr,
                                   reduce_partial_map,
                                   request_table,
                                   counters,
                                   out,
                                   sinks,
                                   status,
                                   1,
                                   heads,
                                   -1,
                                   ring_slots,
                                   0,
                                   fuse_mode,
                                   0,
                                   timeout_us,
                                   0,
                                   0,
                                   kPsMaxCluster,
                                   scales);
    AITER_CHECK(shape.workers == workers, fn, ": expected 256 workers");
    HmPsKernelArgs args{};
    ps_fill_args(args,
                 Q,
                 context_lens,
                 kv_indptr,
                 kv_indices,
                 work_indptr,
                 work_info,
                 split_o,
                 split_lse,
                 reduce_indptr,
                 reduce_partial_map,
                 request_table,
                 counters,
                 out,
                 sinks,
                 status,
                 1,
                 heads,
                 -1,
                 scales);
    ps_set_kv_and_gate(fn, args, Q, K, V, records, readers, gate, eps);
    args.base.ring_slots  = ring_slots;
    args.base.log2_splits = automatic ? workers : 0; // 0x74 bounds the auto reader's logical grid.
    args.mode             = fuse_mode;
    args.timeout          = timeout_us * 100;
    // Auto has two independent wave32 rings per TG, or one shared four-head ring.
    const int waves   = automatic ? pa_q1::kReadersPerWorker : 1;
    const int threads = waves * pa_q1::kWaveSize;
    const int grid    = readers / waves;
    const size_t lds  = kPairRingSlots * kPsTwoHeadSlotBytes * waves;
    auto* kernel      = load_hm_kernel("gfx1250", automatic ? "q1_auto" : "q1_paired");
    AITER_CHECK(resident_workgroups(kernel, threads, lds) >= grid, fn, ": insufficient residency");
    size_t size = sizeof(args);
    AiterAsmKernelArgs launch{&args, &size, grid, 1, 1, threads, 1, 1, stream};
    launch.cluster_x = kPsMaxCluster;
    launch.smem      = lds;
    kernel->launch_kernel(launch);
    return int(fuse_mode) | (kPsMaxCluster << 8);
}

// ---------------------------------------------------------------------------------------
// Sliding-window verify (objects swa_plain / swa_rs / swa_rv / swa_q4), no metadata.
// One workgroup per (request b, KV head h), or several with the row split (rs / rv: two, query rows 0-3
// and 4-7; q4: four, query rows 2r and 2r+1 for r = 0..3; no merge between them; workgroup id =
// r N + item). Each workgroup reads context_lens[b] / kv_indptr[b] and computes its window's
// 64-token chunks [max(0, len - q_len - window_left) / 64, ceil(len / 64)); its 8 waves stream
// contiguous sub-ranges into private LDS rings (no barrier in the loop) and one LDS merge writes the
// rows. Kernel arguments 0x00-0x5f are hardware-preloaded into SGPRs (the launch is an ordinary kernarg
// buffer); the epilogue fields sit after a 128-byte block.
// Objects: plain (512 VGPRs, 3-slot rings, B * Hkv workgroups), rs (row split, 2 * B * Hkv workgroups,
// one per CU), rv (row split, 256 VGPRs, 2-slot rings, two per CU), q4 (4 * B * Hkv workgroups, one
// per CU). Default (N = B * Hkv): 4 N <= CUs: q4; 2 N <= CUs: rs; N < CUs: rv; else plain (Hkv 4 on
// 256 CUs: B <= 16 q4, 17..32 rs, 33..63 rv, >= 64 plain).
// Every object gives the same output bitwise and repeated launches are bitwise stable; rows do not
// equal the persistent kernels' rows bitwise (the split between waves depends on the window).
// ---------------------------------------------------------------------------------------
namespace {

struct HmSwaKernelArgs
{
    void* output;               // 0x00 bf16 [B q_len, Hkv 8, 64]
    const void* query;          // 0x08 fp8 [B q_len, Hkv 8, 64]
    const void* kv;             // 0x10 KV page buffer (K base)
    const int32_t* context_lens; // 0x18
    const int32_t* kv_indptr;   // 0x20 first kv_indices entry of request b (256-token page units)
    const int32_t* kv_indices;  // 0x28
    uint32_t page_stride;       // 0x30 bytes per page (2 Hkv 16 KiB)
    uint32_t kv_heads;          // 0x34
    uint32_t q_len;             // 0x38
    int32_t window_left;        // 0x3c
    float scales[4];            // 0x40 softmax, q, k, v (0 = 1/8, 1, 1, 1)
    uint32_t v_offset;          // 0x50 V base - K base (Hkv 16 KiB)
    uint32_t query_stride;      // 0x54 bytes per query token row
    uint32_t output_stride;     // 0x58 bytes per output token row
    uint32_t batch;             // 0x5c
    const void* order;          // 0x60 unused (null)
    uint64_t reserved[3];       // 0x68
    const void* gate;           // 0x80 bf16 gate rows (nullable: no epilogue)
    uint32_t gate_stride;       // 0x88 bytes between gate rows
    float eps;                  // 0x8c RMSNorm epsilon
};
static_assert(sizeof(HmSwaKernelArgs) == 144, "pa_decode_bf16_hm_swa: HmSwaKernelArgs must be 144 B");
static_assert(offsetof(HmSwaKernelArgs, page_stride) == 0x30 && offsetof(HmSwaKernelArgs, scales) == 0x40 &&
                  offsetof(HmSwaKernelArgs, v_offset) == 0x50 && offsetof(HmSwaKernelArgs, batch) == 0x5c &&
                  offsetof(HmSwaKernelArgs, order) == 0x60 && offsetof(HmSwaKernelArgs, gate) == 0x80 &&
                  offsetof(HmSwaKernelArgs, gate_stride) == 0x88 && offsetof(HmSwaKernelArgs, eps) == 0x8c,
              "pa_decode_bf16_hm_swa: HmSwaKernelArgs offsets");

struct HmSwaObject
{
    const char* variant;
    uint32_t row_groups; // workgroups per (request, KV head): 1 plain, 2 rs / rv, 4 q4
    uint32_t slots;      // LDS ring slots per wave (8 KiB each)
};
constexpr HmSwaObject kHmSwaObjects[4] = {
    {"swa_plain", 1, 3}, {"swa_rs", 2, 3}, {"swa_rv", 2, 2}, {"swa_q4", 4, 3}};
constexpr uint32_t kSwaWaves = 8;

size_t swa_lds_bytes(uint32_t slots)
{
    return size_t(kSwaWaves) * std::max<size_t>(size_t(slots) * 8192, 64 * 272 + 256);
}

// The default object for `batch` requests on a device with `cus` CUs (rule above); the only copy
// of the rule (pa_decode_bf16_swa_kernel asks pa_decode_bf16_hm_swa_object).
int hm_swa_default_object(int64_t batch, int64_t kv_heads, int64_t cus)
{
    const int64_t n = batch * kv_heads;
    return 4 * n <= cus ? 3 : 2 * n <= cus ? 1 : n < cus ? 2 : 0;
}

int64_t device_cus(int device)
{
    constexpr int kCachedDevices = 64;
    static std::atomic<int> cache[kCachedDevices]{};
    const bool cacheable = device >= 0 && device < kCachedDevices;
    int cus = cacheable ? cache[device].load(std::memory_order_relaxed) : 0;
    if(cus == 0)
    {
        HIP_CALL(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device));
        if(cacheable)
            cache[device].store(cus, std::memory_order_relaxed);
    }
    return cus;
}

} // namespace

// The sliding-window object pa_decode_bf16_hm_swa_asm(object = -1) runs for `batch` requests:
// 0 plain, 1 rs, 2 rv, 3 q4. num_cu <= 0: the CU count of the current device.
AITER_CTYPES_DEFINE_ENTRYPOINT(pa_decode_bf16_hm_swa_object,
                               (int batch, int kv_heads, int num_cu, hipStream_t stream),
                               (batch, kv_heads, num_cu, stream))
{
    (void)stream;
    AITER_CHECK(batch >= 0 && (kv_heads == 2 || kv_heads == 4), "pa_decode_bf16_hm_swa_object: bad batch ",
                batch, " / kv_heads ", kv_heads);
    int device = 0;
    if(num_cu <= 0)
        HIP_CALL(hipGetDevice(&device));
    return hm_swa_default_object(batch, kv_heads, num_cu > 0 ? num_cu : device_cus(device));
}

// Sliding-window verify attention (+ the fused epilogue), one launch, no metadata. Returns the object used
// (0 plain, 1 rs, 2 rv, 3 q4).
//   context_lens : int32 [B] (B = Q rows / q_len): every request is computed (CUDA-graph padding requests need a
//                  length >= q_len and valid page-table entries, or length 0: no KV read, rows not meaningful).
//   kv_indptr    : int32 [>= B]: request b's pages at kv_indices[kv_indptr[b] ..] (256-token page units: the
//                  cumsum of ceil(len / 256), or b x row_stride of a block table); only the pages a window
//                  touches are read.
//   window_left  : 0 .. 2047 (2047: a 2048-token window incl. the query).
//   object       : -1 auto (rule above), 0 plain, 1 rs, 2 rv, 3 q4.
//   gate / eps   : the fused epilogue as in pa_decode_bf16_hm_asm (null gate: plain output).
AITER_CTYPES_DEFINE_ENTRYPOINT(
    pa_decode_bf16_hm_swa_asm,
    (aiter_tensor_t* Q,
     aiter_tensor_t* K,
     aiter_tensor_t* V,
     aiter_tensor_t* context_lens,
     aiter_tensor_t* kv_indptr,
     aiter_tensor_t* kv_indices,
     aiter_tensor_t* out,
     aiter_tensor_t* gate,
     int q_len,
     int kv_heads,
     int window_left,
     int object,
     float softmax_scale,
     float q_scale,
     float k_scale,
     float v_scale,
     float eps,
     hipStream_t stream),
    (Q, K, V, context_lens, kv_indptr, kv_indices, out, gate, q_len, kv_heads, window_left, object,
     softmax_scale, q_scale, k_scale, v_scale, eps, stream))
{
    constexpr const char* fn = "pa_decode_bf16_hm_swa_asm";
    AITER_CHECK(Q && K && V && out, fn, ": Q/K/V/out must be non-null");
    HipDeviceGuard device_guard{Q->device_id};
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict", fn,
                ": only supported on gfx1250, got ", arch_id);
    const int device = Q->device_id;
    AITER_CHECK(q_len == 8, fn, ": q_len must be 8 (speculative verify), got ", q_len);
    AITER_CHECK(kv_heads == 2 || kv_heads == 4, fn, ": kv_heads must be 2 or 4, got ", kv_heads);
    AITER_CHECK(window_left >= 0 && window_left <= 2047, fn, ": window_left must be in [0, 2047], got ",
                window_left);
    AITER_CHECK(object >= -1 && object <= 3, fn, ": object must be -1 (auto), 0, 1, 2 or 3, got ", object);
    const float scales[4] = {softmax_scale, q_scale, k_scale, v_scale};
    for(const float sc : scales)
        AITER_CHECK(std::isfinite(sc) && sc >= 0.0f, fn,
                    ": scales must be finite and > 0 (0 = default), got ", sc);
    AITER_CHECK(std::isfinite(eps) && eps >= 0.0f, fn, ": eps must be finite and >= 0, got ", eps);
    const int64_t heads = int64_t(kv_heads) * kGqa;
    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8 && Q->dim() == 3 && Q->is_contiguous() &&
                    Q->size(1) == heads && Q->size(2) == kHeadDim,
                fn, ": Q must be contiguous fp8 [batch * q_len, kv_heads * 8, 64]");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16 && out->dim() == 3 && out->is_contiguous() &&
                    out->device_id == device && out->size(0) == Q->size(0) && out->size(1) == heads &&
                    out->size(2) == kHeadDim,
                fn, ": out must be contiguous bf16 with Q's shape, on the device of Q");
    check_hm_kv(fn, K, V, kv_heads, device);
    check_dev_i32(context_lens, "context_lens", device, 1);
    const int64_t batch = context_lens->numel();
    AITER_CHECK(Q->size(0) == batch * q_len, fn, ": Q rows must be context_lens.numel() * q_len");
    check_dev_i32(kv_indptr, "kv_indptr", device, batch);
    check_dev_i32(kv_indices, "kv_indices", device, 1);
    const int64_t n   = batch * kv_heads;
    if(object < 0)
        object = hm_swa_default_object(batch, kv_heads, device_cus(device));
    const HmSwaObject& obj = kHmSwaObjects[object];
    const int64_t grid   = int64_t(obj.row_groups) * n;
    AITER_CHECK(grid <= INT32_MAX, fn, ": batch too large");

    HmSwaKernelArgs args{};
    args.output        = out->data_ptr();
    args.query         = Q->data_ptr();
    args.kv            = K->data_ptr();
    args.context_lens  = static_cast<const int32_t*>(context_lens->data_ptr());
    args.kv_indptr     = static_cast<const int32_t*>(kv_indptr->data_ptr());
    args.kv_indices    = static_cast<const int32_t*>(kv_indices->data_ptr());
    args.page_stride   = uint32_t(2 * kv_heads * kKvHeadBytes);
    args.kv_heads      = uint32_t(kv_heads);
    args.q_len         = uint32_t(q_len);
    args.window_left   = window_left;
    for(int i = 0; i < 4; ++i)
        args.scales[i] = scales[i];
    args.v_offset      = uint32_t(kv_heads * kKvHeadBytes);
    args.query_stride  = uint32_t(heads * kHeadDim);
    args.output_stride = 2 * args.query_stride;
    args.batch         = uint32_t(batch);
    args.gate_stride   = gate_stride_bytes(fn, gate, Q->size(0), heads, device);
    args.gate          = gate ? gate->data_ptr() : nullptr;
    args.eps           = eps;

    AiterAsmKernel* kernel = load_hm_kernel(arch_id, obj.variant);
    size_t arg_size        = sizeof(args);
    AiterAsmKernelArgs launch{&args, &arg_size, int(grid), 1, 1, int(32 * kSwaWaves), 1, 1, stream};
    launch.smem = (unsigned int)swa_lds_bytes(obj.slots);
    kernel->launch_kernel(launch);
    return object;
}
