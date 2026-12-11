// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// ASM FMHA forward (MXFP8, gfx1250).
//
// This is a **dedicated** integration path, intentionally kept separate from
// the bf16 `asm_fmha_fwd_with_sink` path and from the shared `fmha_v3` path.
// The MXFP8 kernel uses its own tightly-packed kernarg ABI which carries the
// q/k/v micro-scaling (e8m0) descale pointers and which is expected to diverge
// further from the MI350 / bf16 layouts.  Keeping a separate translation unit
// and KernelArgs struct here means future MXFP8 kernarg changes never disturb
// the other paths.
//
// Layout: q/k/v are passed in **bshd shape** ([batch, seq, head, dim]).  The
// kernel reads per-dim strides directly from the input tensors, so callers may
// pass non-contiguous bshd-shaped views backed by bhsd memory (the MXFP8
// kernel is validated for bhsd memory order: stride_head > stride_seq).  Only
// `tensor.stride(-1) == 1` (last-dim contiguous) is required.
//
// Memory-allocation policy: every tensor (q, k, v, out, lse, q/k/v_scale) is
// allocated by the Python caller.  This entry point performs only pointer +
// stride bookkeeping and kernel launch -- no GPU allocation, no torch dep.
//
// A second entry point, fmha_fwd_mxfp8_paged_asm (bottom of this file), runs
// the paged causal variant (head dim 64, 256-token KV pages, optional sliding
// window) whose kernarg ABI extends this one; see the comment there.
#include "aiter_tensor.h"
#include "aiter_ctypes_error.h"
#include "aiter_hip_common.h"   // HipDeviceGuard, AiterAsmKernel, ...
#include "asm_fmha_fwd_mxfp8_configs.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>

// Packed kernarg ABI (148 B = 0x94) -- matches the poc host
// (poc_kl/mi400/fmha_fwd_mxfp8/fmha_fwd_mxfp8.cpp :: FmhaFwdKernelArgsBase,
// branch features/yj/prefill).  This is the *new* tightly-packed layout: 8-byte
// pointers and 4-byte ints with no slot padding.  Byte offsets (in comments)
// are part of the kernel ABI emitted in the .co metadata -- do NOT reorder or
// repack.  Notable changes vs the old 560-B slot-padded layout: scale pointers
// moved to the middle (0x60-0x77), q_ts moved to 0x78, varlen QSeq/KSeq
// pointers removed.
#pragma pack(push, 1)
struct KernelArgs
{
    void*       ptr_O;          // 0x00  s_D_addr
    const void* ptr_Q;          // 0x08  s_Q_addr
    const void* ptr_K;          // 0x10  s_K_addr
    const void* ptr_V;          // 0x18  s_V_addr
    void*       ptr_LSE;        // 0x20  s_LSE_addr
    float       scalar;         // 0x28  s_scalar
    int         q_seq_len;      // 0x2C  s_Q_seq_len
    int         stride_q_seq;   // 0x30  s_Q_Seqs
    int         stride_q_head;  // 0x34  s_Q_Hs
    int         stride_q_batch; // 0x38  s_Q_BAs
    int         gqa;            // 0x3C  s_gqa
    int         stride_k_seq;   // 0x40  s_K_Seqs
    int         stride_k_head;  // 0x44  s_K_Hs
    int         stride_k_batch; // 0x48  s_K_BAs
    int         kv_seq_len;     // 0x4C  s_KV_seq_len
    int         q_head_num;     // 0x50  s_Q_head_num
    int         stride_v_seq;   // 0x54  s_V_Seqs
    int         stride_v_head;  // 0x58  s_V_Hs
    int         stride_v_batch; // 0x5C  s_V_BAs
    const void* ptr_QScale;     // 0x60  s_Q_scale_addr
    const void* ptr_KScale;     // 0x68  s_K_scale_addr
    const void* ptr_VScale;     // 0x70  s_V_scale_addr
    int         stride_q_tg;    // 0x78  s_Q_Ts
    int         opt;            // 0x7C  s_opt
    int         lse;            // 0x80  s_LSE
    int         stride_o_seq;   // 0x84  s_D_Seqs
    int         stride_o_head;  // 0x88  s_D_Hs
    int         stride_o_batch; // 0x8C  s_D_BAs
    int         stride_lse_head;// 0x90  s_LSE_Hs
};
#pragma pack(pop)
static_assert(sizeof(KernelArgs) == 0x94,
              "fmha_fwd_mxfp8_asm: KernelArgs must be 148B packed, "
              "matching the poc FmhaFwdKernelArgsBase ABI (features/yj/prefill)");

// ---- helpers ---------------------------------------------------------------

static std::string get_heuristic_kernel_fmha_fwd_mxfp8(const std::string& dtype,
                                                       int hdim_q,
                                                       int hdim_v,
                                                       int mask_flag,
                                                       const std::string& arch_id,
                                                       CFG* cfgs)
{
    for(const auto& el : *cfgs)
    {
        if(el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;
        if(cfg.dtype != dtype)
            continue;
        if(cfg.page_size != 0)
            continue;
        if(cfg.hdim_q != hdim_q)
            continue;
        if(cfg.hdim_v != hdim_v)
            continue;
        if(cfg.mask != mask_flag)
            continue;
        return el.first;
    }
    AITER_CHECK(false,
                "fmha_fwd_mxfp8_asm: no kernel for dtype=", dtype,
                " hdim_q=", hdim_q, " hdim_v=", hdim_v,
                " mask=", mask_flag, " arch=", arch_id);
    return "";
}

// ---- main entry ------------------------------------------------------------

AITER_CTYPES_ERROR_DEF

// C ABI: every tensor is caller-allocated.  No GPU memory is allocated here.
//
// q/k/v  : bshd shape ([batch, seq, head, dim]) fp8 (e4m3), last dim contiguous,
//          bhsd memory order (stride_head > stride_seq).
// out    : [batch, q_seq_len, q_head_num, v_head_dim] bf16, last dim contiguous.
// lse    : [batch, q_head_num, q_seq_len] fp32.  Always touched by the kernel
//          ABI, so a valid buffer must be provided even when return_lse=0.
// q/k/v_scale : 1-D micro-scaling (e8m0) descale buffers, laid out exactly as
//          the kernel expects (block_size=32 along the head_dim).  Passed
//          through verbatim as raw pointers.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    fmha_fwd_mxfp8_asm,
    (aiter_tensor_t* q,
     aiter_tensor_t* k,
     aiter_tensor_t* v,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* k_scale,
     aiter_tensor_t* v_scale,
     aiter_tensor_t* out,
     aiter_tensor_t* lse,
     float           softmax_scale,
     int             is_causal,
     int             return_lse,
     hipStream_t     stream),
    (q, k, v, q_scale, k_scale, v_scale, out, lse,
     softmax_scale, is_causal, return_lse, stream))
{
    // ---- null safety (validate before touching the device) ----------------
    AITER_CHECK(q && k && v && out && lse,
                "fmha_fwd_mxfp8_asm: q/k/v/out/lse must all be non-null");
    AITER_CHECK(q_scale && k_scale && v_scale,
                "fmha_fwd_mxfp8_asm: q_scale/k_scale/v_scale must all be non-null");

    HipDeviceGuard device_guard{q->device_id};

    // ---- arch + dtype validation ------------------------------------------
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK((arch_id == "gfx1250" || arch_id == "gfx1250-strict"),
                "fmha_fwd_mxfp8_asm: only supported on gfx1250, got ", arch_id);

    AITER_CHECK(q->dtype() == AITER_DTYPE_fp8 &&
                k->dtype() == AITER_DTYPE_fp8 &&
                v->dtype() == AITER_DTYPE_fp8,
                "fmha_fwd_mxfp8_asm: q/k/v must be fp8 (e4m3)");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16,
                "fmha_fwd_mxfp8_asm: out must be bf16");
    AITER_CHECK(lse->dtype() == AITER_DTYPE_fp32,
                "fmha_fwd_mxfp8_asm: lse must be fp32");
    AITER_CHECK(q_scale->dtype() == AITER_DTYPE_fp8_e8m0 &&
                k_scale->dtype() == AITER_DTYPE_fp8_e8m0 &&
                v_scale->dtype() == AITER_DTYPE_fp8_e8m0,
                "fmha_fwd_mxfp8_asm: q/k/v_scale must be fp8_e8m0 (float8_e8m0fnu)");

    // causal (mask=1) and non-causal (mask=0) are both registered in
    // fmha_fwd_mxfp8.csv; kernel selection below picks the matching .co by
    // mask_flag and the grid uses tg_div=2 for causal (double-Q).

    AITER_CHECK(q->dim() == 4 && k->dim() == 4 && v->dim() == 4,
                "fmha_fwd_mxfp8_asm: q/k/v must be 4-D tensors (bshd shape)");
    AITER_CHECK(q->stride(-1) == 1 && k->stride(-1) == 1 && v->stride(-1) == 1,
                "fmha_fwd_mxfp8_asm: q/k/v must have contiguous last dim");

    // ---- dimension extraction (bshd) --------------------------------------
    const int batch       = (int)q->size(0);
    const int q_seq_len   = (int)q->size(1);
    const int q_head_num  = (int)q->size(2);
    const int qk_head_dim = (int)q->size(3);

    const int kv_seq_len  = (int)k->size(1);
    const int kv_head_num = (int)k->size(2);
    const int v_head_dim  = (int)v->size(3);

    AITER_CHECK((int)k->size(0) == batch,       "fmha_fwd_mxfp8_asm: k batch mismatch");
    AITER_CHECK((int)v->size(0) == batch,       "fmha_fwd_mxfp8_asm: v batch mismatch");
    AITER_CHECK((int)k->size(3) == qk_head_dim, "fmha_fwd_mxfp8_asm: k head_dim mismatch");
    AITER_CHECK((int)v->size(1) == kv_seq_len,  "fmha_fwd_mxfp8_asm: v seq_len mismatch with k");
    AITER_CHECK((int)v->size(2) == kv_head_num, "fmha_fwd_mxfp8_asm: v head_num mismatch with k");
    AITER_CHECK(q_head_num % kv_head_num == 0,
                "fmha_fwd_mxfp8_asm: q_head_num must be a multiple of kv_head_num");
    AITER_CHECK(qk_head_dim == 64 || qk_head_dim == 128,
                "fmha_fwd_mxfp8_asm: only head_dim 64 or 128 supported, got ", qk_head_dim);
    AITER_CHECK(v_head_dim == qk_head_dim,
                "fmha_fwd_mxfp8_asm: v_head_dim must equal qk_head_dim");
    AITER_CHECK(kv_seq_len % 128 == 0,
                "fmha_fwd_mxfp8_asm: kv_seq_len must be a multiple of 128, got ", kv_seq_len);

    AITER_CHECK(out->dim() == 4 &&
                (int)out->size(0) == batch      && (int)out->size(1) == q_seq_len &&
                (int)out->size(2) == q_head_num && (int)out->size(3) == v_head_dim,
                "fmha_fwd_mxfp8_asm: out shape must be [batch, q_seq_len, q_head_num, v_head_dim]");
    AITER_CHECK(out->stride(-1) == 1,
                "fmha_fwd_mxfp8_asm: out must have contiguous last dim");

    AITER_CHECK(lse->dim() == 3 &&
                (int)lse->size(0) == batch &&
                (int)lse->size(1) == q_head_num &&
                (int)lse->size(2) == q_seq_len,
                "fmha_fwd_mxfp8_asm: lse shape must be [batch, q_head_num, q_seq_len]");

    const int gqa       = q_head_num / kv_head_num;
    const int mask_flag = is_causal ? 1 : 0;

    // ---- stride extraction (bytes), bshd dim layout -----------------------
    // bshd: dim0=b, dim1=s, dim2=h, dim3=d
    const int elem_size   = (int)q->element_size();    // 1 for fp8
    const int elem_size_o = (int)out->element_size();  // 2 for bf16

    const int stride_q_seq   = (int)q->stride(1) * elem_size;
    const int stride_q_head  = (int)q->stride(2) * elem_size;
    const int stride_q_batch = (int)q->stride(0) * elem_size;

    const int stride_k_seq   = (int)k->stride(1) * elem_size;
    const int stride_k_head  = (int)k->stride(2) * elem_size;
    const int stride_k_batch = (int)k->stride(0) * elem_size;

    const int stride_v_seq   = (int)v->stride(1) * elem_size;
    const int stride_v_head  = (int)v->stride(2) * elem_size;
    const int stride_v_batch = (int)v->stride(0) * elem_size;

    const int stride_o_seq   = (int)out->stride(1) * elem_size_o;
    const int stride_o_head  = (int)out->stride(2) * elem_size_o;
    const int stride_o_batch = (int)out->stride(0) * elem_size_o;

    // ts_qo (Q-tile size) for the MXFP8 kernels is 256 (poc sub_Q=256).
    const int sub_Q           = 256;
    const int stride_q_tg     = sub_Q * stride_q_seq;
    const int stride_lse_head = q_seq_len * (int)sizeof(float);

    // ---- kernel args ------------------------------------------------------
    KernelArgs args;
    memset(&args, 0, sizeof(args));
    args.ptr_O          = out->data_ptr();
    args.ptr_Q          = q->data_ptr();
    args.ptr_K          = k->data_ptr();
    args.ptr_V          = v->data_ptr();
    args.ptr_LSE        = lse->data_ptr();
    args.scalar         = softmax_scale;
    args.q_seq_len      = q_seq_len;
    args.stride_q_seq   = stride_q_seq;
    args.stride_q_head  = stride_q_head;
    args.stride_q_batch = stride_q_batch;
    args.gqa            = gqa;
    args.stride_k_seq   = stride_k_seq;
    args.stride_k_head  = stride_k_head;
    args.stride_k_batch = stride_k_batch;
    args.kv_seq_len     = kv_seq_len;
    args.q_head_num     = q_head_num;
    args.stride_v_seq   = stride_v_seq;
    args.stride_v_head  = stride_v_head;
    args.stride_v_batch = stride_v_batch;
    args.ptr_QScale     = q_scale->data_ptr();
    args.ptr_KScale     = k_scale->data_ptr();
    args.ptr_VScale     = v_scale->data_ptr();
    args.stride_q_tg    = stride_q_tg;
    args.opt            = 0;
    args.lse            = return_lse ? 1 : 0;
    args.stride_o_seq   = stride_o_seq;
    args.stride_o_head  = stride_o_head;
    args.stride_o_batch = stride_o_batch;
    args.stride_lse_head = stride_lse_head;

    size_t arg_size = sizeof(args);

    // ---- grid dims (mirror poc; no gdx/gdy swap) --------------------------
    const int num_wv        = 4;
    const int bdx           = (num_wv == 4) ? 128 : 256;
    const int ts_qo         = sub_Q;
    const int tg_div        = (mask_flag != 0) ? 2 : 1;
    const int q_tile_count  = (q_seq_len + ts_qo - 1) / ts_qo;
    const int gdx           = (q_tile_count + tg_div - 1) / tg_div;
    const int gdy           = q_head_num;
    const int gdz           = batch;

    // ---- kernel selection -------------------------------------------------
    const std::string dtype = "mxfp8bf16";
    CFG* cfg_map            = &cfg_fmha_fwd_mxfp8;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;

    const std::string kernel_key = get_heuristic_kernel_fmha_fwd_mxfp8(
        dtype, qk_head_dim, v_head_dim, mask_flag, arch_id, cfg_map);
    auto it = cfg_map->find(kernel_key);
    AITER_CHECK(it != cfg_map->end(),
                "fmha_fwd_mxfp8_asm: kernel not found in CFG: ", kernel_key);

    const char* name    = it->second.knl_name.c_str();
    const char* co_name = it->second.co_name.c_str();

    AiterAsmKernel* impl_ptr = &impl_ptr_map.get_or_create(
        name, [&]() { return AiterAsmKernel(name, co_name); });

    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             gdx,
                             gdy,
                             gdz,
                             bdx,
                             1,
                             1,
                             stream});
}

// ===========================================================================
// Paged causal forward: hdim 64, 256-token KV pages, optional sliding window.
//
// The paged kernels extend the dense ABI above with a per-tensor V descale, a
// page table and a window. Q/K/V are FP8 with per-tensor descales folded into
// `scalar` (q_scale * k_scale * softmax_scale) and `value_scale`; the e8m0
// scale pointers must point at a caller-provided buffer of 0x7f bytes (unit
// scales). K/V are page pools [physical_pages, kv_heads, 256, 64], contiguous,
// shared by all batch entries; page_table[b][p] is the physical page of
// tokens [256p, 256p + 256) of sequence b. Every sequence has the same
// seqlen_q; its KV length is seqlens_k[b] when that pointer is set, else
// base.kv_seq_len for all. Q holds the last seqlen_q positions of each
// sequence, and query i sees key j iff j <= i and, with window_size W > 0,
// j > i - W. base.kv_seq_len is always max_seqlen_k, an upper bound of every
// KV length: it sizes the per-batch stride of the K/V scale buffers. The
// kernels take any power-of-two kv_heads and gqa = q_heads / kv_heads (from
// the tensor-parallel splits 128/16 .. 8/1 of the 128/16-head model up).
// ===========================================================================
#pragma pack(push, 1)
struct KernelArgsPaged
{
    KernelArgs base;                 // 0x00 - 0x93, the dense layout
    float       value_scale;         // 0x94  per-tensor V descale applied to O
    const void* page_table;          // 0x98  int32 [batch, page_table_batch_stride / 4]
    int         page_table_batch_stride; // 0xA0  bytes
    int         window_size;         // 0xA4  0 = full causal
    const void* reserved_split_o;    // 0xA8  KV-split scratch, unused: must be nullptr
    const void* reserved_split_lse;  // 0xB0  KV-split scratch, unused: must be nullptr
    const int*  seqlens_k;           // 0xB8  int32 [batch] KV lengths, or nullptr = kv_seq_len
};
#pragma pack(pop)
static_assert(sizeof(KernelArgsPaged) == 0xC0, "paged kernarg ABI is 192 B");
static_assert(offsetof(KernelArgsPaged, value_scale) == 0x94, "value_scale ABI offset");
static_assert(offsetof(KernelArgsPaged, page_table) == 0x98, "page_table ABI offset");
static_assert(offsetof(KernelArgsPaged, page_table_batch_stride) == 0xA0,
              "page_table_batch_stride ABI offset");
static_assert(offsetof(KernelArgsPaged, window_size) == 0xA4, "window_size ABI offset");
static_assert(offsetof(KernelArgsPaged, reserved_split_o) == 0xA8,
              "reserved_split_o ABI offset");
static_assert(offsetof(KernelArgsPaged, reserved_split_lse) == 0xB0,
              "reserved_split_lse ABI offset");
static_assert(offsetof(KernelArgsPaged, seqlens_k) == 0xB8, "seqlens_k ABI offset");

namespace {

constexpr int64_t kPagedHeadDim = 64;
constexpr int64_t kPagedPageSize = 256;
constexpr int64_t kPagedKvScaleTile = 128;
constexpr int64_t kPagedMaxBatch = 65535;
// opt kernarg: bit 0 = one workgroup per Q tile (no causal-mirror pairing),
// bits [31:16] = S > 0 selects the persistent launch with grid.x = S.
constexpr int32_t kOptUnpaired = 1;
constexpr int32_t kOptPersistentShift = 16;

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what)
{
    AITER_CHECK(b == 0 || a <= std::numeric_limits<uint64_t>::max() / b,
                "fmha_fwd_mxfp8_paged_asm: integer overflow computing ", what);
    return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* what)
{
    AITER_CHECK(a <= std::numeric_limits<uint64_t>::max() - b,
                "fmha_fwd_mxfp8_paged_asm: integer overflow computing ", what);
    return a + b;
}

int32_t checked_i32(uint64_t value, const char* what)
{
    AITER_CHECK(value <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                "fmha_fwd_mxfp8_paged_asm: ", what, " exceeds int32 range");
    return static_cast<int32_t>(value);
}

uint64_t ceil_div_u64(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

void check_paged_tensor(const aiter_tensor_t* tensor, int device_id, const char* name)
{
    AITER_CHECK(tensor != nullptr && tensor->data_ptr() != nullptr,
                "fmha_fwd_mxfp8_paged_asm: ", name, " must be non-null");
    AITER_CHECK(tensor->is_gpu() && tensor->device_id == device_id,
                "fmha_fwd_mxfp8_paged_asm: ", name, " must be on the same GPU as q");
}

std::string get_heuristic_kernel_fmha_fwd_mxfp8_paged(int tile_q,
                                                      const std::string& arch_id,
                                                      CFG* cfgs)
{
    for(const auto& el : *cfgs)
    {
        if(el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;
        if(cfg.dtype == "fp8bf16" && cfg.hdim_q == kPagedHeadDim &&
           cfg.hdim_v == kPagedHeadDim && cfg.mask == 1 &&
           cfg.page_size == kPagedPageSize && cfg.tile_q == tile_q)
            return el.first;
    }
    AITER_CHECK(false,
                "fmha_fwd_mxfp8_paged_asm: no paged kernel for tile_q=", tile_q,
                " arch=", arch_id);
    return "";
}

} // namespace

// q           : [batch, seqlen_q, q_heads, 64] fp8, bshd view of contiguous bhsd memory.
// k, v        : [physical_pages, kv_heads, 256, 64] fp8, contiguous; kv_heads and
//               q_heads / kv_heads are powers of two.
// block_table : [batch, >= ceil(max_seqlen_k / 256)] int32, contiguous; every
//               referenced page id must be in [0, physical_pages) (not checked).
// seqlens_k   : optional [batch] int32, contiguous: the KV length of each
//               sequence, in [seqlen_q, max_seqlen_k] (device values, not
//               checked). Null: every sequence has max_seqlen_k keys.
// unit_scales : 1-D uint8 filled with 0x7f, at least the size checked below.
// out         : [batch, seqlen_q, q_heads, 64] bf16, same strides as q.
// lse         : [batch, 128, seqlen_q] fp32 (natural log), contiguous.
// max_seqlen_k: the KV length of every sequence, or an upper bound of
//               seqlens_k.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    fmha_fwd_mxfp8_paged_asm,
    (aiter_tensor_t* q,
     aiter_tensor_t* k,
     aiter_tensor_t* v,
     aiter_tensor_t* block_table,
     aiter_tensor_t* seqlens_k,
     aiter_tensor_t* unit_scales,
     aiter_tensor_t* out,
     aiter_tensor_t* lse,
     int64_t         max_seqlen_k,
     float           scalar,
     float           value_scale,
     int64_t         window_size,
     hipStream_t     stream),
    (q, k, v, block_table, seqlens_k, unit_scales, out, lse,
     max_seqlen_k, scalar, value_scale, window_size, stream))
{
    AITER_CHECK(q != nullptr && q->device_id >= 0,
                "fmha_fwd_mxfp8_paged_asm: q must be a GPU tensor");
    const int device_id = q->device_id;
    check_paged_tensor(q, device_id, "q");
    check_paged_tensor(k, device_id, "k");
    check_paged_tensor(v, device_id, "v");
    check_paged_tensor(block_table, device_id, "block_table");
    if(seqlens_k != nullptr)
        check_paged_tensor(seqlens_k, device_id, "seqlens_k");
    check_paged_tensor(unit_scales, device_id, "unit_scales");
    check_paged_tensor(out, device_id, "out");
    check_paged_tensor(lse, device_id, "lse");
    AITER_CHECK(max_seqlen_k > 0 &&
                max_seqlen_k <= std::numeric_limits<int32_t>::max() - (kPagedKvScaleTile - 1),
                "fmha_fwd_mxfp8_paged_asm: max_seqlen_k must be in [1, INT32_MAX - 127]");
    AITER_CHECK(window_size >= 0 && window_size <= std::numeric_limits<int32_t>::max(),
                "fmha_fwd_mxfp8_paged_asm: window_size must be 0 (full causal) or a "
                "positive int32 window");
    AITER_CHECK(std::isfinite(scalar) && scalar > 0.0f,
                "fmha_fwd_mxfp8_paged_asm: q_scale * k_scale * softmax_scale must be "
                "finite and positive");
    AITER_CHECK(std::isfinite(value_scale) && value_scale > 0.0f,
                "fmha_fwd_mxfp8_paged_asm: v_scale must be finite and positive");

    HipDeviceGuard device_guard{device_id};
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK(arch_id == "gfx1250" || arch_id == "gfx1250-strict",
                "fmha_fwd_mxfp8_paged_asm: only supported on gfx1250, got ", arch_id);

    AITER_CHECK(q->dtype() == AITER_DTYPE_fp8 && k->dtype() == AITER_DTYPE_fp8 &&
                    v->dtype() == AITER_DTYPE_fp8,
                "fmha_fwd_mxfp8_paged_asm: q/k/v must be fp8 (e4m3)");
    AITER_CHECK(block_table->dtype() == AITER_DTYPE_i32,
                "fmha_fwd_mxfp8_paged_asm: block_table must be int32");
    AITER_CHECK(unit_scales->dtype() == AITER_DTYPE_u8,
                "fmha_fwd_mxfp8_paged_asm: unit_scales must be uint8");
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16,
                "fmha_fwd_mxfp8_paged_asm: out must be bf16");
    AITER_CHECK(lse->dtype() == AITER_DTYPE_fp32,
                "fmha_fwd_mxfp8_paged_asm: lse must be fp32");
    AITER_CHECK(q->dim() == 4 && out->dim() == 4 && k->dim() == 4 && v->dim() == 4 &&
                    block_table->dim() == 2 && unit_scales->dim() == 1 && lse->dim() == 3,
                "fmha_fwd_mxfp8_paged_asm: tensor ranks do not match the required layouts");

    const int64_t batch   = q->size(0);
    const int64_t q_len   = q->size(1);
    const int64_t q_heads = q->size(2);
    const int64_t kv_heads = k->size(1);
    // The kernels derive kv_heads = q_heads >> log2(gqa) and the page byte
    // stride kv_heads * 256 * 64 with shifts, so both must be powers of two.
    auto is_pow2 = [](int64_t x) { return x > 0 && (x & (x - 1)) == 0; };
    AITER_CHECK(is_pow2(kv_heads) && q_heads % kv_heads == 0 && is_pow2(q_heads / kv_heads) &&
                    q_heads <= 65535,
                "fmha_fwd_mxfp8_paged_asm: kv heads and q_heads / kv_heads must be powers "
                "of two (q_heads <= 65535)");
    AITER_CHECK(batch > 0 && batch <= kPagedMaxBatch && q_len > 0 && q_len <= max_seqlen_k &&
                    q->size(3) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: q must be [batch, seqlen_q, q_heads, 64] with "
                "1 <= batch <= 65535 and 0 < seqlen_q <= max_seqlen_k");
    AITER_CHECK(seqlens_k == nullptr ||
                    (seqlens_k->dtype() == AITER_DTYPE_i32 && seqlens_k->dim() == 1 &&
                     seqlens_k->size(0) == batch && seqlens_k->is_contiguous()),
                "fmha_fwd_mxfp8_paged_asm: seqlens_k must be a contiguous int32 [batch]");
    const int64_t physical_pages = k->size(0);
    AITER_CHECK(physical_pages > 0 && physical_pages <= std::numeric_limits<int32_t>::max() &&
                    k->size(1) == kv_heads && k->size(2) == kPagedPageSize &&
                    k->size(3) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: k must be [physical_pages, kv_heads, 256, 64]");
    AITER_CHECK(v->size(0) == physical_pages && v->size(1) == kv_heads &&
                    v->size(2) == kPagedPageSize && v->size(3) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: v must match k's shape");
    AITER_CHECK(out->size(0) == batch && out->size(1) == q_len && out->size(2) == q_heads &&
                    out->size(3) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: out must be [batch, seqlen_q, q_heads, 64]");
    AITER_CHECK(lse->size(0) == batch && lse->size(1) == q_heads && lse->size(2) == q_len,
                "fmha_fwd_mxfp8_paged_asm: lse must be [batch, q_heads, seqlen_q]");

    // Q/O: bshd views of contiguous bhsd memory. The batch stride of a single
    // sequence (and the page stride of a one-page pool) is never used, so it
    // is not checked: torch reports such slices as contiguous.
    const uint64_t q_seq_stride   = kPagedHeadDim;
    const uint64_t q_head_stride  = checked_mul_u64(q_len, kPagedHeadDim, "q head stride");
    const uint64_t q_batch_stride = checked_mul_u64(q_heads, q_head_stride, "q batch stride");
    AITER_CHECK((batch == 1 || q->stride(0) == static_cast<int64_t>(q_batch_stride)) &&
                    q->stride(1) == static_cast<int64_t>(q_seq_stride) &&
                    q->stride(2) == static_cast<int64_t>(q_head_stride) && q->stride(3) == 1,
                "fmha_fwd_mxfp8_paged_asm: q must be a bshd view of contiguous bhsd memory");
    AITER_CHECK((batch == 1 || out->stride(0) == q->stride(0)) &&
                    out->stride(1) == q->stride(1) && out->stride(2) == q->stride(2) &&
                    out->stride(3) == 1,
                "fmha_fwd_mxfp8_paged_asm: out must have q's strides");
    constexpr int64_t kKvHeadStride = kPagedPageSize * kPagedHeadDim;
    const int64_t kv_page_stride    = kv_heads * kKvHeadStride;
    AITER_CHECK(k->is_contiguous() && v->is_contiguous() &&
                    (physical_pages == 1 ||
                     (k->stride(0) == kv_page_stride && v->stride(0) == kv_page_stride)) &&
                    k->stride(1) == kKvHeadStride && k->stride(2) == kPagedHeadDim &&
                    v->stride(1) == kKvHeadStride && v->stride(2) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: k/v must be contiguous");
    const int64_t pages_per_seq = 1 + (max_seqlen_k - 1) / kPagedPageSize;
    AITER_CHECK(block_table->size(0) == batch && block_table->size(1) >= pages_per_seq &&
                    block_table->is_contiguous(),
                "fmha_fwd_mxfp8_paged_asm: block_table must be contiguous "
                "[batch, >= ceil(max_seqlen_k / 256)]");
    AITER_CHECK(lse->is_contiguous() && unit_scales->is_contiguous(),
                "fmha_fwd_mxfp8_paged_asm: lse and unit_scales must be contiguous");

    // The e8m0 scale buffers are indexed per batch: Q by
    // [batch, q_heads, align_up(seqlen_q, 256), 2] and K/V by
    // [batch, kv_heads, align_up(max_seqlen_k, 128), 2]; 4096 bytes cover the
    // over-read of the last tile. 256-row sizing also covers 128-row tiles.
    const uint64_t batch_u   = static_cast<uint64_t>(batch);
    const uint64_t t256      = ceil_div_u64(q_len, 256);
    const uint64_t t128      = ceil_div_u64(q_len, 128);
    const uint64_t q_scale_bytes = checked_mul_u64(
        checked_mul_u64(batch_u, q_heads, "q scale size"), t256 * 256 * 2, "q scale size");
    const uint64_t kv_scale_bytes = checked_mul_u64(
        checked_mul_u64(batch_u, kv_heads, "kv scale size"),
        ceil_div_u64(max_seqlen_k, kPagedKvScaleTile) * kPagedKvScaleTile * 2,
        "kv scale size");
    const uint64_t scale_bytes = checked_add_u64(
        q_scale_bytes > kv_scale_bytes ? q_scale_bytes : kv_scale_bytes, 4096, "scale size");
    AITER_CHECK(scale_bytes <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
                "fmha_fwd_mxfp8_paged_asm: sequence lengths exceed the kernel's int32 "
                "scale address range");
    AITER_CHECK(static_cast<uint64_t>(unit_scales->numel()) >= scale_bytes,
                "fmha_fwd_mxfp8_paged_asm: unit_scales needs at least ", scale_bytes, " bytes");

    const uint64_t out_head_stride  = q_head_stride * sizeof(uint16_t);
    const uint64_t out_batch_stride = q_batch_stride * sizeof(uint16_t);
    const uint64_t lse_head_stride  = static_cast<uint64_t>(q_len) * sizeof(float);
    const uint64_t pt_batch_stride  =
        static_cast<uint64_t>(block_table->size(1)) * sizeof(int32_t);
    // The kernel forms batch offsets with 32-bit scalar multiplies.
    checked_i32(checked_mul_u64(batch_u, q_batch_stride, "q extent"), "q extent");
    checked_i32(checked_mul_u64(batch_u, out_batch_stride, "out extent"), "out extent");
    checked_i32(checked_mul_u64(batch_u, q_heads * lse_head_stride, "lse extent"), "lse extent");
    checked_i32(checked_mul_u64(batch_u, pt_batch_stride, "block_table extent"),
                "block_table extent");

    // Launch. One workgroup (256 KiB LDS) fits per CU and every Q tile needs
    // q_heads * batch workgroups. 128-row tiles run in about 0.65-0.8x the time
    // of 256-row tiles, so they are used when they need no more workgroup
    // rounds. Otherwise several 256-row tiles use the persistent launch: S
    // workgroups per (head, batch) loop over the tiles, heaviest first, with S
    // chosen so that S * q_heads * batch is a multiple of the CU count.
    // With per-batch KV lengths the host cannot see the lengths (no device
    // sync) and that static schedule is up to ~40% slower when they are
    // unbalanced, so those calls let the hardware balance the work: one
    // workgroup per tile, or per causal-mirror tile pair when the tile count is
    // even and the pairs still fill at least three workgroup rounds (measured
    // worst case ~9% above the best of the three launches).
    const uint64_t cus   = get_num_cu_func();
    const uint64_t pairs = checked_mul_u64(q_heads, batch_u, "workgroups");
    auto rounds          = [&](uint64_t tiles) { return ceil_div_u64(tiles * pairs, cus); };
    const bool small_tiles = rounds(t128) == rounds(t256);
    const int tile_q       = small_tiles ? 128 : 256;
    const uint64_t tiles   = small_tiles ? t128 : t256;
    uint64_t gdx           = tiles;
    int32_t opt            = kOptUnpaired;
    if(!small_tiles && tiles >= 2)
    {
        if(seqlens_k != nullptr)
        {
            if(tiles % 2 == 0 && checked_mul_u64(tiles / 2, pairs, "workgroups") >= 3 * cus)
            {
                gdx = tiles / 2;
                opt = 0; // paired: tile x and its causal mirror tiles - 1 - x
            }
        }
        else
        {
            const uint64_t lcm = std::lcm(pairs, cus);
            gdx = std::min<uint64_t>(tiles, lcm / pairs);
            opt |= static_cast<int32_t>(gdx << kOptPersistentShift);
        }
    }

    KernelArgsPaged args;
    memset(&args, 0, sizeof(args));
    KernelArgs& a      = args.base;
    a.ptr_O            = out->data_ptr();
    a.ptr_Q            = q->data_ptr();
    a.ptr_K            = k->data_ptr();
    a.ptr_V            = v->data_ptr();
    a.ptr_LSE          = lse->data_ptr();
    a.scalar           = scalar;
    a.q_seq_len        = checked_i32(q_len, "seqlen_q");
    a.stride_q_seq     = static_cast<int>(q_seq_stride);
    a.stride_q_head    = checked_i32(q_head_stride, "q head stride");
    a.stride_q_batch   = checked_i32(q_batch_stride, "q batch stride");
    a.gqa              = checked_i32(q_heads / kv_heads, "gqa");
    a.stride_k_seq     = static_cast<int>(kPagedHeadDim);
    a.stride_k_head    = static_cast<int>(kKvHeadStride);
    a.stride_k_batch   = 0; // all sequences share one page pool
    a.kv_seq_len       = checked_i32(max_seqlen_k, "max_seqlen_k");
    a.q_head_num       = checked_i32(q_heads, "q_heads");
    a.stride_v_seq     = static_cast<int>(kPagedHeadDim);
    a.stride_v_head    = static_cast<int>(kKvHeadStride);
    a.stride_v_batch   = 0;
    a.ptr_QScale       = unit_scales->data_ptr();
    a.ptr_KScale       = unit_scales->data_ptr();
    a.ptr_VScale       = unit_scales->data_ptr();
    a.stride_q_tg      = checked_i32(tile_q * q_seq_stride, "q tile stride");
    a.opt              = opt;
    a.lse              = 1;
    a.stride_o_seq     = static_cast<int>(q_seq_stride * sizeof(uint16_t));
    a.stride_o_head    = checked_i32(out_head_stride, "out head stride");
    a.stride_o_batch   = checked_i32(out_batch_stride, "out batch stride");
    a.stride_lse_head  = checked_i32(lse_head_stride, "lse head stride");
    args.value_scale   = value_scale;
    args.page_table    = block_table->data_ptr();
    args.page_table_batch_stride = checked_i32(pt_batch_stride, "block_table batch stride");
    args.window_size   = static_cast<int>(window_size);
    args.reserved_split_o   = nullptr;
    args.reserved_split_lse = nullptr;
    args.seqlens_k     = seqlens_k ? static_cast<const int*>(seqlens_k->data_ptr()) : nullptr;

    CFG* cfg_map = &cfg_fmha_fwd_mxfp8;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    const std::string kernel_key =
        get_heuristic_kernel_fmha_fwd_mxfp8_paged(tile_q, arch_id, cfg_map);
    const auto& cfg     = cfg_map->at(kernel_key);
    const char* name    = cfg.knl_name.c_str();
    const char* co_name = cfg.co_name.c_str();
    AiterAsmKernel* impl_ptr =
        &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });

    size_t arg_size = sizeof(args);
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             checked_i32(gdx, "grid.x"),
                             static_cast<int>(q_heads),
                             static_cast<int>(batch),
                             128,
                             1,
                             1,
                             stream});
}
