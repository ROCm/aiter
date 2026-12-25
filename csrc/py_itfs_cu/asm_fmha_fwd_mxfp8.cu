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
// Layout (dense entry `fmha_fwd_mxfp8_asm`): q/k/v are passed in **bshd shape**
// ([batch, seq, head, dim]).  The kernel reads per-dim strides directly from the
// input tensors, so callers may pass non-contiguous bshd-shaped views backed by
// bhsd memory (the MXFP8 kernel is validated for bhsd memory order: stride_head >
// stride_seq).  Only `tensor.stride(-1) == 1` (last-dim contiguous) is required.
//
// Memory-allocation policy: every tensor (q, k, v, out, lse, q/k/v_scale) is
// allocated by the Python caller.  This entry point performs only pointer +
// stride bookkeeping and kernel launch -- no GPU allocation, no torch dep.
//
// The second entry, `fmha_fwd_mxfp8_paged_asm` (paged KV, below), has its own
// contract: K/V are the two views of one head_major KV cache, every stride is
// checked, the E8M0 scale pointers are null (per-tensor float descales), and the
// caller supplies the split-KV workspaces; see its parameter list.
// Keep both entries in one translation unit so the generated kernel table
// and the 148-byte KernelArgs prefix have a single definition for both ABIs.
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
// Paged causal forward: hdim 64, 256-token KV pages of the head_major KV cache
// shared with pa_decode_bf16, optional sliding window, per-sequence KV lengths
// and optionally per-sequence Q lengths (cu_seqlens_q).
// The kernarg extends the dense one above. Per-tensor descales are folded into
// `scalar` (q * k * softmax) and `value_scale`; the paged objects read no E8M0
// scale buffer, so the three scale pointers are null. base.kv_seq_len is
// max_seqlen_k and base.q_seq_len is the Q length (varlen: grid extent;
// the kernel reads the actual length from cu_seqlens_q before masking).
// ===========================================================================
#pragma pack(push, 1)
struct KernelArgsPaged
{
    KernelArgs base;                 // 0x00 - 0x93, the dense layout
    float       value_scale;         // 0x94  per-tensor V descale applied to O
    const void* page_table;          // 0x98  int32 [batch, page_table_batch_stride / 4]
    int         page_table_batch_stride; // 0xA0  bytes
    int         window_size;         // 0xA4  0 = full causal
    const void* split_o;             // 0xA8  KV-split O partials (SK object), else nullptr
    const void* split_lse;           // 0xB0  KV-split counters + LSE partials (SK object), else nullptr
    const int*  seqlens_k;           // 0xB8  int32 [batch] KV lengths, or nullptr = kv_seq_len
    const int*  cu_seqlens_q;        // 0xC0  int32 [batch + 1], read iff opt bit 2 is set
    const int*  batch_order;         // 0xC8  int32 [batch] dispatch order, or nullptr = identity
};
#pragma pack(pop)
static_assert(sizeof(KernelArgsPaged) == 0xD0, "paged kernarg ABI is 208 B");
static_assert(offsetof(KernelArgsPaged, value_scale) == 0x94, "value_scale ABI offset");
static_assert(offsetof(KernelArgsPaged, page_table) == 0x98, "page_table ABI offset");
static_assert(offsetof(KernelArgsPaged, page_table_batch_stride) == 0xA0,
              "page_table_batch_stride ABI offset");
static_assert(offsetof(KernelArgsPaged, window_size) == 0xA4, "window_size ABI offset");
static_assert(offsetof(KernelArgsPaged, split_o) == 0xA8, "split_o ABI offset");
static_assert(offsetof(KernelArgsPaged, split_lse) == 0xB0, "split_lse ABI offset");
static_assert(offsetof(KernelArgsPaged, seqlens_k) == 0xB8, "seqlens_k ABI offset");
static_assert(offsetof(KernelArgsPaged, cu_seqlens_q) == 0xC0, "cu_seqlens_q ABI offset");
static_assert(offsetof(KernelArgsPaged, batch_order) == 0xC8, "batch_order ABI offset");

namespace {

constexpr int64_t kPagedHeadDim = 64;
constexpr int64_t kPagedPageSize = 256;
constexpr int64_t kPagedMaxBatch = 65535;
constexpr int64_t kKvHeadBytes = kPagedPageSize * kPagedHeadDim; // one (page, KV head) of K or V
// opt kernarg: bit 0 = one workgroup per Q tile (no causal-mirror pairing);
// bit 2 = varlen Q (cu_seqlens_q); bits [31:16] = S > 0: static multi-pass
// launch, workgroup x runs Q tiles x, x + S, ... The split-KV object instead
// splits the U KV units (2 blocks each, from the window start) of every
// (head, batch) over min(S, U) of its S workgroups; the others exit, and the
// scratch-slot layout keeps the launch S. The packed mid64 object instead
// takes its first 64-row Q tile in bits [31:16] and never splits KV. Bit 8
// tells mid64 to cover the suffix rather than exclude a mirrored suffix.
constexpr int32_t kOptUnpaired = 1;
constexpr int32_t kOptVarlenQ = 4;
constexpr int32_t kOptMultiPassShift = 16;
constexpr int32_t kOptFirstTileShift = 16;
constexpr int32_t kOptSuffix = 1 << 8;
constexpr int32_t kMiddleTileQ = 64;
// Split-KV workspace: per (head, batch) and slot, a 32 KiB bf16 O partial (0xA8)
// and a 1 KiB LSE partial (0xB0) after a fixed 256 KiB region of arrival
// counters, one 128 B line per Q tile for up to 2048 (head, batch, tile)s. When
// to split is decided by the caller (fmha_fwd_mxfp8_paged_split_kv in
// aiter/ops/mha.py); this entry only checks that the object can run that S.
constexpr uint64_t kSplitOSlotBytes   = 32768;
constexpr uint64_t kSplitLseSlotBytes = 1024;
constexpr uint64_t kSplitCounterBytes = 262144;
constexpr uint64_t kSplitMaxTiles     = 2048;
constexpr uint64_t kSplitMaxS         = 16;

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* what)
{
    AITER_CHECK(b == 0 || a <= std::numeric_limits<uint64_t>::max() / b,
                "fmha_fwd_mxfp8_paged_asm: integer overflow computing ", what);
    return a * b;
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

// The paged kernel for a Q tile size, split-KV or not; empty if none is registered.
std::string find_kernel_fmha_fwd_mxfp8_paged(int tile_q,
                                             int kv_split,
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
           cfg.page_size == kPagedPageSize && cfg.tile_q == tile_q &&
           cfg.kv_split == kv_split)
            return el.first;
    }
    return "";
}

} // namespace

// q            : uniform Q: [batch, seqlen_q, q_heads, 64] fp8, bshd view of contiguous bhsd
//                memory; varlen Q (cu_seqlens_q set): [total_q, q_heads, 64], contiguous.
// k, v         : the views kv_cache[:, 0] / kv_cache[:, 1] ([physical_pages, kv_heads,
//                16384]) of the head_major fp8 KV cache [physical_pages, 2, kv_heads,
//                16384] that pa_decode_bf16 reads (byte order: pa_decode_bf16_kv_offsets);
//                kv_heads and q_heads / kv_heads are powers of two.
// block_table  : [batch, >= ceil(max_seqlen_k / 256)] int32; page ids are not checked.
// seqlens_k    : optional [batch] int32 KV lengths in [seqlen_q of the sequence,
//                max_seqlen_k] (not checked); null: every sequence has max_seqlen_k keys.
// cu_seqlens_q : optional [batch + 1] int32 Q token offsets; sequence b owns Q/O rows
//                cu[b] .. cu[b + 1] - 1 (q_b <= max_seqlen_q, q_b <= its KV length; not
//                checked) at the tail of its KV.
// batch_order  : optional [batch] int32 permutation (not checked); sequences are
//                dispatched in this order (heaviest first balances varlen batches).
// split_o_ws,  : split-KV workspace (KV O partials / counters + LSE partials; the
// split_lse_ws   first 256 KiB of split_lse_ws zero before the first use, every launch
//                leaves them zero), required iff split_kv > 0. One workspace per stream;
//                split-KV launches sharing one must not run concurrently.
// out          : like q in bf16 (uniform: same strides as q; varlen: contiguous).
// lse          : uniform: [batch, q_heads, seqlen_q]; varlen: [q_heads, total_q]; fp32
//                (natural log), contiguous.
// split_kv     : S > 0 launches the split-KV object with S workgroups per (head, batch)
//                (uniform Q, 2 <= S <= 16, fewer 256-row Q tiles than S, at most 2048
//                (head, batch, tile)s, workspace large enough; refused otherwise); a
//                (head, batch) with U < S KV units uses min(S, U) of them. 0 never
//                splits.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    fmha_fwd_mxfp8_paged_asm,
    (aiter_tensor_t* q,
     aiter_tensor_t* k,
     aiter_tensor_t* v,
     aiter_tensor_t* block_table,
     aiter_tensor_t* seqlens_k,
     aiter_tensor_t* cu_seqlens_q,
     aiter_tensor_t* batch_order,
     aiter_tensor_t* split_o_ws,
     aiter_tensor_t* split_lse_ws,
     aiter_tensor_t* out,
     aiter_tensor_t* lse,
     int64_t         max_seqlen_k,
     int64_t         max_seqlen_q,
     float           scalar,
     float           value_scale,
     int64_t         window_size,
     int64_t         split_kv,
     hipStream_t     stream),
    (q, k, v, block_table, seqlens_k, cu_seqlens_q, batch_order, split_o_ws, split_lse_ws,
     out, lse, max_seqlen_k, max_seqlen_q, scalar, value_scale, window_size, split_kv,
     stream))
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
    if(cu_seqlens_q != nullptr)
        check_paged_tensor(cu_seqlens_q, device_id, "cu_seqlens_q");
    if(batch_order != nullptr)
        check_paged_tensor(batch_order, device_id, "batch_order");
    for(const aiter_tensor_t* t : {split_o_ws, split_lse_ws})
        if(t != nullptr)
        {
            check_paged_tensor(t, device_id, "split-KV workspace");
            AITER_CHECK(t->dtype() == AITER_DTYPE_u8 && t->dim() == 1 && t->is_contiguous(),
                        "fmha_fwd_mxfp8_paged_asm: the split-KV workspaces must be "
                        "contiguous 1-D uint8");
        }
    check_paged_tensor(out, device_id, "out");
    check_paged_tensor(lse, device_id, "lse");
    AITER_CHECK(max_seqlen_k > 0 &&
                max_seqlen_k <= std::numeric_limits<int32_t>::max() - (kPagedPageSize - 1),
                "fmha_fwd_mxfp8_paged_asm: max_seqlen_k must be in [1, INT32_MAX - 255]");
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
    AITER_CHECK(out->dtype() == AITER_DTYPE_bf16,
                "fmha_fwd_mxfp8_paged_asm: out must be bf16");
    AITER_CHECK(lse->dtype() == AITER_DTYPE_fp32,
                "fmha_fwd_mxfp8_paged_asm: lse must be fp32");

    const bool varlen_q = cu_seqlens_q != nullptr;
    const int qd        = varlen_q ? 3 : 4; // rank of q and out
    AITER_CHECK(q->dim() == qd && out->dim() == qd && k->dim() == 3 && v->dim() == 3 &&
                    block_table->dim() == 2 && lse->dim() == qd - 1,
                "fmha_fwd_mxfp8_paged_asm: tensor ranks do not match the required layouts");

    const int64_t batch    = block_table->size(0);
    const int64_t total_q  = varlen_q ? q->size(0) : 0;
    const int64_t q_heads  = q->size(qd - 2);
    // Uniform: the Q length; varlen: an upper bound of every sequence's Q length.
    const int64_t q_len    = varlen_q ? max_seqlen_q : q->size(1);
    const int64_t kv_heads = k->size(1);
    // The kernels derive kv_heads and the page stride with shifts.
    auto is_pow2 = [](int64_t x) { return x > 0 && (x & (x - 1)) == 0; };
    AITER_CHECK(is_pow2(kv_heads) && q_heads % kv_heads == 0 && is_pow2(q_heads / kv_heads) &&
                    q_heads <= 65535,
                "fmha_fwd_mxfp8_paged_asm: kv heads and q_heads / kv_heads must be powers "
                "of two (q_heads <= 65535)");
    AITER_CHECK(batch > 0 && batch <= kPagedMaxBatch && q_len > 0 && q_len <= max_seqlen_k &&
                    q->size(qd - 1) == kPagedHeadDim,
                "fmha_fwd_mxfp8_paged_asm: need 1 <= batch <= 65535, head dim 64 and "
                "0 < seqlen_q (varlen: max_seqlen_q) <= max_seqlen_k");
    AITER_CHECK(varlen_q || q->size(0) == batch,
                "fmha_fwd_mxfp8_paged_asm: q and block_table disagree on the batch size");
    auto check_i32_vector = [&](const aiter_tensor_t* t, int64_t n, const char* what) {
        AITER_CHECK(t == nullptr || (t->dtype() == AITER_DTYPE_i32 && t->dim() == 1 &&
                                     t->size(0) == n && t->is_contiguous()),
                    "fmha_fwd_mxfp8_paged_asm: ", what, " must be a contiguous int32 [", n,
                    "]");
    };
    check_i32_vector(seqlens_k, batch, "seqlens_k");
    check_i32_vector(cu_seqlens_q, batch + 1, "cu_seqlens_q");
    check_i32_vector(batch_order, batch, "batch_order");
    // K/V: one head_major cache (as in check_hm_kv of asm_pa_decode_bf16.cu). The
    // kernels derive the page stride 2 * kv_heads * 16 KiB and V = K + kv_heads * 16 KiB.
    const int64_t physical_pages = k->size(0);
    AITER_CHECK(physical_pages > 0 && physical_pages <= std::numeric_limits<int32_t>::max(),
                "fmha_fwd_mxfp8_paged_asm: the KV cache must have 1 .. INT32_MAX pages");
    for(const aiter_tensor_t* t : {k, v})
        AITER_CHECK(t->size(0) == physical_pages && t->size(1) == kv_heads &&
                        t->size(2) == kKvHeadBytes && t->stride(2) == 1 &&
                        (kv_heads == 1 || t->stride(1) == kKvHeadBytes) &&
                        (physical_pages == 1 || t->stride(0) == 2 * kv_heads * kKvHeadBytes),
                    "fmha_fwd_mxfp8_paged_asm: k / v must be the views kv_cache[:, 0] / "
                    "kv_cache[:, 1] of a contiguous fp8 [num_pages, 2, kv_heads, 16384] KV "
                    "cache (head_major layout of pa_decode_bf16)");
    AITER_CHECK(static_cast<const char*>(v->data_ptr()) ==
                    static_cast<const char*>(k->data_ptr()) + kv_heads * kKvHeadBytes,
                "fmha_fwd_mxfp8_paged_asm: v must be kv_cache[:, 1] of the KV cache whose "
                "kv_cache[:, 0] is k");
    const int64_t pages_per_seq = 1 + (max_seqlen_k - 1) / kPagedPageSize;
    AITER_CHECK(block_table->size(1) >= pages_per_seq && block_table->is_contiguous(),
                "fmha_fwd_mxfp8_paged_asm: block_table must be contiguous "
                "[batch, >= ceil(max_seqlen_k / 256)]");
    AITER_CHECK(lse->is_contiguous(), "fmha_fwd_mxfp8_paged_asm: lse must be contiguous");

    // Q/O element strides. Uniform: bshd views of contiguous bhsd memory (the batch
    // stride of one sequence is never read). Varlen: contiguous [total_q, q_heads, 64]
    // (the kernel forms token offsets cu[b] * stride in 64 bits).
    const uint64_t batch_u        = static_cast<uint64_t>(batch);
    const uint64_t q_seq_stride   = varlen_q ? checked_mul_u64(q_heads, kPagedHeadDim, "q token stride")
                                             : kPagedHeadDim;
    const uint64_t q_head_stride  = varlen_q ? kPagedHeadDim
                                             : checked_mul_u64(q_len, kPagedHeadDim, "q head stride");
    const uint64_t q_batch_stride = varlen_q ? 0
                                             : checked_mul_u64(q_heads, q_head_stride, "q batch stride");
    if(varlen_q)
    {
        AITER_CHECK(total_q > 0 && q->stride(0) == static_cast<int64_t>(q_seq_stride) &&
                        q->stride(1) == kPagedHeadDim && q->stride(2) == 1,
                    "fmha_fwd_mxfp8_paged_asm: varlen q must be a contiguous "
                    "[total_q, q_heads, 64] tensor");
        AITER_CHECK(out->size(0) == total_q && out->size(1) == q_heads &&
                        out->size(2) == kPagedHeadDim && out->is_contiguous(),
                    "fmha_fwd_mxfp8_paged_asm: varlen out must be a contiguous "
                    "[total_q, q_heads, 64] tensor");
        AITER_CHECK(lse->size(0) == q_heads && lse->size(1) == total_q,
                    "fmha_fwd_mxfp8_paged_asm: varlen lse must be [q_heads, total_q]");
    }
    else
    {
        AITER_CHECK((batch == 1 || q->stride(0) == static_cast<int64_t>(q_batch_stride)) &&
                        q->stride(1) == static_cast<int64_t>(q_seq_stride) &&
                        q->stride(2) == static_cast<int64_t>(q_head_stride) &&
                        q->stride(3) == 1,
                    "fmha_fwd_mxfp8_paged_asm: q must be a bshd view of contiguous bhsd memory");
        AITER_CHECK(out->size(0) == batch && out->size(1) == q_len && out->size(2) == q_heads &&
                        out->size(3) == kPagedHeadDim,
                    "fmha_fwd_mxfp8_paged_asm: out must be [batch, seqlen_q, q_heads, 64]");
        AITER_CHECK((batch == 1 || out->stride(0) == q->stride(0)) &&
                        out->stride(1) == q->stride(1) && out->stride(2) == q->stride(2) &&
                        out->stride(3) == 1,
                    "fmha_fwd_mxfp8_paged_asm: out must have q's strides");
        AITER_CHECK(lse->size(0) == batch && lse->size(1) == q_heads && lse->size(2) == q_len,
                    "fmha_fwd_mxfp8_paged_asm: lse must be [batch, q_heads, seqlen_q]");
    }

    const uint64_t t256      = ceil_div_u64(q_len, 256);
    const uint64_t t128      = ceil_div_u64(q_len, 128);

    const uint64_t out_seq_stride   = q_seq_stride * sizeof(uint16_t);
    const uint64_t out_head_stride  = q_head_stride * sizeof(uint16_t);
    const uint64_t out_batch_stride = q_batch_stride * sizeof(uint16_t);
    const uint64_t lse_head_stride =
        static_cast<uint64_t>(varlen_q ? total_q : q_len) * sizeof(float);
    const uint64_t pt_batch_stride  =
        static_cast<uint64_t>(block_table->size(1)) * sizeof(int32_t);
    // The kernel forms batch offsets (varlen: offsets inside one sequence) and LSE
    // head offsets with 32-bit scalar multiplies. Uniform Q: the batch-major LSE
    // offset b * q_heads * stride is signed 32-bit. Varlen Q: the LSE offset is
    // h * stride (unsigned 32-bit) plus the token term cu_seqlens_q[b] * 4 in
    // 64 bits, so only the head term is bounded, by 2^32.
    if(varlen_q)
    {
        checked_i32(checked_mul_u64(q_len, out_seq_stride, "out sequence extent"),
                    "out sequence extent");
        AITER_CHECK(checked_mul_u64(q_heads, lse_head_stride, "lse extent") <=
                        std::numeric_limits<uint32_t>::max(),
                    "fmha_fwd_mxfp8_paged_asm: lse extent exceeds the uint32 range");
    }
    else
    {
        checked_i32(checked_mul_u64(batch_u, q_batch_stride, "q extent"), "q extent");
        checked_i32(checked_mul_u64(batch_u, out_batch_stride, "out extent"), "out extent");
        checked_i32(checked_mul_u64(batch_u, q_heads * lse_head_stride, "lse extent"),
                    "lse extent");
    }
    checked_i32(checked_mul_u64(batch_u, pt_batch_stride, "block_table extent"),
                "block_table extent");

    // Launch (one 256 KiB-LDS workgroup per CU, q_heads * batch per Q tile).
    // split_kv = S > 0 (decided by the caller for short uniform-Q chunks over a long
    // KV prefix) uses the split-KV object: S workgroups per (head, batch); its U KV
    // units go to the first min(S, U) of them, which merge their partials, and the
    // rest exit (a short member of a per-batch-length batch can have U < S). The
    // workspace slots stay sized and indexed by the launch S. Otherwise 128-row
    // tiles when they need no more workgroup rounds than 256-row tiles. Otherwise,
    // with several 256-row tiles: uniform Q and KV lengths use the static multi-pass
    // launch with S * q_heads * batch a multiple of the CU count; per-batch KV
    // lengths are invisible to the host, so those calls launch one workgroup per
    // tile, or per causal-mirror pair when the tile count is even and the pairs fill
    // at least three workgroup rounds. Varlen Q launches one workgroup per tile of
    // the longest sequence (workgroups past a sequence's tiles exit). Pair
    // sliding windows by default, with the measured packed exceptions below.
    // A second grid can cover the middle or suffix without splitting KV.
    const uint64_t cus   = get_num_cu_func();
    const uint64_t pairs = checked_mul_u64(q_heads, batch_u, "workgroups");
    auto rounds          = [&](uint64_t tiles) { return ceil_div_u64(tiles * pairs, cus); };
    CFG* cfg_map         = &cfg_fmha_fwd_mxfp8;

    std::string kernel_key;
    const bool split_kv_on = split_kv > 0;
    if(split_kv_on)
    {
        const uint64_t s_sk  = static_cast<uint64_t>(split_kv);
        const uint64_t nslot = s_sk + t256 - 1;
        AITER_CHECK(!varlen_q && s_sk >= 2 && s_sk <= kSplitMaxS && t256 < s_sk &&
                        pairs * t256 <= kSplitMaxTiles,
                    "fmha_fwd_mxfp8_paged_asm: split_kv=", split_kv, " needs uniform Q, "
                    "2 <= S <= 16, fewer 256-row Q tiles than S and at most 2048 "
                    "(head, batch, tile)s");
        AITER_CHECK(split_o_ws != nullptr && split_lse_ws != nullptr &&
                        static_cast<uint64_t>(split_o_ws->numel()) >=
                            pairs * nslot * kSplitOSlotBytes &&
                        static_cast<uint64_t>(split_lse_ws->numel()) >=
                            kSplitCounterBytes + pairs * nslot * kSplitLseSlotBytes,
                    "fmha_fwd_mxfp8_paged_asm: split_kv=", split_kv,
                    " needs a larger split-KV workspace");
        kernel_key = find_kernel_fmha_fwd_mxfp8_paged(256, 1, arch_id, cfg_map);
        AITER_CHECK(!kernel_key.empty(),
                    "fmha_fwd_mxfp8_paged_asm: no split-KV paged kernel for arch=", arch_id);
    }
    else
        AITER_CHECK(split_kv == 0, "fmha_fwd_mxfp8_paged_asm: split_kv must be >= 0");
    const bool small_tiles = !split_kv_on && rounds(t128) == rounds(t256);
    const int tile_q       = small_tiles ? 128 : 256;
    const uint64_t tiles   = small_tiles ? t128 : t256;
    uint64_t gdx           = tiles;
    uint64_t middle_gdx    = 0;
    bool mid64_suffix      = false;
    int32_t opt            = kOptUnpaired;
    if(split_kv_on)
    {
        gdx = static_cast<uint64_t>(split_kv);
        opt |= static_cast<int32_t>(gdx << kOptMultiPassShift);
    }
    else if(varlen_q)
    {
        opt |= kOptVarlenQ;
        const bool measured_shape = cus == 256 && q_heads == 32 && kv_heads == 4 &&
                                    total_q <= 16384 && !small_tiles;
        // Equal first prefills fill unpaired rounds per sequence or paired
        // rounds across the batch. Mirrors stay within each sequence.
        const bool pair_batch = measured_shape && batch > 1 && total_q == batch * q_len &&
                                window_size == 0 && max_seqlen_k == q_len && q_len >= 1024 &&
                                q_len % 512 == 0 && (q_len % 2048 == 0 || total_q % 4096 == 0);
        bool pair_tiles = window_size > 0 || pair_batch;
        if(measured_shape && batch == 1 && q_len == total_q)
        {
            const uint64_t tiles_per_round        = cus / pairs;
            const uint64_t tiles_per_mirror_round = 2 * tiles_per_round;
            const uint64_t tail_tiles             = (tiles - 1) % tiles_per_mirror_round + 1;

            // Leave one or two tiles to mid64 after one unpaired round
            // (suffix) or between one or two rounds of outer pairs (middle).
            const bool allow_mid64 = window_size == 0 && max_seqlen_k <= 262144;
            mid64_suffix = allow_mid64 && max_seqlen_k >= 16384 &&
                           tiles > tiles_per_round && tiles <= tiles_per_round + 2;
            const bool middle = allow_mid64 && tiles > tiles_per_mirror_round &&
                                tiles <= 2 * tiles_per_mirror_round + 2 && tail_tiles <= 2;
            if(mid64_suffix || middle)
            {
                const uint64_t extra_tiles = mid64_suffix ? tiles - tiles_per_round : tail_tiles;
                gdx        = tiles - extra_tiles;
                middle_gdx = extra_tiles * (tile_q / kMiddleTileQ);
                pair_tiles = middle;
            }
            else if(window_size == 0)
            {
                const int64_t prefix_bound = max_seqlen_k - q_len;
                pair_tiles = (q_len == 16384 && max_seqlen_k <= 131072) ||
                             (q_len <= 12288 && prefix_bound <= 16384 &&
                              tail_tiles >= tiles_per_mirror_round - 1) ||
                             (prefix_bound <= 4096 && tail_tiles >= 3 * tiles_per_mirror_round / 4);
            }
            else if(window_size == 2048 && tiles > tiles_per_mirror_round &&
                    tail_tiles >= 2 && tail_tiles <= tiles_per_round)
            {
                // The tail fits one round without serializing two tiles per worker.
                pair_tiles = false;
            }
        }
        if(!small_tiles && tiles >= 2 && pair_tiles)
        {
            gdx = ceil_div_u64(gdx, 2); // only the main grid's tiles
            opt = kOptVarlenQ; // paired: tile x and tiles_b - 1 - x of its sequence
        }
    }
    else if(!small_tiles && tiles >= 2)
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
            opt |= static_cast<int32_t>(gdx << kOptMultiPassShift);
        }
    }
    if(middle_gdx != 0)
    {
        // For KV > 16384 mid64's XCD remap hard-codes 32 heads and derives
        // grid.x from bit 8 of (max_seqlen_q - 1), not the live replay length.
        AITER_CHECK(q_heads == 32 && tile_q == 256 && middle_gdx == (4u << ((tiles - 1) & 1)),
                    "fmha_fwd_mxfp8_paged_asm: mid64 needs 32 heads and grid.x=4/8 for "
                    "odd/even 256-row tile counts; got q_heads=", q_heads, ", tiles=", tiles,
                    ", grid.x=", middle_gdx);
    }
    if(!split_kv_on)
    {
        kernel_key = find_kernel_fmha_fwd_mxfp8_paged(tile_q, 0, arch_id, cfg_map);
        AITER_CHECK(!kernel_key.empty(),
                    "fmha_fwd_mxfp8_paged_asm: no paged kernel for tile_q=", tile_q,
                    " arch=", arch_id);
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
    a.stride_q_seq     = checked_i32(q_seq_stride, "q token stride");
    a.stride_q_head    = checked_i32(q_head_stride, "q head stride");
    a.stride_q_batch   = checked_i32(q_batch_stride, "q batch stride");
    a.gqa              = checked_i32(q_heads / kv_heads, "gqa");
    // The head_major kernels do not read the K/V strides (the layout is fixed).
    a.stride_k_seq     = static_cast<int>(kPagedHeadDim);
    a.stride_k_head    = static_cast<int>(kKvHeadBytes);
    a.stride_k_batch   = 0; // all sequences share one KV cache
    a.kv_seq_len       = checked_i32(max_seqlen_k, "max_seqlen_k");
    a.q_head_num       = checked_i32(q_heads, "q_heads");
    a.stride_v_seq     = static_cast<int>(kPagedHeadDim);
    a.stride_v_head    = static_cast<int>(kKvHeadBytes);
    a.stride_v_batch   = 0;
    // The paged objects read no E8M0 scale buffer (per-tensor scales only).
    a.ptr_QScale       = nullptr;
    a.ptr_KScale       = nullptr;
    a.ptr_VScale       = nullptr;
    a.stride_q_tg      = checked_i32(checked_mul_u64(tile_q, q_seq_stride, "q tile stride"),
                                     "q tile stride");
    a.opt              = opt;
    a.lse              = 1;
    a.stride_o_seq     = checked_i32(out_seq_stride, "out token stride");
    a.stride_o_head    = checked_i32(out_head_stride, "out head stride");
    a.stride_o_batch   = checked_i32(out_batch_stride, "out batch stride");
    a.stride_lse_head  = checked_i32(lse_head_stride, "lse head stride");
    args.value_scale   = value_scale;
    args.page_table    = block_table->data_ptr();
    args.page_table_batch_stride = checked_i32(pt_batch_stride, "block_table batch stride");
    args.window_size   = static_cast<int>(window_size);
    args.split_o       = split_kv_on ? split_o_ws->data_ptr() : nullptr;
    args.split_lse     = split_kv_on ? split_lse_ws->data_ptr() : nullptr;
    auto i32_ptr = [](const aiter_tensor_t* t) {
        return t ? static_cast<const int*>(t->data_ptr()) : nullptr;
    };
    args.seqlens_k     = i32_ptr(seqlens_k);
    args.cu_seqlens_q  = i32_ptr(cu_seqlens_q);
    args.batch_order   = i32_ptr(batch_order);

    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    auto load = [&](const std::string& key) -> AiterAsmKernel& {
        const auto& cfg = cfg_map->at(key);
        return impl_ptr_map.get_or_create(cfg.knl_name, [&]() {
            return AiterAsmKernel(cfg.knl_name.c_str(), cfg.co_name.c_str());
        });
    };
    auto launch = [&](AiterAsmKernel& kernel, uint64_t grid_x) {
        size_t arg_size = sizeof(args);
        kernel.launch_kernel({&args,
                              &arg_size,
                              checked_i32(grid_x, "grid.x"),
                              static_cast<int>(q_heads),
                              static_cast<int>(batch),
                              128,
                              1,
                              1,
                              stream});
    };
    auto& impl = load(kernel_key);
    if(middle_gdx == 0)
    {
        launch(impl, gdx);
        return;
    }

    const auto middle_key = find_kernel_fmha_fwd_mxfp8_paged(kMiddleTileQ, 0, arch_id, cfg_map);
    AITER_CHECK(!middle_key.empty(), "fmha_fwd_mxfp8_paged_asm: no mid64 kernel for arch=", arch_id);
    auto& middle = load(middle_key);

    // XCD remapping needs the main grid's extent. Both kernels still see
    // the full device-side q_b and KV length, including on shorter replays.
    const int32_t rows_per_side = checked_i32(gdx * tile_q, "leading Q rows");
    a.q_seq_len = mid64_suffix ? rows_per_side : 2 * rows_per_side;
    launch(impl, gdx);

    // With T = ceil(q_b / 256), mid64 covers [gdx, T) after an unpaired
    // prefix or [gdx, T - gdx) after pairing. Empty intervals exit on device.
    a.q_seq_len   = static_cast<int32_t>(q_len);
    a.stride_q_tg = checked_i32(kMiddleTileQ * q_seq_stride, "middle Q tile stride");
    a.opt = kOptVarlenQ | kOptUnpaired | (mid64_suffix ? kOptSuffix : 0) |
            ((rows_per_side / kMiddleTileQ) << kOptFirstTileShift);
    launch(middle, middle_gdx);
}
