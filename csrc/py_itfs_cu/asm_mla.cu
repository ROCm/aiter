// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"
#include "asm_mla_configs.hpp"

#undef ADD_CFG
namespace mla_dsl {
#include "asm_mla_dsl_configs.hpp"
} // namespace mla_dsl
#include "aiter_ctypes_error.h"
#include "mla_decode_shape.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <unordered_map>

AITER_CTYPES_ERROR_DEF

// Debug instrumentation (host prints + post-launch sync/error checks + raw
// buffer dumps) for the gfx1250 gfx1250 MLA dispatch is compiled ONLY when
// ASM_DEBUG is defined (e.g. JIT build with `-DASM_DEBUG`, toggled by
// AITER_ASM_DEBUG=1). When ASM_DEBUG is not defined, none of the debug code
// below is compiled, so the normal build performs a pure async launch and is
// completely unaffected. This mirrors poc_kl/gfx1250/mla/mla_execute_v3_hip.inl,
// which keeps its prints and dumps in the C++ host under its own MLA_DEBUG
// macro. ASM_DEBUG is shared across asm-kernel ports; the stage1 raw buffer
// dump is additionally gated at runtime by the op-specific
// AITER_MLA_DEBUG_DUMP_DIR environment variable. Python-only artifacts that
// the asm kernel never sees (final output, final_lse, token-level kv_indptr)
// are still dumped from aiter/mla.py.
#ifdef ASM_DEBUG
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <vector>
#endif

struct __attribute__((packed)) KernelArgs
{
    void* ptr_R;
    p2 _p0;
    void* ptr_LSE;
    p2 _p1;
    void* ptr_Q;
    p2 _p2;
    void* ptr_KV;
    p2 _p3;
    void* ptr_LTP;
    p2 _p4;
    void* ptr_LTD;
    p2 _p5;
    void* ptr_LTL;
    p2 _p6;
    float scalar;
    p3 _p12;
    unsigned int s_MQA;
    p3 _p13;
    unsigned int s_kv_split;
    p3 _p14;
    unsigned int s_Q_Bs;
    p3 _p15;
    unsigned int s_Bs;
    p3 _p16;
    unsigned int s_log2_plen;
    p3 _p17;
    void* ptr_QTP;
    p2 _p18;
    void* ptr_STP;
    p2 _p19;
    void* ptr_RP;
    p2 _p20;
    void* ptr_QSCALE;
    p2 _p21;
    void* ptr_KVSCALE;
    p2 _p22;
    unsigned int out_16_nosplit;
    p3 _p23;
    void* ptr_LSEP;
    p2 _p24;
    // round-robin context-parallel (CP) extension:
    //   ptr_GKVTP        : GLOBAL kv_indptr [batch+1] (per-request global KV length)
    //   s_cp_world_size  : number of CP ranks (W); 1 == disabled
    //   s_cp_rank        : this rank id (r); local kv idx j -> global pos j*W + r
    void* ptr_GKVTP;       // 0x140
    p2 _p25;
    unsigned int s_cp_world_size;  // 0x150
    p3 _p26;
    unsigned int s_cp_rank;        // 0x160
    p3 _p27;
};

struct __attribute__((packed)) MlaGfx1250KernelArgs
{
    void* ptr_R;
    p2 _p0;
    void* ptr_LSE;
    p2 _p1;
    void* ptr_Q;
    p2 _p2;
    void* ptr_KV;
    p2 _p3;
    void* ptr_LTP;
    p2 _p4;
    void* ptr_LTD;
    p2 _p5;
    void* ptr_LTL;
    p2 _p6;
    float scalar;
    p3 _p7;
    unsigned int q_seq_lens;
    p3 _p8;
    unsigned int passes;
    p3 _p9;
    // Patched .args names this slot total_kv, but the v3 kernel uses stride_Q.
    unsigned int stride_Q;
    p3 _p10;
    unsigned int stride_page;
    p3 _p11;
    unsigned int log2_page;
    p3 _p12;
    void* ptr_QTP;
    p2 _p13;
    void* ptr_STP;
    p2 _p14;
    unsigned int out_16_nosplit;
    p3 _p15;
    void* ptr_QROPE;
    p2 _p16;
    void* ptr_KVROPE;
    p2 _p17;
};

struct __attribute__((packed)) MlaGfx1250PackedKernelArgs
{
    void* ptr_R;                  // dword 0-1
    void* ptr_LSE;                // dword 2-3
    void* ptr_Q;                  // dword 4-5
    void* ptr_KV;                 // dword 6-7
    void* ptr_LTP;                // dword 8-9
    void* ptr_LTD;                // dword 10-11
    void* ptr_LTL;                // dword 12-13
    void* ptr_QTP;                // dword 14-15
    void* ptr_QSCALE;             // dword 16-17
    void* ptr_KVSCALE;            // dword 18-19
    void* ptr_VALID_SPLIT_COUNT;  // dword 20-21
    unsigned int out_16_nosplit;  // dword 22
    float scalar;                 // dword 23
    unsigned int q_seq_lens;      // dword 24
    unsigned int passes;          // dword 25
    unsigned int stride_page;     // dword 26
    unsigned int log2_page;       // dword 27
    unsigned int stride_Q;        // dword 28
    unsigned int decode_flags;   // dword 29: bit0 valid split count, bit1 causal, bit2 token CSR
};
static_assert(sizeof(MlaGfx1250PackedKernelArgs) == 120);
static_assert(offsetof(MlaGfx1250PackedKernelArgs, decode_flags) == 116);
constexpr unsigned int MLA_DECODE_VALID_SPLIT_COUNT = 1u;
constexpr unsigned int MLA_DECODE_CAUSAL = 2u;
constexpr unsigned int MLA_DECODE_TOKEN_CSR = 4u;

std::string try_get_heuristic_kernel_mla(std::string q_type,
                                         std::string kv_type,
                                         int gqa,
                                         int ps,
                                         int prefill,
                                         int causal,
                                         int qseqlen,
                                         std::string arch_id,
                                         CFG* cfgs,
                                         int lse         = 0,
                                         int cprr        = 0,
                                         int page_size   = 0,
                                         int kv_shuffled = 0)
{
    for(const auto& el : *cfgs)
    {
        if (el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;

        // Layout and GQA jointly select the ABI: shuffled QH64 uses packed CSR,
        // while shuffled QH128 uses its dedicated dense-table launcher.
        if (cfg.page_size != page_size || cfg.kv_shuffled != kv_shuffled)
            continue;

        if (cfg.qType != q_type || cfg.kvType != kv_type)
            continue;
        if (cfg.Gqa != gqa || cfg.ps != ps || cfg.prefill != prefill)
            continue;
        if (cfg.causal != causal || cfg.qSeqLen != qseqlen)
            continue;
        if (cfg.lse != lse)
            continue;
        // round-robin context-parallel: select the dedicated `cprr` kernel when
        // g_kv_indptr is provided (cprr==1), and the plain kernel otherwise.
        if (cfg.cprr != cprr)
            continue;
        return el.first;
    }
    return "";
}

std::string get_heuristic_kernel_mla(std::string q_type,
                                     std::string kv_type,
                                     int gqa,
                                     int ps,
                                     int prefill,
                                     int causal,
                                     int qseqlen,
                                     std::string arch_id,
                                     CFG* cfgs,
                                     int lse         = 0,
                                     int cprr        = 0,
                                     int page_size   = 0,
                                     int kv_shuffled = 0)
{
    std::string kernel = try_get_heuristic_kernel_mla(q_type,
                                                      kv_type,
                                                      gqa,
                                                      ps,
                                                      prefill,
                                                      causal,
                                                      qseqlen,
                                                      arch_id,
                                                      cfgs,
                                                      lse,
                                                      cprr,
                                                      page_size,
                                                      kv_shuffled);
    if(!kernel.empty())
        return kernel;

    AITER_CHECK(false,
                __func__,
                ": cannot get heuristic kernel!"
                " q_type:", q_type,
                " kv_type:", kv_type,
                " gqa:", gqa,
                " ps:", ps,
                " prefill:", prefill,
                " causal:", causal,
                " qseqlen:", qseqlen,
                " lse:", lse,
                " cprr:", cprr,
                " page_size:", page_size,
                " kv_shuffled:", kv_shuffled);
    return "";
}

enum class MlaAsmStatus : int
{
    Ok           = 0,
    RemapReject  = 1,
    NoKernel     = 2,
    ArchNotBuilt = 3,
};

struct MlaAsmDecodeCfg
{
    int gqa;
    int qseqlen;
    int ps;
    int prefill; // 1: decode runs a prefill kernel from the CSV
    int causal;
    int lse;
    int cprr;
    unsigned int s_mqa;
    int sub_q;
    int64_t max_q_x_kv_split;
    MlaAsmStatus status;
    const char* reason;
    std::string kernel;
};

static MlaAsmDecodeCfg mla_asm_decode_remap(const std::string& arch_id,
                                            const std::string& q_type,
                                            const std::string& kv_type,
                                            int gqa_ratio,
                                            int max_seqlen_q,
                                            bool persistent,
                                            bool causal,
                                            bool has_lse,
                                            bool has_cprr)
{
    MlaAsmDecodeCfg c = {};
    c.status          = MlaAsmStatus::Ok;
    c.reason          = "";
    auto reject       = [&c](const char* reason) {
        c.status = MlaAsmStatus::RemapReject;
        c.reason = reason;
        return c;
    };
    unsigned int s_MQA = gqa_ratio * max_seqlen_q;

    int ps = persistent ? 1 : 0;
    int config_causal = causal;
    // A single query token makes the causal mask a no-op, so both causal modes
    // share the masked kernel instead of requiring an msk0 duplicate.
    if(max_seqlen_q == 1)
        config_causal = 1;
    int config_max_seqlen_q = max_seqlen_q;
    int config_gqa_ratio = gqa_ratio;
    int sub_Q = 128; // default value
    
    if(gqa_ratio == 128){
        config_max_seqlen_q = 0;
        sub_Q = 128;
        if (q_type == "bf16" && kv_type == "bf16"){
            if(arch_id == "gfx942")
                ps = 0; // not use ps
            // The decode kernel has no causal mask. Causal qlen > 1 runs the
            // masked prefill build instead; it takes the same arguments.
            if(!ps && causal && max_seqlen_q > 1){
                c.prefill     = 1;
                config_causal = 0;
            }
        }
        // MI350 runtime-GQA SP3 consumes the head count at 0x80. MTP query
        // tokens are tiled by grid.x.
        if (q_type == "bf16" && kv_type == "bf16" &&
            arch_id == "gfx950" && !persistent){
            s_MQA = gqa_ratio;
        }
    }
    else if(gqa_ratio == 16){
        sub_Q = 128;
        if (q_type == "bf16" && kv_type == "bf16"){
            if(persistent){
                if (max_seqlen_q <= 4){
                    config_max_seqlen_q = 4; // padding it
                }
            }else{
                if(max_seqlen_q == 1){
                    config_max_seqlen_q = 1;
                    sub_Q = 16;
                }else if(max_seqlen_q <= 4){
                    config_max_seqlen_q = 4;
                }else{
                    config_max_seqlen_q = 8;
                }
            }
        }else if ((q_type == "bf16" && kv_type == "fp8") || (q_type == "bf16" && kv_type == "byte")){
            if(persistent){
                if(max_seqlen_q <= 4){
                    config_max_seqlen_q = 4;
                }
            }
        }else if (q_type == "fp8"){
            if(max_seqlen_q == 1){
                config_max_seqlen_q = 1;
            }else if(max_seqlen_q == 2){
                config_max_seqlen_q = 2;
            }else if(max_seqlen_q <= 4){
                sub_Q = 64;
                config_max_seqlen_q = 4;
            }else if (max_seqlen_q > 4 && persistent && arch_id == "gfx950"){
                config_max_seqlen_q = 4;
                config_gqa_ratio = 32;
                s_MQA = gqa_ratio;
            }else {
                return reject(":only support gqa_ratio=16 fp8 mla decoding with qo_len <= 4 and qo_len>4 in persistent mode on gfx950");
            }
        }
    } else if (gqa_ratio == 32){
        if (q_type == "bf16" && kv_type == "bf16"){
            if(!persistent){
                // qSeqLen 1: the one-token kernel (every request has at most one query
                // token); 0: the causal kernel for any qlen. Both: 2 tokens x 32 heads
                // per workgroup (sub_Q 64), the same grid and kernargs. Only gfx942 has
                // the qSeqLen 1 kernel.
                config_max_seqlen_q = (max_seqlen_q == 1 && arch_id == "gfx942") ? 1 : 0;
                sub_Q = 64;
            }
        }else if (q_type == "fp8" && kv_type == "fp8"){
            if((max_seqlen_q == 1) && !persistent){
                config_max_seqlen_q = 1;
                sub_Q = 32;
            } else if((max_seqlen_q >= 3) && persistent && arch_id == "gfx950"){
                config_max_seqlen_q = 4;
                sub_Q = 128;
            } else if((max_seqlen_q == 2) && persistent){
                config_max_seqlen_q = 2;
                sub_Q = 128;
            } else if((max_seqlen_q == 1) && persistent){
                config_max_seqlen_q = 1;
                sub_Q = 32;
            } else {
                return reject(
                    ": fp8/fp8 with gqa_ratio=32 only supports decode_qlen=1,2 in persistent mode and decode_qlen>=3 in persistent mode on gfx950");
            }
        }
    } else if (gqa_ratio == 64){
        if (q_type == "bf16" && kv_type == "bf16"){
            if(!persistent){
                if(max_seqlen_q == 1){
                    config_max_seqlen_q = 1;
                } else {
                    config_max_seqlen_q = 0;
                }
                sub_Q = 64;
            }
        } else if (q_type == "fp8" && kv_type == "fp8"){
            if (persistent){
                if(max_seqlen_q == 1){
                    config_max_seqlen_q = 1;
                } else {
                    config_max_seqlen_q = 4;
                }
            } else if (max_seqlen_q == 1 && arch_id == "gfx950"){
                // qt64 kernel: one WG handles 1 token x 64 heads
                config_max_seqlen_q = 1;
                sub_Q = 64;
                // fp32 split output [tokens, kv_split, 64, 512] is addressed with 32-bit offsets
                c.max_q_x_kv_split = 32768;
            } else {
                return reject(
                    ": fp8/fp8 with gqa_ratio=64 only supports decode_qlen=1 on gfx950 in non-persistent mode");
            }
        }
    } else if (gqa_ratio == 8){
        if (q_type == "bf16" && kv_type == "bf16"){
            if(!persistent){
                if(max_seqlen_q == 1){
                    sub_Q = gqa_ratio;
                } else if(max_seqlen_q == 2){
                    sub_Q = gqa_ratio * max_seqlen_q;
                    s_MQA = gqa_ratio;
                }
            }
        } else if (q_type == "fp8" && kv_type == "fp8"){
            if(!persistent && max_seqlen_q == 1){
                config_max_seqlen_q = 1;
                sub_Q = 8;
            }
        }
    }

    if (arch_id == "gfx950" && q_type == "bf16" && kv_type == "bf16" && persistent
        && gqa_ratio == 96){
        config_max_seqlen_q = 4;
        config_gqa_ratio = 96;
        s_MQA = gqa_ratio;
    } else if (arch_id == "gfx950" && q_type == "bf16" && kv_type == "bf16" && persistent && (gqa_ratio * max_seqlen_q >= 128 || gqa_ratio > 64) && gqa_ratio != 48){
        config_max_seqlen_q = 4;
        config_gqa_ratio = 32;
        s_MQA = gqa_ratio;
    } else if (arch_id == "gfx950" && q_type == "bf16" && kv_type == "bf16" && persistent && (gqa_ratio * max_seqlen_q >= 64 || gqa_ratio >= 16)){
        config_max_seqlen_q = 1;
        config_gqa_ratio = 64;
        s_MQA = gqa_ratio;
    } else if (arch_id == "gfx950" && q_type == "fp8" && kv_type == "fp8" && persistent
               && ((gqa_ratio == 32 && max_seqlen_q >= 4)
                   || (gqa_ratio == 64 && max_seqlen_q >= 2)
                   || (gqa_ratio == 128)
                   || (gqa_ratio == 96 && max_seqlen_q <= 6))){
        config_max_seqlen_q = 4;
        config_gqa_ratio = 32;
        s_MQA = gqa_ratio;
    } else if (arch_id == "gfx950" && q_type == "fp8" && kv_type == "fp8" && persistent
        && ((gqa_ratio == 16 && (max_seqlen_q == 3 || max_seqlen_q == 4))
            || (gqa_ratio == 32 && (max_seqlen_q == 2 || max_seqlen_q == 3))
            || (gqa_ratio == 64 && max_seqlen_q == 1))){
        config_max_seqlen_q = 4;
        config_gqa_ratio = 16;
        s_MQA = gqa_ratio;
    } else if (arch_id == "gfx950" && q_type == "fp8" && kv_type == "fp8" && persistent
               && (gqa_ratio == 12) && (gqa_ratio * max_seqlen_q <= 128)){
        config_max_seqlen_q = 4;
        config_gqa_ratio = 32;
        s_MQA = gqa_ratio;
    }

    c.gqa     = config_gqa_ratio;
    c.qseqlen = config_max_seqlen_q;
    c.ps      = ps;
    c.causal  = config_causal;
    c.lse     = (has_lse && persistent) ? 1 : 0;
    c.cprr    = has_cprr ? 1 : 0;
    c.s_mqa   = s_MQA;
    c.sub_q   = sub_Q;
    return c;
}

static MlaAsmDecodeCfg mla_asm_decode_remap_gfx1250(const std::string& q_type,
                                                    const std::string& kv_type,
                                                    int gqa_ratio,
                                                    int max_seqlen_q,
                                                    bool persistent,
                                                    bool has_lse,
                                                    bool has_cprr,
                                                    bool kv_shuffled,
                                                    int page_size)
{
    MlaAsmDecodeCfg c = {};
    c.status          = MlaAsmStatus::NoKernel;
    if(persistent)
    {
        c.reason = ": gfx1250 MLA minimal smoke only supports non-persistent decode";
        return c;
    }
    // Only QH64 writes LSE for a single KV split (as fp32 partials). The other
    // kernels' bf16 epilogue leaves it unwritten, so their LSE is valid only when
    // the launch picks kv_split > 1.
    if(has_lse && gqa_ratio != 64)
    {
        c.reason = ": gfx1250 MLA returns lse only for gqa64 or kv_split > 1 (chosen at launch)";
        return c;
    }
    if(has_cprr)
    {
        c.reason = ": gfx1250 MLA does not support round-robin context parallel (g_kv_indptr)";
        return c;
    }
    if(q_type != "fp8" || kv_type != "fp8")
    {
        c.reason = ": only supports fp8/fp8 for minimal smoke";
        return c;
    }
    if(page_size != 64)
    {
        c.reason = ": gfx1250 MLA only supports page_size == 64";
        return c;
    }
    // Supported gfx1250 gfx1250 variants, matching hsa/gfx1250/mla/mla_asm.csv and
    // the poc_kl 1-threadgroup (`1tg`) kernels. Each kernel processes the full
    // flattened extent M = gqa_ratio * max_seqlen_q in a single workgroup, so
    // sub_Q == M and the grid is exactly one tile along the M (x) dimension
    // (mirrors make_launch_geometry() in poc_kl/gfx1250/mla/mla_helper.h). The CSV
    // heuristic lookup is keyed by (gqa_ratio, max_seqlen_q), so reject any combo
    // that has no registered kernel before touching the dispatch path.
    const bool supported_variant =
        (gqa_ratio == 8 &&
         (max_seqlen_q == 1 || max_seqlen_q == 2 || max_seqlen_q == 3 || max_seqlen_q == 4)) ||
        (gqa_ratio == 16 && (max_seqlen_q == 1 || max_seqlen_q == 2 || max_seqlen_q == 4)) ||
        (gqa_ratio == 32 && max_seqlen_q == 1) ||
        (gqa_ratio == 64 && (max_seqlen_q == 1 || (kv_shuffled && max_seqlen_q > 0))) ||
        (gqa_ratio == 128 && max_seqlen_q == 1);
    if(!supported_variant)
    {
        c.status = MlaAsmStatus::RemapReject;
        c.reason = ": unsupported (gqa_ratio, max_seqlen_q) combo for gfx1250 gfx1250 MLA";
        return c;
    }
    if(kv_shuffled && gqa_ratio != 64)
    {
        c.status = MlaAsmStatus::RemapReject;
        c.reason = ": kv_shuffled packed dispatch requires gqa64";
        return c;
    }
    // Shuffled QH64 launches one workgroup per query token, so a single
    // qSeqLen=1 entry serves every query count.
    c.status  = MlaAsmStatus::Ok;
    c.reason  = "";
    c.gqa     = gqa_ratio;
    c.qseqlen = kv_shuffled ? 1 : max_seqlen_q;
    c.s_mqa   = kv_shuffled ? 64 : gqa_ratio * max_seqlen_q;
    c.sub_q   = kv_shuffled ? 64 : gqa_ratio * max_seqlen_q;
    return c;
}

MlaAsmDecodeCfg mla_asm_decode_config(const std::string& arch_id,
                                      const std::string& q_type,
                                      const std::string& kv_type,
                                      int num_heads,
                                      int nhead_kv,
                                      int max_seqlen_q,
                                      bool persistent,
                                      bool causal,
                                      bool has_lse,
                                      bool has_cprr,
                                      bool kv_shuffled = false,
                                      int page_size    = 64)
{
    MlaAsmDecodeCfg c = {};
    c.status          = MlaAsmStatus::NoKernel;
    if(nhead_kv != 1)
    {
        c.reason = ":only support num_kv_heads==1 for now";
        return c;
    }
    const int gqa_ratio = num_heads / nhead_kv;
    if((arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
    {
        c = mla_asm_decode_remap_gfx1250(q_type,
                                         kv_type,
                                         gqa_ratio,
                                         max_seqlen_q,
                                         persistent,
                                         has_lse,
                                         has_cprr,
                                         kv_shuffled,
                                         page_size);
    }
    else if(kv_shuffled)
    {
        c.reason = ": kv_shuffled requires gfx1250";
        return c;
    }
    else
    {
        if(q_type != "bf16" && q_type != "fp8")
        {
            c.reason = ": unsupport Q dtype";
            return c;
        }
        c = mla_asm_decode_remap(arch_id,
                                 q_type,
                                 kv_type,
                                 gqa_ratio,
                                 max_seqlen_q,
                                 persistent,
                                 causal,
                                 has_lse,
                                 has_cprr);
    }
    if(c.status != MlaAsmStatus::Ok)
        return c;

    c.kernel = try_get_heuristic_kernel_mla(q_type,
                                            kv_type,
                                            c.gqa,
                                            c.ps,
                                            c.prefill,
                                            c.causal,
                                            c.qseqlen,
                                            arch_id,
                                            &cfg_mla_asm,
                                            c.lse,
                                            c.cprr,
                                            kv_shuffled ? 64 : 0,
                                            kv_shuffled ? 1 : 0);
    if(!c.kernel.empty())
        return c;
    bool arch_built = false;
    for(const auto& el : cfg_mla_asm)
        arch_built = arch_built || el.first.find(arch_id) == 0;
    c.status = arch_built ? MlaAsmStatus::NoKernel : MlaAsmStatus::ArchNotBuilt;
    c.reason = arch_built ? ": cannot get heuristic kernel!"
                          : ": no asm MLA kernels are built for this arch";
    return c;
}

// Prefer an exact query-length match unless any_first requests the generic object.
static const mla_dsl::CFG::value_type* mla_ps1_fp8_asm_config(const std::string& arch_id,
                                                              int num_heads,
                                                              int max_seqlen_q,
                                                              int causal_flag,
                                                              int lse_flag,
                                                              int cprr,
                                                              bool any_first)
{
    for(const int q_seq : {any_first ? 0 : max_seqlen_q, any_first ? max_seqlen_q : 0})
    {
        for(const auto& el : mla_dsl::cfg_mla_dsl)
        {
            const auto& c = el.second;
            if(el.first.find(arch_id) == 0 && c.qType == "fp8" && c.kvType == "fp8" &&
               c.Gqa == num_heads && c.qSeqLen == q_seq && c.causal == causal_flag &&
               c.lse == lse_flag && c.cprr == cprr)
            {
                return &el;
            }
        }
    }
    return nullptr;
}

AITER_CTYPES_DEFINE_ENTRYPOINT(mla_decode_asm_query,
                               (const char* arch,
                                const char* q_type,
                                const char* kv_type,
                                int num_heads,
                                int nhead_kv,
                                int max_seqlen_q,
                                int persistent,
                                int causal,
                                int has_lse,
                                int has_cprr,
                                int page_size,
                                char* kernel_out,
                                int kernel_out_len,
                                hipStream_t stream),
                               (arch,
                                q_type,
                                kv_type,
                                num_heads,
                                nhead_kv,
                                max_seqlen_q,
                                persistent,
                                causal,
                                has_lse,
                                has_cprr,
                                page_size,
                                kernel_out,
                                kernel_out_len,
                                stream))
{
    (void)stream;
    AITER_CHECK(
        q_type != nullptr && kv_type != nullptr, __func__, ": q_type and kv_type are required");
    const std::string arch_id = (arch == nullptr || arch[0] == '\0') ? get_gpu_arch() : arch;
    const MlaAsmDecodeCfg c   = mla_asm_decode_config(arch_id,
                                                    q_type,
                                                    kv_type,
                                                    num_heads,
                                                    nhead_kv,
                                                    max_seqlen_q,
                                                    persistent != 0,
                                                    causal != 0,
                                                    has_lse != 0,
                                                    has_cprr != 0,
                                                    false,
                                                    page_size);
    if(kernel_out != nullptr && kernel_out_len > 0)
    {
        const size_t n = std::min(c.kernel.size(), static_cast<size_t>(kernel_out_len - 1));
        c.kernel.copy(kernel_out, n);
        kernel_out[n] = '\0';
    }
    return static_cast<int>(c.status) | ((c.gqa & 0xff) << 8) | ((c.qseqlen & 0xff) << 16);
}

AITER_CTYPES_DEFINE_ENTRYPOINT(
    mla_ps1_fp8_asm_query,
    (const char* arch,
     int num_heads,
     int max_seqlen_q,
     int causal,
     int has_lse,
     int has_cprr,
     char* kernel_out,
     int kernel_out_len,
     hipStream_t stream),
    (arch, num_heads, max_seqlen_q, causal, has_lse, has_cprr, kernel_out, kernel_out_len, stream))
{
    (void)stream;
    const std::string arch_id = (arch == nullptr || arch[0] == '\0') ? get_gpu_arch() : arch;
    const int causal_flag     = causal != 0 ? 1 : 0;
    const int cprr            = (has_cprr != 0 && causal_flag) ? 1 : 0;
    const auto* cfg_entry     = mla_ps1_fp8_asm_config(
        arch_id, num_heads, max_seqlen_q, causal_flag, has_lse != 0 ? 1 : 0, cprr, false);
    bool arch_built = cfg_entry != nullptr;
    for(const auto& el : mla_dsl::cfg_mla_dsl)
        arch_built = arch_built || el.first.find(arch_id) == 0;
    const std::string kernel = cfg_entry != nullptr ? cfg_entry->first : std::string();
    if(kernel_out != nullptr && kernel_out_len > 0)
    {
        const size_t n = std::min(kernel.size(), static_cast<size_t>(kernel_out_len - 1));
        kernel.copy(kernel_out, n);
        kernel_out[n] = '\0';
    }
    const MlaAsmStatus status = cfg_entry != nullptr ? MlaAsmStatus::Ok
                                : arch_built         ? MlaAsmStatus::NoKernel
                                                     : MlaAsmStatus::ArchNotBuilt;
    return static_cast<int>(status);
}

#ifdef ASM_DEBUG
// Dump a device tensor's contiguous raw bytes plus a .meta.txt, matching the
// poc_kl dump format (name, dtype, shape, stride, element_size, numel, nbytes,
// layout). Copies device->host first since asm dispatch tensors live on GPU.
static void mla_dump_gfx1250_debug_buffer(const std::string& dump_dir,
                                        const char* name,
                                        const aiter_tensor_t* t)
{
    if(dump_dir.empty() || t == nullptr || t->data_ptr() == nullptr)
    {
        return;
    }
    mkdir(dump_dir.c_str(), 0777);

    const size_t nbytes = t->numel() * t->element_size();
    std::vector<char> host(nbytes);
    if(nbytes > 0)
    {
        hipError_t err = hipMemcpy(host.data(), t->data_ptr(), nbytes, hipMemcpyDeviceToHost);
        if(err != hipSuccess)
        {
            std::printf("[aiter][gfx1250][debug] dump %s: hipMemcpy D2H failed: %s\n",
                        name,
                        hipGetErrorString(err));
            return;
        }
    }

    const std::string bin_path = dump_dir + "/" + name + ".bin";
    if(FILE* bin = std::fopen(bin_path.c_str(), "wb"))
    {
        std::fwrite(host.data(), 1, nbytes, bin);
        std::fclose(bin);
    }
    else
    {
        std::printf("[aiter][gfx1250][debug] failed to open dump file %s\n", bin_path.c_str());
    }

    std::string shape  = "(";
    std::string stride = "(";
    for(int i = 0; i < t->ndim; ++i)
    {
        shape += std::to_string(t->size(i));
        stride += std::to_string(t->stride(i));
        if(i + 1 < t->ndim)
        {
            shape += ",";
            stride += ",";
        }
    }
    shape += ")";
    stride += ")";

    const std::string meta_path = dump_dir + "/" + name + ".meta.txt";
    if(FILE* meta = std::fopen(meta_path.c_str(), "w"))
    {
        std::fprintf(meta, "name=%s\n", name);
        std::fprintf(meta, "dtype=%s\n", AiterDtype_to_str(t->dtype()).c_str());
        std::fprintf(meta, "shape=%s\n", shape.c_str());
        std::fprintf(meta, "stride=%s\n", stride.c_str());
        std::fprintf(meta, "element_size=%zu\n", t->element_size());
        std::fprintf(meta, "numel=%zu\n", t->numel());
        std::fprintf(meta, "nbytes=%zu\n", nbytes);
        std::fprintf(meta, "layout=contiguous raw tensor bytes (device->host copy)\n");
        std::fclose(meta);
    }
}
#endif

static void mla_decode_gfx1250_dispatch(
    aiter_tensor_t* Q,
    aiter_tensor_t* KV,
    aiter_tensor_t* qo_indptr,
    aiter_tensor_t* kv_indptr,
    aiter_tensor_t* kv_page_indices,
    aiter_tensor_t* kv_last_page_lens,
    aiter_tensor_t* num_kv_splits_indptr,
    aiter_tensor_t* work_meta_data,
    aiter_tensor_t* work_indptr,
    aiter_tensor_t* work_info_set,
    int max_seqlen_q,
    int page_size,
    int nhead_kv,
    float softmax_scale,
    aiter_tensor_t* splitData,
    aiter_tensor_t* splitLse,
    aiter_tensor_t* output,
    aiter_tensor_t* lse,
    aiter_tensor_t* q_scale,
    aiter_tensor_t* kv_scale,
    aiter_tensor_t* valid_split_count,
    int use_valid_split_count_reduce,
    int causal,
    int kv_shuffled,
    int kv_indptr_is_token_level,
    hipStream_t stream)
{
    (void)lse;
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK((arch_id == "gfx1250" || arch_id == "gfx1250-strict"), __func__, ": only supports gfx1250, got ", arch_id);

    AITER_CHECK(Q != nullptr && KV != nullptr && qo_indptr != nullptr && kv_indptr != nullptr &&
                    kv_page_indices != nullptr && kv_last_page_lens != nullptr &&
                    splitData != nullptr && splitLse != nullptr && output != nullptr,
                __func__,
                ": required tensor argument is null");
    AITER_CHECK(work_meta_data == nullptr && work_indptr == nullptr && work_info_set == nullptr &&
                    num_kv_splits_indptr != nullptr,
                __func__,
                ": gfx1250 MLA minimal smoke only supports non-persistent decode");
    const bool q_has_supported_layout =
        Q->stride(2) == 1 && Q->stride(1) >= Q->size(2) &&
        Q->stride(0) == Q->size(1) * Q->stride(1);
    AITER_CHECK(q_has_supported_layout,
                __func__,
                ": only support packed Q layout with contiguous head dim and optional padded head stride");
    AITER_CHECK(Q->dtype() == AITER_DTYPE_fp8 && KV->dtype() == AITER_DTYPE_fp8,
                __func__,
                ": only supports fp8/fp8 for minimal smoke");

    const int batch        = qo_indptr->size(0) - 1;
    const int num_heads    = Q->size(1);
    const int gqa_ratio    = num_heads / nhead_kv;
    const int kv_split     = splitData->size(1);
    // Keep the ABI decision in this host dispatch layer: it owns kernel selection
    // and the exact kernarg layout. Every gfx1250 MLA kernel -- qh128 included --
    // is now built from the poc_kl sp3 with DIRECT_PARAM=1, i.e. the 120B packed
    // preload ABI, so there is no longer a legacy exception.
    const bool use_packed_gfx1250_args = true;
    constexpr int bdx      = 128;
    constexpr int bdy      = 1;
    constexpr int bdz      = 1;

    AITER_CHECK(nhead_kv == 1, __func__, ": only support nhead_kv == 1 for minimal smoke");
    const MlaAsmDecodeCfg dcfg = mla_asm_decode_config(arch_id,
                                                       "fp8",
                                                       "fp8",
                                                       num_heads,
                                                       nhead_kv,
                                                       max_seqlen_q,
                                                       false,
                                                       false,
                                                       false,
                                                       false,
                                                       kv_shuffled != 0,
                                                       page_size);
    AITER_CHECK(
        dcfg.status != MlaAsmStatus::RemapReject,
        __func__,
        ": unsupported (gqa_ratio, max_seqlen_q) combo for gfx1250 gfx1250 MLA; got gqa_ratio=",
        gqa_ratio,
        " max_seqlen_q=",
        max_seqlen_q,
        " (supported: gqa8 x qSeqLen{1,2,3,4}, gqa16 x qSeqLen{1,2,4}, gqa32 x qSeqLen1, gqa64 x "
        "qSeqLen1 (shuffled accepts multiple queries), "
        "gqa128 x qSeqLen1)");
    const int sub_Q = kv_shuffled ? 64 : gqa_ratio * max_seqlen_q;
    AITER_CHECK(page_size == 64, __func__, ": only support page_size == 64 for minimal smoke");
    AITER_CHECK(Q->size(2) == 576, __func__, ": only support Q head dim 576 for minimal smoke");
    AITER_CHECK(output->size(2) == 512, __func__, ": only support output head dim 512 for minimal smoke");
    AITER_CHECK(q_scale != nullptr && kv_scale != nullptr,
                __func__,
                ": q_scale and kv_scale are required for fp8 minimal smoke");
    AITER_CHECK(q_scale->dtype() == AITER_DTYPE_fp32 && kv_scale->dtype() == AITER_DTYPE_fp32,
                __func__,
                ": q_scale and kv_scale must be fp32");
    if(use_packed_gfx1250_args)
    {
        AITER_CHECK(valid_split_count != nullptr && valid_split_count->data_ptr() != nullptr,
                    __func__,
                    ": gfx1250 packed MLA requires valid_split_count scratch tensor");
        AITER_CHECK(valid_split_count->dtype() == AITER_DTYPE_i32,
                    __func__,
                    ": valid_split_count must be int32");
        AITER_CHECK(valid_split_count->size(0) >= batch,
                    __func__,
                    ": valid_split_count must have at least batch entries");
    }
    // ABI contract with the gfx1250 .co: with out_16_nosplit==1 the passes==1
    // fast-path writes FINAL bf16 output directly into R. For passes>1, R holds
    // fp32 split partials that Python reduces in stage2. QH64 also uses this
    // mode with one split when LSE is requested: its BF16 epilogue omits LSE.
    const bool fp32_single_split_lse = kv_split == 1 && gqa_ratio == 64 &&
                                       (max_seqlen_q == 1 || kv_shuffled) && lse != nullptr;
    const auto expected_split_dtype = (kv_split == 1 && !fp32_single_split_lse)
                                          ? AITER_DTYPE_bf16 : AITER_DTYPE_fp32;
    AITER_CHECK(splitData->dtype() == expected_split_dtype,
                __func__,
                ": gfx1250 gfx1250 MLA splitData (R) dtype mismatch; expected ",
                AiterDtype_to_str(expected_split_dtype),
                " for kv_split=",
                kv_split,
                ", got ",
                AiterDtype_to_str(splitData->dtype()));
    AITER_CHECK(splitLse->dtype() == AITER_DTYPE_fp32,
                __func__,
                ": gfx1250 gfx1250 MLA requires splitLse to be fp32; got ",
                AiterDtype_to_str(splitLse->dtype()));

    AITER_CHECK(kv_shuffled == 0 || kv_shuffled == 1, __func__, ": kv_shuffled must be 0 or 1");
    if(kv_shuffled)
    {
        AITER_CHECK(gqa_ratio == 64 && max_seqlen_q > 0, __func__,
                    ": kv_shuffled packed dispatch requires gqa64 and positive max_seqlen_q");
        AITER_CHECK(causal == 0 || causal == 1, __func__, ": causal must be 0 or 1");
        AITER_CHECK(Q->stride(1) == 768, __func__,
                    ": kv_shuffled QH64 requires Q head stride 768");
        AITER_CHECK(KV->dim() == 4 && KV->is_contiguous() &&
                        KV->size(3) == 576 && KV->size(1) * KV->size(2) == 64 &&
                        (KV->size(1) == 1 || KV->size(2) == 1) &&
                        KV->stride(0) * KV->element_size() == 64 * 576,
                    __func__, ": kv_shuffled KV requires contiguous page64 storage");
    }

    CFG* config_map = &cfg_mla_asm;
    // The config map is keyed by symbol: one canonical entry handles both
    // runtime causal modes and every query count for shuffled QH64.
    std::string kernelName =
        dcfg.status == MlaAsmStatus::Ok
            ? dcfg.kernel
            : get_heuristic_kernel_mla("fp8",
                                       "fp8",
                                       gqa_ratio,
                                       0,
                                       0,
                                       0,
                                       kv_shuffled ? 1 : max_seqlen_q,
                                       arch_id,
                                       config_map,
                                       0,
                                       0,
                                       kv_shuffled ? 64 : 0,
                                       kv_shuffled);
    AITER_CHECK(!kernelName.empty(), __func__, ": cannot find suitable gfx1250 kernel");

    static SynchronizedCache<std::string_view, AiterAsmKernel> gfx1250_impl_ptr_map;
    AiterAsmKernel* impl_ptr = nullptr;
    auto it                  = config_map->find(kernelName);
    if(it != config_map->end())
    {
        const auto& cfg     = it->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();
        impl_ptr =
            &gfx1250_impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
    {
        AITER_CHECK(false, __func__, " not find kernel ", kernelName);
    }

    // gfx1250 dispatch. All gfx1250 private kernels use the 120B packed-preload
    // ABI from poc_kl/gfx1250/mla/mla_execute_v3_hip.inl; the legacy 288B branch
    // below is kept only for kernels that have not been rebuilt from sp3 yet.
    const int q_elem_size = Q->element_size();
    const int qk_head_dim = Q->size(2);
    // Shuffled QH64 launches a separate workgroup for each query token.
    const int q_seq_lens_kernel = kv_shuffled ? 64 : max_seqlen_q * gqa_ratio;
    const unsigned int stride_Q =
        static_cast<unsigned int>(nhead_kv * q_seq_lens_kernel * qk_head_dim * q_elem_size);
    const unsigned int stride_page = static_cast<unsigned int>(KV->stride(0) * KV->element_size());
    const unsigned int log2_page = static_cast<unsigned int>(log2f(static_cast<float>(page_size)));
    const unsigned int out_16_nosplit = (kv_split == 1 && !fp32_single_split_lse) ? 1 : 0;

    MlaGfx1250KernelArgs legacy_args = {};
    MlaGfx1250PackedKernelArgs packed_args = {};
    void* kernarg_ptr = nullptr;
    size_t arg_size = 0;

    if(!use_packed_gfx1250_args)
    {
        legacy_args.ptr_R = splitData->data_ptr();
        legacy_args.ptr_LSE = splitLse->data_ptr();
        legacy_args.ptr_Q = Q->data_ptr();
        legacy_args.ptr_KV = KV->data_ptr();
        legacy_args.ptr_LTP = kv_indptr->data_ptr();
        legacy_args.ptr_LTD = kv_page_indices->data_ptr();
        legacy_args.ptr_LTL = kv_last_page_lens->data_ptr();
        legacy_args.scalar = softmax_scale;
        legacy_args.q_seq_lens = static_cast<unsigned int>(q_seq_lens_kernel);
        legacy_args.passes = kv_split;
        legacy_args.stride_Q = stride_Q;
        legacy_args.stride_page = stride_page;
        legacy_args.log2_page = log2_page;
        legacy_args.ptr_QTP = qo_indptr->data_ptr();
        legacy_args.ptr_STP = num_kv_splits_indptr->data_ptr();
        legacy_args.out_16_nosplit = out_16_nosplit;
        legacy_args.ptr_QROPE = q_scale->data_ptr();
        legacy_args.ptr_KVROPE = kv_scale->data_ptr();
        kernarg_ptr = &legacy_args;
        arg_size = sizeof(legacy_args);
    }
    else
    {
        packed_args.ptr_R = splitData->data_ptr();
        packed_args.ptr_LSE = splitLse->data_ptr();
        packed_args.ptr_Q = Q->data_ptr();
        packed_args.ptr_KV = KV->data_ptr();
        packed_args.ptr_LTP = kv_indptr->data_ptr();
        packed_args.ptr_LTD = kv_page_indices->data_ptr();
        packed_args.ptr_LTL = kv_last_page_lens->data_ptr();
        packed_args.ptr_QTP = qo_indptr->data_ptr();
        packed_args.ptr_QSCALE = q_scale->data_ptr();
        packed_args.ptr_KVSCALE = kv_scale->data_ptr();
        packed_args.ptr_VALID_SPLIT_COUNT = valid_split_count->data_ptr();
        packed_args.out_16_nosplit = out_16_nosplit;
        packed_args.scalar = softmax_scale;
        packed_args.q_seq_lens = static_cast<unsigned int>(q_seq_lens_kernel);
        packed_args.passes = kv_split;
        packed_args.stride_page = stride_page;
        packed_args.log2_page = log2_page;
        packed_args.stride_Q = stride_Q;
        packed_args.decode_flags =
            (use_valid_split_count_reduce ? MLA_DECODE_VALID_SPLIT_COUNT : 0u) |
            (kv_shuffled && causal ? MLA_DECODE_CAUSAL : 0u) |
            (kv_indptr_is_token_level ? MLA_DECODE_TOKEN_CSR : 0u);
        kernarg_ptr = &packed_args;
        arg_size = sizeof(packed_args);
    }

    // The kernel body covers 64 Q rows per workgroup, so gqa=128 is split across
    // two workgroups along X: the kernel copies the X id into _s_tg_idx (guarded by
    // _s_MQA > 64) and shifts Q by Q_GROUP_PAD_SIZE * tg_idx. Z is the plain KV
    // split id in every case -- it must not carry the head half as well.
    const int gdx = kv_shuffled ? max_seqlen_q :
        ((gqa_ratio == 128) ? 2 : (max_seqlen_q * gqa_ratio + sub_Q - 1) / sub_Q);
    const int gdy = batch;
    const int gdz = kv_split;

#ifdef ASM_DEBUG
    std::printf("[aiter][gfx1250][debug] kernelName=%s\n", kernelName.c_str());
    if(it != config_map->end())
    {
        const auto& cfg = it->second;
        std::printf("[aiter][gfx1250][debug] knl_name=%s co_name=%s\n",
                    cfg.knl_name.c_str(),
                    cfg.co_name.c_str());
    }
    std::printf("[aiter][gfx1250][debug] inputs: arch=%s batch=%d num_heads=%d nhead_kv=%d "
                "gqa_ratio=%d max_seqlen_q=%d page_size=%d qk_head_dim=%d q_elem_size=%d "
                "kv_split=%d softmax_scale=%g kv_shuffled=%d\n",
                arch_id.c_str(),
                batch,
                num_heads,
                nhead_kv,
                gqa_ratio,
                max_seqlen_q,
                page_size,
                qk_head_dim,
                q_elem_size,
                kv_split,
                softmax_scale,
                kv_shuffled);
    std::printf("[aiter][gfx1250][debug] tensor shapes: Q=(%ld,%ld,%ld) KV=(%ld,%ld,%ld,%ld) "
                "splitData=(%ld,%ld,%ld,%ld) splitLse=(%ld,%ld,%ld,%ld) output=(%ld,%ld,%ld)\n",
                Q->size(0),
                Q->size(1),
                Q->size(2),
                KV->size(0),
                KV->size(1),
                KV->size(2),
                KV->size(3),
                splitData->size(0),
                splitData->size(1),
                splitData->size(2),
                splitData->size(3),
                splitLse->size(0),
                splitLse->size(1),
                splitLse->size(2),
                splitLse->size(3),
                output->size(0),
                output->size(1),
                output->size(2));
    std::printf("[aiter][gfx1250][debug] tensor strides: Q=(%ld,%ld,%ld) KV=(%ld,%ld,%ld,%ld) "
                "splitData=(%ld,%ld,%ld,%ld) splitLse=(%ld,%ld,%ld,%ld) output=(%ld,%ld,%ld)\n",
                Q->stride(0),
                Q->stride(1),
                Q->stride(2),
                KV->stride(0),
                KV->stride(1),
                KV->stride(2),
                KV->stride(3),
                splitData->stride(0),
                splitData->stride(1),
                splitData->stride(2),
                splitData->stride(3),
                splitLse->stride(0),
                splitLse->stride(1),
                splitLse->stride(2),
                splitLse->stride(3),
                output->stride(0),
                output->stride(1),
                output->stride(2));
    std::printf("[aiter][gfx1250][debug] ABI=%s arg_size=%zu\n",
                use_packed_gfx1250_args ? "packed-120B" : "legacy-288B-qh128",
                arg_size);
    std::printf("[aiter][gfx1250][debug] ptrs: R=%p LSE=%p Q=%p KV=%p LTP=%p LTD=%p LTL=%p "
                "QTP=%p QSCALE=%p KVSCALE=%p VSC=%p output=%p final_lse=%p stream=%p\n",
                splitData->data_ptr(),
                splitLse->data_ptr(),
                Q->data_ptr(),
                KV->data_ptr(),
                kv_indptr->data_ptr(),
                kv_page_indices->data_ptr(),
                kv_last_page_lens->data_ptr(),
                qo_indptr->data_ptr(),
                q_scale->data_ptr(),
                kv_scale->data_ptr(),
                valid_split_count == nullptr ? nullptr : valid_split_count->data_ptr(),
                output->data_ptr(),
                lse == nullptr ? nullptr : lse->data_ptr(),
                stream);
    std::printf("[aiter][gfx1250][debug] kernargs: scalar=%g q_seq_lens=%u passes=%u "
                "stride_Q=%u stride_page=%u log2_page=%u out_16_nosplit=%u decode_flags=%u\n",
                softmax_scale,
                static_cast<unsigned int>(q_seq_lens_kernel),
                static_cast<unsigned int>(kv_split),
                stride_Q,
                stride_page,
                log2_page,
                out_16_nosplit,
                use_packed_gfx1250_args ? packed_args.decode_flags : 0u);
    std::printf("[aiter][gfx1250][debug] launch: grid=(%d,%d,%d) block=(%d,%d,%d)\n",
                gdx,
                gdy,
                gdz,
                bdx,
                bdy,
                bdz);
    const char* skip_kernel_env = std::getenv("AITER_MLA_DEBUG_SKIP_KERNEL");
    const bool skip_kernel =
        skip_kernel_env != nullptr && skip_kernel_env[0] != '\0' &&
        !(skip_kernel_env[0] == '0' && skip_kernel_env[1] == '\0');
    if(skip_kernel)
    {
        std::printf("[aiter][gfx1250][debug] skipping kernel launch because AITER_MLA_DEBUG_SKIP_KERNEL=%s\n",
                    skip_kernel_env);
    }
    else
    {
        std::printf("[aiter][gfx1250][debug] launching kernel.\n");
    }
    std::fflush(stdout);
#endif

#ifdef ASM_DEBUG
    if(!skip_kernel)
    {
#endif
    impl_ptr->launch_kernel({kernarg_ptr, &arg_size, gdx, gdy, gdz, bdx, bdy, bdz, stream});
#ifdef ASM_DEBUG
        hipError_t launch_status = hipGetLastError();
        std::printf("[aiter][gfx1250][debug] after launch enqueue: hipGetLastError=%s (%d)\n",
                    hipGetErrorString(launch_status),
                    static_cast<int>(launch_status));
        std::printf("[aiter][gfx1250][debug] before hipDeviceSynchronize after stage1 launch.\n");
        std::fflush(stdout);
        hipError_t sync_status = hipDeviceSynchronize();
        std::printf("[aiter][gfx1250][debug] after hipDeviceSynchronize: status=%s (%d)\n",
                    hipGetErrorString(sync_status),
                    static_cast<int>(sync_status));
        std::fflush(stdout);
    }

    // Stage1 raw buffer dump (the buffers the asm kernel consumes/produces).
    // Runtime-gated by AITER_MLA_DEBUG_DUMP_DIR and dumped after the kernel
    // finished so splitData/splitLse hold real results. Matches the poc_kl
    // dump set in mla_execute_v3_hip.inl. Python-only output/final_lse and
    // token-level kv_indptr are still dumped from aiter/mla.py.
    const char* dump_env = std::getenv("AITER_MLA_DEBUG_DUMP_DIR");
    if(dump_env != nullptr && dump_env[0] != '\0')
    {
        const std::string dump_dir(dump_env);
        mla_dump_gfx1250_debug_buffer(dump_dir, "q", Q);
        mla_dump_gfx1250_debug_buffer(dump_dir, "kv_buffer", KV);
        mla_dump_gfx1250_debug_buffer(dump_dir, "qo_indptr", qo_indptr);
        mla_dump_gfx1250_debug_buffer(dump_dir, "kv_indptr", kv_indptr);
        mla_dump_gfx1250_debug_buffer(dump_dir, "kv_page_indices", kv_page_indices);
        mla_dump_gfx1250_debug_buffer(dump_dir, "kv_last_page_lens", kv_last_page_lens);
        mla_dump_gfx1250_debug_buffer(dump_dir, "num_kv_splits_indptr", num_kv_splits_indptr);
        mla_dump_gfx1250_debug_buffer(dump_dir, "q_scale", q_scale);
        mla_dump_gfx1250_debug_buffer(dump_dir, "kv_scale", kv_scale);
        if(!skip_kernel)
        {
            mla_dump_gfx1250_debug_buffer(dump_dir, "splitData", splitData);
            mla_dump_gfx1250_debug_buffer(dump_dir, "splitLse", splitLse);
        }
        std::printf("[aiter][gfx1250][debug] dumped raw stage1 buffers to %s\n", dump_dir.c_str());
        std::fflush(stdout);
    }
#endif
}

// Bridged: an exception crossing extern "C" would terminate the process.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    mla_decode_stage1_asm_fwd,
    (aiter_tensor_t* Q,                    //   [num_seqs, num_heads, head_size]
    aiter_tensor_t* KV,                   //   [num_page, page_size, num_kv_heads, head_size] or [num_page, page_size*(nhead_kv*(kv_lora_rank+scale_dim+qk_rope_head_dim))]
    aiter_tensor_t* qo_indptr,            //   [batch_size+1]
    aiter_tensor_t* kv_indptr,            //   [batch_size+1]
    aiter_tensor_t* kv_page_indices,      //   [num_page_used]
    aiter_tensor_t* kv_last_page_lens,    //   [batch_size]
    aiter_tensor_t* num_kv_splits_indptr, //   metadata (nullable)
    aiter_tensor_t* work_meta_data,       //   metadata addr (nullable)
    aiter_tensor_t* work_indptr,          //   metadata (nullable)
    aiter_tensor_t* work_info_set,        //   [batch_size+1] (nullable)
    int max_seqlen_q,
    int page_size,
    int nhead_kv,
    float softmax_scale,
    // following are output
    aiter_tensor_t* splitData,            //   [batch_size, num_kv_splits, num_heads, v_head_dim]
    aiter_tensor_t* splitLse,             //   [batch_size, num_kv_splits, num_heads,  1]
    aiter_tensor_t* output,               //   [batch_size, num_heads, v_head_dim]
    aiter_tensor_t* lse,                  //   [batch_size, num_heads] (nullable)
    aiter_tensor_t* q_scale,              //   [1] (nullable)
    aiter_tensor_t* kv_scale,             //   [1] (nullable)
    aiter_tensor_t* g_kv_indptr,          //   [batch_size+1] GLOBAL kv_indptr for round-robin CP (nullable)
    int cp_world_size,                    //   round-robin CP world size (1 == disabled)
    int cp_rank,                          //   round-robin CP rank id
    aiter_tensor_t* valid_split_count,    //   [batch_size] scratch for packed gfx1250 kernels (nullable)
    int use_valid_split_count_reduce,     //   enable packed-kernel valid split count writeback/reduce
    int causal,                           //   apply the causal mask across the max_seqlen_q query tokens
    int kv_shuffled,                      //   QH64 page64 shuffled storage (packed CSR ABI)
    int kv_indptr_is_token_level,          //   QH64 shuffled token indptr and page64 slot IDs
    hipStream_t stream),
    (Q, KV, qo_indptr, kv_indptr, kv_page_indices, kv_last_page_lens, num_kv_splits_indptr, work_meta_data, work_indptr, work_info_set, max_seqlen_q, page_size, nhead_kv, softmax_scale, splitData, splitLse, output, lse, q_scale, kv_scale, g_kv_indptr, cp_world_size, cp_rank, valid_split_count, use_valid_split_count_reduce, causal, kv_shuffled, kv_indptr_is_token_level, stream))
{
    AITER_CHECK(kv_indptr_is_token_level == 0 || kv_indptr_is_token_level == 1,
                __func__, ": kv_indptr_is_token_level must be 0 or 1");
    if(kv_indptr_is_token_level)
    {
        AITER_CHECK(kv_shuffled == 1 && Q != nullptr && Q->dim() == 3 &&
                        Q->size(1) == 64 && nhead_kv == 1 && page_size == 64 &&
                        max_seqlen_q > 0 && num_kv_splits_indptr != nullptr &&
                        work_meta_data == nullptr && work_indptr == nullptr &&
                        work_info_set == nullptr,
                    __func__, ": token CSR requires non-persistent kv_shuffled QH64 page64");
    }
    if(kv_shuffled)
    {
        AITER_CHECK(Q != nullptr && Q->dim() == 3 && qo_indptr != nullptr &&
                        kv_indptr != nullptr && kv_page_indices != nullptr &&
                        kv_last_page_lens != nullptr && splitData != nullptr && nhead_kv == 1,
                    __func__, ": kv_shuffled QH64 requires Q and CSR metadata");
        AITER_CHECK(cp_world_size == 1 && cp_rank == 0 && g_kv_indptr == nullptr,
                    __func__, ": kv_shuffled QH64 does not support context parallelism");
    }
    int batch           = qo_indptr->size(0) - 1;
    int num_heads       = Q->size(1);
    int head_size       = Q->size(2);
    int num_kv_heads    = nhead_kv;
    int kv_split        = splitData->size(1);
    const int gqa_ratio = num_heads / num_kv_heads;

    bool persistent = (num_kv_splits_indptr == nullptr);

    const HipDeviceGuard device_guard(Q->device_id);

    std::string arch_id = get_gpu_arch();
    if((arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
    {
        // The gfx1250 kernels have no global KV positions, so round-robin CP
        // would run unmasked; mla_asm_decode_config reports it as NoKernel.
        AITER_CHECK(g_kv_indptr == nullptr || g_kv_indptr->data_ptr() == nullptr,
                    __func__,
                    ": gfx1250 MLA does not support round-robin context parallel (g_kv_indptr)");
        return mla_decode_gfx1250_dispatch(Q,
                                         KV,
                                         qo_indptr,
                                         kv_indptr,
                                         kv_page_indices,
                                         kv_last_page_lens,
                                         num_kv_splits_indptr,
                                         work_meta_data,
                                         work_indptr,
                                         work_info_set,
                                         max_seqlen_q,
                                         page_size,
                                         nhead_kv,
                                         softmax_scale,
                                         splitData,
                                         splitLse,
                                         output,
                                         lse,
                                         q_scale,
                                         kv_scale,
                                         valid_split_count,
                                         use_valid_split_count_reduce,
                                         causal,
                                         kv_shuffled,
                                         kv_indptr_is_token_level,
                                         stream);
    }

    AITER_CHECK(kv_shuffled == 0, __func__, ": kv_shuffled requires gfx1250");

    int stride_Q       = Q->stride(0) * Q->element_size() * max_seqlen_q;
    int stride_Page    = KV->stride(0) * KV->element_size();
    uint32_t log2_page = (uint32_t)log2f(page_size);

    KernelArgs args = {};
    size_t arg_size  = sizeof(args);
    args.ptr_R       = splitData->data_ptr();
    args.ptr_LSE     = splitLse->data_ptr();
    args.ptr_Q       = Q->data_ptr();
    args.ptr_KV      = KV->data_ptr();
    args.ptr_LTP     = kv_indptr->data_ptr();
    args.ptr_LTD     = kv_page_indices->data_ptr();
    args.ptr_LTL     = kv_last_page_lens->data_ptr();
    args.ptr_QTP     = qo_indptr->data_ptr();
    args.scalar      = softmax_scale;
    args.s_kv_split  = kv_split;
    args.s_Q_Bs      =  stride_Q;
    args.s_Bs        = stride_Page;
    args.s_log2_plen = log2_page;
    args.ptr_LSEP = nullptr;
    if (lse != nullptr)
    {
        args.ptr_LSEP = lse->data_ptr();
    }

    // round-robin context-parallel inputs (no-op when cp_world_size <= 1)
    args.ptr_GKVTP       = (g_kv_indptr != nullptr) ? g_kv_indptr->data_ptr() : nullptr;
    args.s_cp_world_size = (cp_world_size > 0) ? (unsigned int)cp_world_size : 1u;
    args.s_cp_rank       = (cp_rank >= 0) ? (unsigned int)cp_rank : 0u;
    if (args.ptr_GKVTP != nullptr)
    {
        AITER_CHECK(cp_world_size > 0,
                    __func__, ": cp_world_size must be > 0 when g_kv_indptr is provided");
        AITER_CHECK(cp_rank >= 0 && cp_rank < cp_world_size,
                    __func__, ": cp_rank must be in [0, cp_world_size) when g_kv_indptr is provided");
    }
    if (persistent)
    {
        args.out_16_nosplit = kv_split;
        args.ptr_RP = output->data_ptr();

        if (work_meta_data != nullptr)
        {
            args.ptr_STP = work_meta_data->data_ptr();
        }
        else
        {
            AITER_CHECK(work_indptr != nullptr && work_info_set != nullptr,
                        __func__, ": work_indptr and work_info_set must be provided");
            AITER_CHECK(work_indptr->data_ptr() != nullptr && work_info_set->data_ptr() != nullptr,
                        __func__, ": work_indptr and work_info_set data_ptr must not be null");

            uint64_t* persistent_meta_data = new uint64_t[10];
            persistent_meta_data[0] = (uint64_t)work_indptr->data_ptr();
            persistent_meta_data[1] = (uint64_t)work_info_set->data_ptr();
            uint32_t* dev_PS_META_DATA;

            unsigned long buf_size_META = 10 * sizeof(uint64_t);
            hipMalloc(&dev_PS_META_DATA, buf_size_META);
            hipMemcpy(dev_PS_META_DATA, persistent_meta_data, buf_size_META, hipMemcpyHostToDevice);

            args.ptr_STP = dev_PS_META_DATA;
        }
    }
    else
    {
        // nsplit==1: kernel must use bf16 R_write (logits may alias final output o)
        args.out_16_nosplit = (kv_split == 1) ? 1 : 0;
        args.ptr_RP = nullptr;
        args.ptr_STP = num_kv_splits_indptr->data_ptr();
    }

    // std::cout << "mla args" << std::endl;
    // std::cout << "ptr_R: " << args.ptr_R << std::endl;
    // std::cout << "ptr_LSE: " << args.ptr_LSE << std::endl;
    // std::cout << "ptr_Q: " << args.ptr_Q << std::endl;
    // std::cout << "ptr_KV: " << args.ptr_KV << std::endl;
    // std::cout << "ptr_LTP: " << args.ptr_LTP << std::endl;
    // std::cout << "ptr_LTD: " << args.ptr_LTD << std::endl;
    // std::cout << "ptr_LTL: " << args.ptr_LTL << std::endl;
    // std::cout << "scalar: " << args.scalar << std::endl;
    // std::cout << "s_MQA: " << args.s_MQA << std::endl;
    // std::cout << "s_kv_split: " << args.s_kv_split << std::endl;
    // std::cout << "s_Q_Bs: " << args.s_Q_Bs << std::endl;
    // std::cout << "s_Bs: " << args.s_Bs << std::endl;
    // std::cout << "s_log2_plen: " << args.s_log2_plen << std::endl;
    // std::cout << "ptr_RP: " << args.ptr_RP << std::endl;
    // std::cout << "ptr_QTP: " << args.ptr_QTP << std::endl;
    // std::cout << "ptr_STP: " << args.ptr_STP << std::endl;
    // std::cout << "out_16_nosplit: " << args.out_16_nosplit << std::endl;
    // std::cout << "ptr_LSEP: " << args.ptr_LSEP << std::endl;

    AITER_CHECK(Q->is_contiguous(), __func__, ":only support Q.is_contiguous() for now");
    AITER_CHECK(num_kv_heads == 1, __func__, ":only support num_kv_heads==1 for now");

    auto q_dtype = Q->dtype();
    auto kv_dtype = KV->dtype();

    if (kv_dtype != AITER_DTYPE_i8 && kv_dtype != AITER_DTYPE_u8) {
        AITER_CHECK(head_size == KV->size(3), __func__, ":only support head_size == KV.size(3) for now");
    } else {
        // The byte kernel is given the page stride but no inner stride, so each page's
        // page_size * 656 bytes must be dense.
        AITER_CHECK(KV->dim() == 2 && KV->size(1) == int64_t(page_size) * 656 && KV->stride(1) == 1,
                    __func__,
                    ": byte KV must be [num_page, page_size * 656] with contiguous pages (512 fp8 latent + "
                    "4 fp32 scales + 64 bf16 RoPE per token), got a ", KV->dim(), "-D KV with size(1) ",
                    KV->size(1), " and stride(1) ", KV->stride(1), " for page_size ", page_size);
    }
    // The decode kernels are built for DeepSeek's MLA row (512 latent + 64 RoPE) and take
    // no head size, so a narrower row is read past its end instead of being rejected.
    AITER_CHECK(head_size == 576, __func__,
                ": only support 576-element MLA rows (kv_lora_rank 512 + qk_rope_head_dim 64), got head_size ",
                head_size);
    AITER_CHECK(output->size(2) == 512, __func__,
                ": only support v_head_dim 512, got ", output->size(2));
    AITER_CHECK(splitData->size(3) == 512, __func__,
                ": only support splitData with v_head_dim 512, got ", splitData->size(3));
    
    if(q_dtype == AITER_DTYPE_fp8)
    {
        AITER_CHECK(q_scale != nullptr && kv_scale != nullptr,
                    __func__, ": fp8 Q requires q_scale and kv_scale");
        AITER_CHECK(q_scale->data_ptr() != nullptr && kv_scale->data_ptr() != nullptr,
                    __func__, ": q_scale and kv_scale data_ptr must not be null");
        args.ptr_QSCALE  = q_scale->data_ptr();
        args.ptr_KVSCALE = kv_scale->data_ptr();
    }
    else if(kv_dtype == AITER_DTYPE_fp8 && kv_scale != nullptr)
    {
        AITER_CHECK(kv_scale->data_ptr() != nullptr,
                    __func__, ": kv_scale data_ptr must not be null");
        args.ptr_KVSCALE = kv_scale->data_ptr();
    }

    // Determine data types
    std::string q_type, kv_type;
    if(q_dtype == AITER_DTYPE_bf16)
        q_type = "bf16";
    else if(q_dtype == AITER_DTYPE_fp8)
        q_type = "fp8";
    else
        AITER_CHECK(false, __func__, ": unsupport Q dtype:", AiterDtype_to_str(q_dtype));

    if(kv_dtype == AITER_DTYPE_bf16)
        kv_type = "bf16";
    else if(kv_dtype == AITER_DTYPE_fp8)
        kv_type = "fp8";
    else if(kv_dtype == AITER_DTYPE_i8 || kv_dtype == AITER_DTYPE_u8)
        kv_type = "byte";
    else
        AITER_CHECK(false, __func__, ": unsupport KV dtype:", AiterDtype_to_str(kv_dtype));

    // Get kernel using config dispatch
    CFG* config_map = &cfg_mla_asm;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    
    int prefill = 0; // decode stage
    const MlaAsmDecodeCfg dcfg =
        mla_asm_decode_config(arch_id,
                              q_type,
                              kv_type,
                              num_heads,
                              num_kv_heads,
                              max_seqlen_q,
                              persistent,
                              causal != 0,
                              lse != nullptr,
                              g_kv_indptr != nullptr && g_kv_indptr->data_ptr() != nullptr);
    AITER_CHECK(dcfg.status != MlaAsmStatus::RemapReject, __func__, dcfg.reason);
    AITER_CHECK(
        dcfg.max_q_x_kv_split == 0 || kv_split == 1 ||
            (int64_t)Q->size(0) * kv_split <= dcfg.max_q_x_kv_split,
        __func__,
        ": fp8/fp8 gqa_ratio=64 with kv_split>1 requires total_q * kv_split <= 32768, got total_q=",
        Q->size(0),
        " kv_split=",
        kv_split);
    args.s_MQA             = dcfg.s_mqa;
    const int sub_Q        = dcfg.sub_q;
    std::string kernelName = dcfg.status == MlaAsmStatus::Ok
                                 ? dcfg.kernel
                                 : get_heuristic_kernel_mla(q_type,
                                                            kv_type,
                                                            dcfg.gqa,
                                                            dcfg.ps,
                                                            prefill,
                                                            dcfg.causal,
                                                            dcfg.qseqlen,
                                                            arch_id,
                                                            config_map,
                                                            dcfg.lse,
                                                            dcfg.cprr);
    
    AiterAsmKernel* impl_ptr = nullptr;
    
    auto it = config_map->find(kernelName);
    if(it != config_map->end())
    {
        const auto& cfg     = it->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();

        impl_ptr =
            &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
        AITER_CHECK(false, __func__, " not find kernel ", kernelName);

    AITER_CHECK(impl_ptr != nullptr, __func__,
        ": unsupport current data type or shape. please refer to asm_mla.cu");

    int bdx = 256;
    int gdx = (max_seqlen_q * gqa_ratio + sub_Q - 1) / sub_Q;
    int gdy = batch;
    int gdz = kv_split;

    if(persistent)
    {
        gdx = work_indptr->size(0) - 1;
        gdy = 1;
        gdz = 1;
    }

    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             gdx,       // gdx
                             gdy,       // gdy
                             gdz,       // gdz
                             256,       // bdx: 4 wv64
                             1,         // bdy
                             1,         // bdz
                             stream});
}

struct __attribute__((packed)) PsKernelArgs
{
    void *ptr_Q;
    p2 _p0;
    void *ptr_K;
    p2 _p1;
    void *ptr_V;
    p2 _p2;
    void *ptr_O;
    p2 _p3;
    void *ptr_PartialO;
    p2 _p4;
    void *ptr_PartialLSE;
    p2 _p5;
    void *ptr_WorkIndptr;
    p2 _p6;
    void *ptr_WorkInfo;
    p2 _p7;
    void *ptr_QOIndptr;
    p2 _p8;
    void *ptr_KVIndptr;
    p2 _p9;
    void *ptr_KVPageIndices;
    p2 _p10;
    void *ptr_QScale;
    p2 _p11;
    void *ptr_KScale;
    p2 _p12;
    void *ptr_VScale;
    p2 _p13;
    float scalar;
    p3 _p14;
    unsigned int num_q_tokens;
    p3 _p15;
    unsigned int num_head_q;
    p3 _p16;
    unsigned int num_page;
    p3 _p17;
    unsigned int num_used_page;
    p3 _p18;
};


// Bridged: an exception crossing extern "C" would terminate the process.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    mla_prefill_ps_asm_fwd,
    (aiter_tensor_t* Q,                    //  [num_seqs, num_q_heads, qk_hetad_size], fp8
    aiter_tensor_t* K,                    //   [num_page, num_kv_heads, qk_head_size], fp8
    aiter_tensor_t* V,                    //   [num_page, num_kv_heads, v_head_size], fp8
    aiter_tensor_t* qo_indptr,            //   [batch_size+1], int
    aiter_tensor_t* kv_indptr,            //   [batch_size+1], int
    aiter_tensor_t* kv_page_indices,      //   [num_page_used], int
    aiter_tensor_t* work_indptr,          //   [available_tgs+1], int (nullable)
    aiter_tensor_t* work_info_set,        //   [max_works], int (nullable)
    int max_seqlen_q,
    float softmax_scale,
    int is_causal,
    aiter_tensor_t* splitData,            //   [num_q_heads, num_seqs, max_kv_split, v_head_dim], fp32
    aiter_tensor_t* splitLse,             //   [num_q_heads, num_seqs, max_kv_split,  1], fp32
    aiter_tensor_t* output,               //   [num_seqs, num_q_heads, v_head_dim], bf16
    aiter_tensor_t* q_scale,              //   fp32, scalar (nullable)
    aiter_tensor_t* k_scale,              //   fp32, scalar (nullable)
    aiter_tensor_t* v_scale,              //   fp32, scalar (nullable)
    hipStream_t stream),
    (Q, K, V, qo_indptr, kv_indptr, kv_page_indices, work_indptr, work_info_set, max_seqlen_q, softmax_scale, is_causal, splitData, splitLse, output, q_scale, k_scale, v_scale, stream))
{
    int num_q_tokens  = Q->size(0);
    int num_head_q    = Q->size(1);
    int num_page      = K->size(0);
    int num_kv_heads  = K->size(1);
    int num_used_page = kv_page_indices->size(0);
    int available_tgs = 1;
    const int gqa_ratio = num_head_q / num_kv_heads;

    const HipDeviceGuard device_guard(Q->device_id);

    PsKernelArgs args;
    size_t arg_size = sizeof(args);
    
    float k_scalar = softmax_scale;
    
    args.ptr_Q             = Q->data_ptr();
    args.ptr_K             = K->data_ptr();
    args.ptr_V             = V->data_ptr();
    args.ptr_O             = output->data_ptr();
    args.ptr_PartialO      = splitData->data_ptr();
    args.ptr_PartialLSE    = splitLse->data_ptr();
    args.ptr_WorkIndptr    = work_indptr != nullptr ? work_indptr->data_ptr() : nullptr;
    args.ptr_WorkInfo      = work_info_set != nullptr ? work_info_set->data_ptr() : nullptr;
    args.ptr_QOIndptr      = qo_indptr->data_ptr();
    args.ptr_KVIndptr      = kv_indptr->data_ptr();
    args.ptr_KVPageIndices = kv_page_indices->data_ptr();
    args.ptr_QScale        = q_scale != nullptr ? q_scale->data_ptr() : nullptr;
    args.ptr_KScale        = k_scale != nullptr ? k_scale->data_ptr() : nullptr;
    args.ptr_VScale        = v_scale != nullptr ? v_scale->data_ptr() : nullptr;
    args.scalar            = k_scalar;
    args.num_q_tokens      = num_q_tokens;
    args.num_head_q        = num_head_q;
    args.num_page          = num_page;
    args.num_used_page     = num_used_page;
    
    auto q_dtype = Q->dtype();
    auto k_dtype = K->dtype();

    std::string q_type, k_type;
    if(q_dtype == AITER_DTYPE_fp8)
        q_type = "fp8";
    else
        AITER_CHECK(false, __func__, ": unsupport Q dtype:", AiterDtype_to_str(q_dtype));

    if(k_dtype == AITER_DTYPE_fp8)
        k_type = "fp8";
    else
        AITER_CHECK(false, __func__, ": unsupport K dtype:", AiterDtype_to_str(k_dtype));

    std::string arch_id = get_gpu_arch();
    if(arch_id == "gfx942"){
        AITER_CHECK(false, __func__, ": fp8 mla persistent prefill is not supported on gfx942");
    }
    CFG* config_map = &cfg_mla_asm;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    
    int ps = 1; // ps_prefill always uses persistent scheduling
    int prefill = 1; // prefill stage
    int causal_flag = is_causal ? 1 : 0;
    int qseqlen = 0; // not used for prefill
    
    std::string kernelName = get_heuristic_kernel_mla(q_type, k_type, gqa_ratio, ps, prefill, causal_flag, qseqlen, arch_id, config_map);
    
    AITER_CHECK(!kernelName.empty(), __func__, ": cannot find suitable kernel");
    
    AiterAsmKernel* impl_ptr = nullptr;
    int wave_per_tg = 8;
    
    auto it = config_map->find(kernelName);
    if(it != config_map->end())
    {
        const auto& cfg     = it->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();

        impl_ptr =
            &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
        AITER_CHECK(false, __func__, " not find kernel ", kernelName);
    
    int block_size_x = wave_per_tg * 64;
    int grid_size_x = work_indptr->size(0) - 1;
    
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             grid_size_x,  // gdx
                             1,            // gdy
                             1,            // gdz
                             block_size_x, // bdx
                             1,            // bdy
                             1,            // bdz
                             stream});
}


// Bridged: an exception crossing extern "C" would terminate the process.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    mla_prefill_asm_fwd,
    (aiter_tensor_t* Q,                    //   [num_seqs, num_heads, head_size]
    aiter_tensor_t* KV,                   //   [num_page, page_size, num_kv_heads, head_size]
    aiter_tensor_t* qo_indptr,            //   [batch_size+1]
    aiter_tensor_t* kv_indptr,            //   [batch_size+1]
    aiter_tensor_t* kv_page_indices,      //   [num_page_used]
    aiter_tensor_t* kv_last_page_lens,    //   [batch_size]
    int max_seqlen_q,
    float softmax_scale,
    aiter_tensor_t* splitData,            //   [batch_size, num_kv_splits, num_heads, v_head_dim]
    aiter_tensor_t* splitLse,             //   [batch_size, num_kv_splits, num_heads,  1]
    hipStream_t stream),
    (Q, KV, qo_indptr, kv_indptr, kv_page_indices, kv_last_page_lens, max_seqlen_q, softmax_scale, splitData, splitLse, stream))
{
    int sub_Q           = 128;
    int batch           = kv_indptr->size(0) - 1;
    int num_heads       = Q->size(1);
    int head_size       = Q->size(2);
    int page_size       = KV->size(1);
    int num_kv_heads    = KV->size(2);
    int kv_split        = splitData->size(1);
    const int gqa_ratio = num_heads / num_kv_heads;

    const HipDeviceGuard device_guard(Q->device_id);

    int stride_Q       = Q->stride(0) * Q->element_size();
    int stride_Page    = KV->stride(0) * KV->element_size();
    uint32_t log2_page = (uint32_t)log2f(page_size);

    KernelArgs args;
    size_t arg_size  = sizeof(args);
    args.ptr_R       = splitData->data_ptr();
    args.ptr_LSE     = splitLse->data_ptr();
    args.ptr_Q       = Q->data_ptr();
    args.ptr_KV      = KV->data_ptr();
    args.ptr_LTP     = kv_indptr->data_ptr();
    args.ptr_LTD     = kv_page_indices->data_ptr();
    args.ptr_LTL     = kv_last_page_lens->data_ptr();
    args.ptr_QTP     = qo_indptr->data_ptr();
    args.scalar      = softmax_scale;
    args.s_MQA       = gqa_ratio;
    args.s_kv_split  = kv_split;
    args.s_Q_Bs      = stride_Q;
    args.s_Bs        = stride_Page;
    args.s_log2_plen = log2_page;

    AITER_CHECK(Q->is_contiguous(), __func__, ":only support Q.is_contiguous() for now");
    AITER_CHECK(gqa_ratio == 16 || gqa_ratio == 128,
                __func__,
                ":only support num_q_heads/num_kv_heads==16 or 128 for now");
    AITER_CHECK(num_kv_heads == 1, __func__, ":only support num_kv_heads==1 for now");
    AITER_CHECK(head_size == KV->size(3), __func__, ":only support head_size == KV.size(3) for now");
    
    auto q_dtype = Q->dtype();
    auto kv_dtype = KV->dtype();

    std::string q_type, kv_type;
    if(q_dtype == AITER_DTYPE_bf16)
        q_type = "bf16";
    else 
        AITER_CHECK(false, __func__, ": unsupport Q dtype:", AiterDtype_to_str(q_dtype));

    if(kv_dtype == AITER_DTYPE_bf16)
        kv_type = "bf16";
    else
        AITER_CHECK(false, __func__, ": unsupport KV dtype:", AiterDtype_to_str(kv_dtype));

    std::string arch_id = get_gpu_arch();
    CFG* config_map = &cfg_mla_asm;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    
    int ps = 0; // prefill without persistent scheduling
    int prefill = 1; // prefill stage
    int causal_flag = 0;
    int qseqlen = 0;
    std::string kernelName = get_heuristic_kernel_mla(q_type, kv_type, gqa_ratio, ps, prefill, causal_flag, qseqlen, arch_id, config_map);
    
    AITER_CHECK(!kernelName.empty(), __func__, ": cannot find suitable kernel");
    
    AiterAsmKernel* impl_ptr = nullptr;
    
    auto it = config_map->find(kernelName);
    if(it != config_map->end())
    {
        const auto& cfg     = it->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();

        impl_ptr =
            &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
        AITER_CHECK(false, __func__, " not find kernel ", kernelName);

    AITER_CHECK(impl_ptr != nullptr, __func__, ": unsupport current Q_type:", AiterDtype_to_str(q_dtype));
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             (max_seqlen_q * gqa_ratio + sub_Q - 1) / sub_Q, // gdx
                             batch,                                          // gdy
                             kv_split,                                       // gdz
                             256,                                            // bdx: 4 wv64
                             1,                                              // bdy
                             1,                                              // bdz
                             stream});
}

// Kernel arguments of the persistent page-size-1 FP8 decode stage 1 exported
// from FlyDSL (hsa/gfx1250/mla_dsl/mla_dsl.csv). The layout is the code object's
// amdhsa.kernels .args list; the offsets below pin it.
struct __attribute__((packed)) MlaPs1Fp8KernelArgs
{
    void* ptr_r;
    void* ptr_lse;
    void* ptr_final;
    void* ptr_final_lse;
    void* ptr_q;
    void* ptr_kv;
    void* kv_page_indices;
    void* work_indptr;
    void* work_info_set;
    void* q_scale;
    void* kv_scale;
    float softmax_scale;
    int num_pages;
    int num_page_indices;
    unsigned int _pad0;
    void* qo_indptr;
    void* kv_indptr;
    void* g_kv_indptr;
    int cp_world_size;
    int cp_rank;
};
static_assert(offsetof(MlaPs1Fp8KernelArgs, softmax_scale) == 88, "mla_ps1 kernarg layout");
static_assert(offsetof(MlaPs1Fp8KernelArgs, qo_indptr) == 104, "mla_ps1 kernarg layout");
static_assert(offsetof(MlaPs1Fp8KernelArgs, cp_rank) == 132, "mla_ps1 kernarg layout");
static_assert(sizeof(MlaPs1Fp8KernelArgs) == 136, "mla_ps1 kernarg layout");

// Bridged: an exception crossing extern "C" would terminate the process.
AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    mla_ps1_fp8_asm_fwd,
    (aiter_tensor_t* split_data,      //   [num_partials, num_heads, 512] fp32
    aiter_tensor_t* split_lse,        //   [num_partials, num_heads] fp32
    aiter_tensor_t* final_output,     //   [total_q, num_heads, 512] bf16
    aiter_tensor_t* final_lse,        //   [total_q, num_heads] fp32 (nullable)
    aiter_tensor_t* q,                //   [total_q, num_heads, 576] fp8
    aiter_tensor_t* kv_buffer,        //   [num_pages, 1, 1, 576] fp8
    aiter_tensor_t* kv_page_indices,  //   [num_page_indices] int32
    aiter_tensor_t* work_indptr,      //   [num_workers + 1] int32
    aiter_tensor_t* work_info_set,    //   [num_works, 8] int32
    float softmax_scale,
    aiter_tensor_t* q_scale,          //   [1] fp32
    aiter_tensor_t* kv_scale,         //   [1] fp32
    int max_seqlen_q,
    int causal,
    aiter_tensor_t* qo_indptr,        //   [batch + 1] int32, CP/tiled causal (nullable)
    aiter_tensor_t* kv_indptr,        //   [batch + 1] int32, round-robin CP only (nullable)
    aiter_tensor_t* g_kv_indptr,      //   [batch + 1] int32, round-robin CP only (nullable)
    int cp_world_size,
    int cp_rank,
    hipStream_t stream),
    (split_data, split_lse, final_output, final_lse, q, kv_buffer, kv_page_indices, work_indptr, work_info_set, softmax_scale, q_scale, kv_scale, max_seqlen_q, causal, qo_indptr, kv_indptr, g_kv_indptr, cp_world_size, cp_rank, stream))
{
    const std::string arch_id = get_gpu_arch();
    AITER_CHECK((arch_id == "gfx1250" || arch_id == "gfx1250-strict"), __func__, ": only supports gfx1250, got ", arch_id);
    const HipDeviceGuard device_guard(q->device_id);

    const int total_q   = q->size(0);
    const int num_heads = q->size(1);
    auto require_i32 = [](const aiter_tensor_t* t, const char* name) {
        AITER_CHECK(t != nullptr && t->dtype() == AITER_DTYPE_i32 && t->is_contiguous(),
                    "mla_ps1_fp8_asm_fwd: ", name, " must be a contiguous int32 tensor");
    };
    AITER_CHECK(q->dim() == 3 && q->size(2) == 576 && q->dtype() == AITER_DTYPE_fp8 &&
                    q->is_contiguous(),
                __func__, ": q must be a contiguous fp8 [total_q, num_heads, 576] tensor");
    AITER_CHECK(kv_buffer->size(-1) == 576 && kv_buffer->numel() == kv_buffer->size(0) * 576 &&
                    kv_buffer->dtype() == AITER_DTYPE_fp8 && kv_buffer->is_contiguous(),
                __func__, ": kv_buffer must be a contiguous fp8 [num_pages, 1, 1, 576] tensor");
    AITER_CHECK(split_data->dtype() == AITER_DTYPE_fp32 && split_data->size(-2) == num_heads &&
                    split_data->size(-1) == 512 && split_data->is_contiguous(),
                __func__, ": split_data must be a contiguous fp32 [*, num_heads, 512] tensor");
    AITER_CHECK(split_lse->dtype() == AITER_DTYPE_fp32 && split_lse->is_contiguous(),
                __func__, ": split_lse must be a contiguous fp32 tensor");
    AITER_CHECK(final_output->dtype() == AITER_DTYPE_bf16 && final_output->size(0) == total_q &&
                    final_output->is_contiguous(),
                __func__, ": final_output must be a contiguous bf16 [total_q, num_heads, 512] tensor");
    AITER_CHECK(final_lse == nullptr ||
                    (final_lse->dtype() == AITER_DTYPE_fp32 && final_lse->is_contiguous()),
                __func__, ": final_lse must be a contiguous fp32 tensor");
    AITER_CHECK(q_scale != nullptr && kv_scale != nullptr &&
                    q_scale->dtype() == AITER_DTYPE_fp32 && kv_scale->dtype() == AITER_DTYPE_fp32,
                __func__, ": q_scale and kv_scale must be fp32 scalar tensors");
    require_i32(kv_page_indices, "kv_page_indices");
    require_i32(work_indptr, "work_indptr");
    require_i32(work_info_set, "work_info_set");

    const int lse_flag  = final_lse != nullptr ? 1 : 0;
    const int causal_flag = causal ? 1 : 0;
    // Round-robin CP only exists with causal masking, matching the FlyDSL wrapper.
    const int cprr = (cp_world_size > 1 && causal_flag) ? 1 : 0;
    if(cprr)
    {
        AITER_CHECK(0 <= cp_rank && cp_rank < cp_world_size,
                    __func__, ": cp_rank must be in [0, cp_world_size)");
        require_i32(qo_indptr, "qo_indptr");
        require_i32(kv_indptr, "kv_indptr");
        require_i32(g_kv_indptr, "g_kv_indptr");
    }
    // Multi-row causal tiles need the request boundary from qo_indptr.
    const int qo_tiles  = (num_heads * max_seqlen_q + 127) / 128;
    const int tile_rows = num_heads * 2 > 128 ? 1 : (max_seqlen_q + qo_tiles - 1) / qo_tiles;
    const bool tiled_causal = causal_flag && tile_rows != 1 && tile_rows != max_seqlen_q;
    if(tiled_causal)
        require_i32(qo_indptr, "qo_indptr");

    // Packable shapes require an exact-length object; generic objects assume one row per item.
    const int num_batches        = kv_indptr != nullptr   ? static_cast<int>(kv_indptr->size(0)) - 1
                                   : qo_indptr != nullptr ? static_cast<int>(qo_indptr->size(0)) - 1
                                                          : INT32_MAX;
    const bool rows_packed_shape = mla_ps1_rows_packed_shape(
        arch_id, num_heads, max_seqlen_q, AITER_DTYPE_fp8, AITER_DTYPE_fp8, true);
    const int32_t pass_rows = mla_ps1_qo_pass_rows(
        arch_id, num_heads, max_seqlen_q, AITER_DTYPE_fp8, AITER_DTYPE_fp8, true, num_batches);
    // CP metadata keeps one query row per work item.
    const bool rows_packable = (pass_rows > 0) && !cprr;

    const auto* cfg_entry = mla_ps1_fp8_asm_config(arch_id,
                                                   num_heads,
                                                   max_seqlen_q,
                                                   causal_flag,
                                                   lse_flag,
                                                   cprr,
                                                   rows_packed_shape && !rows_packable);
    const mla_dsl::mla_dslConfig* cfg = cfg_entry != nullptr ? &cfg_entry->second : nullptr;
    AITER_CHECK(cfg != nullptr,
                __func__,
                ": no mla_ps1 code object for num_heads=",
                num_heads,
                " max_seqlen_q=",
                max_seqlen_q,
                " causal=",
                causal_flag,
                " lse=",
                lse_flag,
                " cprr=",
                cprr);
    AITER_CHECK(!rows_packable || cfg->qSeqLen == max_seqlen_q,
                __func__,
                ": this shape needs the code object of its own max_seqlen_q");

    // These exported code objects target gfx1250 B0. The Python dispatcher
    // sends A0 to FlyDSL JIT; keep the loader gated as a hard stop for direct
    // calls so ROCr does not translate and run the B0 image on A0 (#7781).
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;
    const char* name    = cfg->knl_name.c_str();
    const char* co_name = cfg->co_name.c_str();
    AiterAsmKernel* impl_ptr = &impl_ptr_map.get_or_create(name, [&]() {
        return AiterAsmKernel(name, co_name);
    });

    MlaPs1Fp8KernelArgs args{};
    args.ptr_r            = split_data->data_ptr();
    args.ptr_lse          = split_lse->data_ptr();
    args.ptr_final        = final_output->data_ptr();
    args.ptr_final_lse    = lse_flag ? final_lse->data_ptr() : nullptr;
    args.ptr_q            = q->data_ptr();
    args.ptr_kv           = kv_buffer->data_ptr();
    args.kv_page_indices  = kv_page_indices->data_ptr();
    args.work_indptr      = work_indptr->data_ptr();
    args.work_info_set    = work_info_set->data_ptr();
    args.q_scale          = q_scale->data_ptr();
    args.kv_scale         = kv_scale->data_ptr();
    args.softmax_scale    = softmax_scale;
    args.num_pages        = static_cast<int>(kv_buffer->size(0));
    args.num_page_indices = static_cast<int>(kv_page_indices->numel());
    args.qo_indptr        = (cprr || tiled_causal) ? qo_indptr->data_ptr() : nullptr;
    args.kv_indptr        = cprr ? kv_indptr->data_ptr() : nullptr;
    args.g_kv_indptr      = cprr ? g_kv_indptr->data_ptr() : nullptr;
    args.cp_world_size    = cprr ? cp_world_size : 1;
    args.cp_rank          = cprr ? cp_rank : 0;
    size_t arg_size       = sizeof(args);

    // Persistent: one workgroup per worker slot of the metadata planner.
    const int num_workers = static_cast<int>(work_indptr->numel()) - 1;
    AITER_CHECK(num_workers > 0, __func__, ": work_indptr must hold at least one worker");
    impl_ptr->launch_kernel({&args,
                             &arg_size,
                             num_workers, // gdx
                             1,           // gdy
                             1,           // gdz
                             128,         // bdx: 4 wave32
                             1,           // bdy
                             1,           // bdz
                             stream,
                             1,           // cluster_x
                             1,           // cluster_y
                             1,           // cluster_z
                             static_cast<unsigned int>(cfg->dyn_lds)});
}

// QH128 decode over kv-shuffled page64 FP8 caches.
namespace {
struct MlaPs64Qh128Args
{
    const void* q;
    const void* kv;
    const void* seq_lens;
    const void* page_table;
    void* out;
    void* lse;
    const void* q_scale;
    const void* kv_scale;
    float softmax_scale;
    uint32_t q_stride;
    uint32_t physical_pages;
    uint32_t page_table_stride;
    uint32_t page_table_width;
    uint32_t reserved;
};
static_assert(sizeof(MlaPs64Qh128Args) == 88);
static_assert(offsetof(MlaPs64Qh128Args, q) == 0 && offsetof(MlaPs64Qh128Args, kv) == 8);
static_assert(offsetof(MlaPs64Qh128Args, seq_lens) == 16 &&
              offsetof(MlaPs64Qh128Args, page_table) == 24);
static_assert(offsetof(MlaPs64Qh128Args, out) == 32 && offsetof(MlaPs64Qh128Args, lse) == 40);
static_assert(offsetof(MlaPs64Qh128Args, q_scale) == 48 &&
              offsetof(MlaPs64Qh128Args, kv_scale) == 56);
static_assert(offsetof(MlaPs64Qh128Args, softmax_scale) == 64);
static_assert(offsetof(MlaPs64Qh128Args, q_stride) == 68);
static_assert(offsetof(MlaPs64Qh128Args, physical_pages) == 72);
static_assert(offsetof(MlaPs64Qh128Args, page_table_stride) == 76);
static_assert(offsetof(MlaPs64Qh128Args, page_table_width) == 80);
static_assert(offsetof(MlaPs64Qh128Args, reserved) == 84);

void check_mla_qh128_tensor(
    const aiter_tensor_t* t, const char* name, AiterDtype dtype, int device, bool contiguous = true)
{
    AITER_CHECK(
        t != nullptr && t->is_gpu() && t->device_id == device, name, " must be on the Q device");
    AITER_CHECK(t->dtype() == dtype, name, " has an unsupported dtype");
    AITER_CHECK(t->data_ptr() != nullptr || t->numel() == 0, name, " has a NULL pointer");
    AITER_CHECK(!contiguous || t->is_contiguous(), name, " must be contiguous");
}

// Cache one kernel per device. Architecture probing,
// heuristic selection and string construction happen only on cache misses.
void launch_mla_qh128(MlaPs64Qh128Args& args, int device, int batch, hipStream_t stream)
{
    static SynchronizedCache<int, AiterAsmKernel> kernels;
    auto& kernel = kernels.get_or_create(device, [&]() {
        const std::string arch_id = get_gpu_arch();
        AITER_CHECK((arch_id == "gfx1250" || arch_id == "gfx1250-strict"), "QH128 page64 MLA requires gfx1250");
        // The lse=0 row supports LSE through a nullable pointer.
        // This field describes the CO ABI, not the caller's choice.
        const auto name = get_heuristic_kernel_mla(
            "fp8", "fp8", 128, 0, 0, 0, 1, arch_id, &cfg_mla_asm, 0, 0, 64, 1);
        const auto& config = cfg_mla_asm.at(name);
        return AiterAsmKernel(config.knl_name.c_str(), config.co_name.c_str());
    });
    size_t size = sizeof(args);
    kernel.launch_kernel({&args, &size, batch, 1, 1, 128, 1, 1, stream});
}
} // namespace

AITER_CTYPES_DEFINE_ENTRYPOINT_VOID(
    mla_ps64_qh128_fp8_asm_fwd,
    (aiter_tensor_t* q,
     aiter_tensor_t* kv,
     aiter_tensor_t* seq_lens,
     aiter_tensor_t* page_table,
     aiter_tensor_t* out,
     aiter_tensor_t* lse,
     aiter_tensor_t* q_scale,
     aiter_tensor_t* kv_scale,
     float softmax_scale,
     hipStream_t stream),
    (q, kv, seq_lens, page_table, out, lse, q_scale, kv_scale, softmax_scale, stream))
{
    AITER_CHECK(q != nullptr && q->is_gpu(), "Q must be a GPU tensor");
    const HipDeviceGuard guard(q->device_id);
    check_mla_qh128_tensor(q, "Q", AITER_DTYPE_fp8, q->device_id, false);
    check_mla_qh128_tensor(kv, "KV", AITER_DTYPE_fp8, q->device_id);
    check_mla_qh128_tensor(out, "out", AITER_DTYPE_bf16, q->device_id);
    check_mla_qh128_tensor(q_scale, "q_scale", AITER_DTYPE_fp32, q->device_id);
    check_mla_qh128_tensor(kv_scale, "kv_scale", AITER_DTYPE_fp32, q->device_id);
    AITER_CHECK(q->dim() == 3 && q->size(1) == 128 && q->size(2) == 576, "Q must be [B,128,576]");
    const int64_t batch = q->size(0);
    // LSE uses a 32-bit byte offset. Q and O use full 64-bit addresses:
    // Q multiplies with mul_hi_u32, O retains head_base >> 22 when shifting.
    AITER_CHECK(batch < (int64_t{1} << 32) / (128 * 4), "batch exceeds kernel address range");
    AITER_CHECK(q->stride(2) == 1 && (q->stride(1) == 576 || q->stride(1) == 768) &&
                    q->stride(0) == 128 * q->stride(1),
                "Q requires dense batches with head stride 576 or 768");
    AITER_CHECK(kv->dim() == 4 && kv->size(1) == 1 && kv->size(2) == 64 &&
                    kv->size(3) == 576 && kv->size(0) <= INT32_MAX,
                "KV must be contiguous [physical_pages,1,64,576] with int32 page IDs");
    // KV is not limited to 4 GiB: the kernel forms page * 36864 with both
    // low and high product words.
    AITER_CHECK(out->dim() == 3 && out->size(0) == batch && out->size(1) == 128 &&
                    out->size(2) == 512,
                "out must be [B,128,512]");
    if(lse != nullptr)
    {
        check_mla_qh128_tensor(lse, "lse", AITER_DTYPE_fp32, q->device_id);
        AITER_CHECK(lse->dim() == 2 && lse->size(0) == batch && lse->size(1) == 128,
                    "lse must be [B,128]");
    }
    AITER_CHECK(q_scale->numel() == 1 && kv_scale->numel() == 1,
                "q_scale and kv_scale must each contain one FP32 scalar");
    AITER_CHECK(std::isfinite(softmax_scale), "softmax_scale must be finite");

    AITER_CHECK(kv->size(0) > 0, "KV must contain at least one physical page");
    check_mla_qh128_tensor(seq_lens, "seq_lens", AITER_DTYPE_i32, q->device_id);
    check_mla_qh128_tensor(page_table, "page_table", AITER_DTYPE_i32, q->device_id, false);
    AITER_CHECK(seq_lens->dim() == 1 && seq_lens->size(0) == batch, "seq_lens must be [B]");
    // The row product is uint32 *elements*. Conversion to a byte address
    // uses (row << 2, row >> 30) and a 64-bit add into the descriptor base.
    AITER_CHECK(page_table->dim() == 2 && page_table->size(0) == batch &&
                    page_table->stride(1) == 1 && page_table->stride(0) > 0 &&
                    page_table->size(1) < (int64_t{1} << 25) &&
                    page_table->stride(0) <= UINT32_MAX &&
                    batch <= UINT32_MAX / page_table->stride(0),
                "page_table requires [B,max_pages], unit inner stride, and uint32 element offsets");
    if(batch == 0)
        return;
    MlaPs64Qh128Args args{q->data_ptr(), kv->data_ptr(), seq_lens->data_ptr(),
                         page_table->data_ptr(), out->data_ptr(),
                         lse == nullptr ? nullptr : lse->data_ptr(),
                         q_scale->data_ptr(), kv_scale->data_ptr(), softmax_scale,
                         static_cast<uint32_t>(q->stride(1)),
                         static_cast<uint32_t>(kv->size(0)),
                         static_cast<uint32_t>(page_table->stride(0)),
                         static_cast<uint32_t>(page_table->size(1)), 0};
    launch_mla_qh128(args, q->device_id, static_cast<int>(batch), stream);
}
