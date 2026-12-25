// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// Helpers that all launches of the FlashKDA prefill share (gfx1250, wave32)
#pragma once
#include "tdm.h"
#define AS1 __attribute__((address_space(1)))
#define UNROLL _Pragma("clang loop unroll(full)")
#define SB() __builtin_amdgcn_sched_barrier(0)
// Kinds of plans, a file is built once for each. 0: every bin may cut prompts. 1: no bin cuts a prompt. 2: a prompt that is cut has bins of its own, the other bins hold whole prompts.
// 3: as 1 with short bins, launch 1 makes the output as well
#ifndef KIND
#define KIND 0
#endif
#if KIND == 0
#define LAUNCH(name) name##_launch
#elif KIND == 1
#define LAUNCH(name) name##_whole_launch
#elif KIND == 3
#define LAUNCH(name) name##_short_launch
#else
#define LAUNCH(name) name##_mixed_launch
#endif
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v2b __attribute__((ext_vector_type(2)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __bf16 v16b __attribute__((ext_vector_type(16)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef short v8s __attribute__((ext_vector_type(8)));
constexpr int K = 128, MAXB = 21, MAXQ = 32;             // K and V of a state, most bins and prompts of a plan
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t VP = 272;                             // pitch of 256-byte rows in LDS
// A state in tiles: [column tile 8][k tile 8][lane 32] x 8 k values, lane & 15 = column, k = 16 tile + 8 (lane >> 4) + element: the registers of the products, so no step has to transpose it
constexpr uint32_t OSTR = 16384;                         // scratch of the raw outputs, bytes of a chunk: O_A, then o_b, each [column tile 8][row tile 2][lane 32] x 8 rows
constexpr uint32_t HIN = 32768;                          // start state of a segment, fp16 in tiles
constexpr uint32_t MAP = 33280, REC = MAP + 65536;       // record of a segment: map A as fp16 in tiles with a zero diagonal, its diagonal as fp32, then b as fp32 in tiles [column tile 8][k tile 8][half 2][lane 32] x 4 (a store then fills whole cache lines)
// Plan of a call, in the arguments of every launch. The chunks of 32 rows of all prompts form one line (a prompt starts a new chunk), cut into bins of about the same length. A bin of a head is
// one workgroup. The part of prompt q in bin b is segment b + q. All loops, waits and barriers follow from this table and never from memory contents. Words of 32 bits: a scalar load takes no less.
struct Plan {
    int bins, seqs;
    uint32_t seq[MAXQ + 1], first[MAXB + 1], span[MAXQ];   // first chunk of every prompt | its first token << 16; first chunk of every bin (the entries behind the last ones hold the ends); first bin of a prompt | number of its bins << 16
                                                           // seq comes first: with one prompt it then lies in the cache lines of the other arguments
    __host__ __device__ int chunk(int q) const { return (int)(seq[q] & 0xFFFF); }
    __host__ __device__ int token(int q) const { return (int)(seq[q] >> 16); }
};
// What a group needs first, in one word that is preloaded into an SGPR: tokens | bins << 14 | prompts << 20. The first look into the plan takes 0.8 us, and with one prompt no group needs it
struct Dims {
    int tokens, bins, seqs;
    __host__ __device__ explicit Dims(uint32_t d) : tokens(d & 0x3FFF), bins(d >> 14 & 63), seqs(d >> 20) {}
    __host__ __device__ int cut(int b) const { return (b * ((tokens + 31) >> 5) + bins - 1) / bins; }           // first chunk of a bin, for one prompt
    __host__ static uint32_t of(const Plan& p) { return (uint32_t)p.token(p.seqs) | (uint32_t)p.bins << 14 | (uint32_t)p.seqs << 20; }
};
// The prompt of a chunk that only moves forward, its bounds kept in registers: a look into the plan costs a load
struct At {
    int q, chunk, token, chunks, tokens;                   // prompt, its first chunk and token, and the ends of both
    DI At(const Plan& p, Dims d, int c) {
        q = chunk = token = 0; if (d.seqs == 1) { chunks = (d.tokens + 31) >> 5; tokens = d.tokens; return; }
        while (c >= p.chunk(q + 1)) ++q;
        chunk = p.chunk(q); token = p.token(q); chunks = p.chunk(q + 1); tokens = p.token(q + 1);
    }
    DI void to(const Plan& p, int c) { while (c >= chunks) { ++q; chunk = chunks; token = tokens; chunks = p.chunk(q + 1); tokens = p.token(q + 1); } }
};
// The groups of a grid go to the 8 dies in turns, and every die has its own L2. Groups that read the same data are therefore a multiple of 8 apart: n pairs take pitch(n) groups, those behind the last pair are empty
__host__ __device__ inline int pitch(int n) { return (n + 7) & ~7; }
// Host: true for a plan that the kernels can run: no empty bin or prompt, one group per CU
inline bool plan_ok(const Plan& p, int heads, int kind) {
    if (p.bins < 1 || p.bins > MAXB || p.seqs < 1 || p.seqs > MAXQ || p.bins * heads > 256 || p.first[0] || p.seq[0] || (int)p.first[p.bins] != p.chunk(p.seqs)) return false;
    const Dims d(Dims::of(p));
    for (int b = 0; b < p.bins; ++b) if (p.first[b + 1] <= p.first[b] || (p.seqs == 1 && (int)p.first[b] != d.cut(b))) return false;
    if (p.token(p.seqs) > 8192) return false;
    for (int q = 0; q < p.seqs; ++q) {
        const int n = p.token(q + 1) - p.token(q), c = p.chunk(q), e = p.chunk(q + 1), b = p.span[q] & 0xFFFF, last = b + (int)(p.span[q] >> 16) - 1;
        if (n < 1 || e - c != (n + 31) / 32 || last < b || last >= p.bins || (kind == 1 && last > b) || (kind == 2 && last > b && (c != (int)p.first[b] || e != (int)p.first[last + 1])) || c < (int)p.first[b] || c >= (int)p.first[b + 1] || e <= (int)p.first[last] || e > (int)p.first[last + 1]) return false;
    }
    return true;
}
DI v4i ldq(uint32_t a) { return *(const AS3 v4i*)(uintptr_t)a; }
DI void stq(uint32_t a, v4i v) { *(AS3 v4i*)(uintptr_t)a = v; }
DI v8h ldtr(uint32_t a) { return (v8h)__builtin_amdgcn_ds_load_tr16_b128_v8i16((AS3 v8s*)(uintptr_t)a); }
DI v16h cat(v8h a, v8h b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
DI v8f cat(v4f a, v4f b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7); }
DI v16b cat(v8b a, v8b b) { return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }
DI v2f bf2(uint32_t x, uint32_t hm) { return (v2f){__builtin_bit_cast(float, x << 16), __builtin_bit_cast(float, x & hm)}; }   // two BF16 to FP32, hm = high_mask()
DI v8f bf8(v4i x, uint32_t hm) { const v2f a = bf2(x[0], hm), b = bf2(x[1], hm), c = bf2(x[2], hm), d = bf2(x[3], hm); return (v8f){a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]}; }
DI uint32_t high_mask() { uint32_t m; asm volatile("s_mov_b32 %0, 0xffff0000" : "=s"(m)); return m; }                          // 0xffff0000 kept in one SGPR: as a literal the compiler loads it again for every conversion
DI v8h f16(v8f x) { return __builtin_convertvector(x, v8h); }
template <int NEGC = 0> DI v8f ph(v16h a, v16h b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x32_f16(0, a, 0, b, NEGC, c, false, false); }   // a b + c, or a b - c
DI v8f pb(v16b a, v16b b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x32_bf16(0, a, 0, b, 0, c, false, false); }
DI float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
DI float swap16(float x) { const int y = __builtin_bit_cast(int, x); return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(y, y, 0x76543210, 0xfedcba98, false, false)); }
// Output of the layer in 2 columns: o * r * w * sigmoid(g), r = 1 / RMS of the row. sigmoid(g) = 0.5 + 0.5 tanh(g / 2)
DI v2b gated(v2f o, v2f g, v2f w, float r) {
    const v2f half = g * 0.5f, th = {__builtin_amdgcn_tanhf(half[0]), __builtin_amdgcn_tanhf(half[1])}, u = o * (w * (r * 0.5f));
    return __builtin_convertvector(__builtin_elementwise_fma(u, th, u), v2b);
}
// Code prefetch: pages PF0 to PF1 - 1 of 4 KB and PFT lines of 128 B, set by the build script and never past the end of the kernel
#ifndef PF1
#define PF1 0
#define PFT 0
#endif
#ifndef PF0
#define PF0 0
#endif
template <int A, int B> DI void code_at() { if constexpr (A < B) { asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(A * 4096)); code_at<A + 1, B>(); } }
DI void code_prefetch() {
    if constexpr (PF1 > PF0 || PFT > 0) {
        asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"); code_at<PF0, PF1>();
        if constexpr (PFT > 0) asm volatile("s_prefetch_inst_pc_rel %0, null, %1" :: "n"(PF1 * 4096), "n"(PFT - 1));
    }
}
// All LDS instructions of this wave are done and none moves across
DI void lds_done() { asm volatile("" ::: "memory"); SB(); ll_wait_ds(0); SB(); asm volatile("" ::: "memory"); }
// The same, then the workgroup barrier. Global loads and stores may stay open.
DI void bar() { asm volatile("" ::: "memory"); SB(); ll_wait_ds(0); __builtin_amdgcn_s_barrier_signal(-1); __builtin_amdgcn_s_barrier_wait(-1); SB(); asm volatile("" ::: "memory"); }
// n rows of `rowb` bytes, 16 bytes of padding after every 256 bytes (PI = 5) or none (PI = 0); rows from `live` on are zero filled without a fetch
template <int PI> DI void tdm_rows(uint32_t lds, uint64_t ga, uint32_t rowb, uint32_t n, uint32_t live, uint32_t stride) {
    const v4i g0 = {1, (int)lds, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))}, z = {0, 0, 0, 0};
    const v8i g1 = {g1w0<PI>(), (int)(rowb << 16), (int)(live << 16), (int)(rowb << 16), (int)n, (int)stride, 1 << 16, 0}, z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    __builtin_amdgcn_tensor_load_to_lds(g0, g1, z, z, z8, 0);
}
