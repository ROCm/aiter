// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx942 HIP kernel for long prefill calls of paged attention at head size 512 with FP8 (e4m3fnuz) q and
// KV, 8 query heads per KV head and KV pages of 64 tokens (Gemma 4 31B's global layers): the program of
// the unified-attention 2d kernel (a query block of 16 tokens x 8 query heads = 128 rows per KV head,
// 32-key tiles, causal, AITER's query-block numbering and early exit), spent as follows.
//
// One workgroup of 4 waves per work item (KV head, query block); each wave owns 32 rows (two 16-row MFMA
// blocks), so every K and V fragment read from LDS feeds two MFMAs: half the LDS bytes per MFMA of an
// 8-wave kernel of 16 rows per wave. The 32 x 512 fp32 output accumulator of a wave (256 registers) lives
// in AGPRs at one wave per SIMD; the P.V MFMAs and the rescale are inline asm so the compiler never moves
// it (its allocator otherwise splits the accumulator between VGPRs and AGPRs and copies or spills it
// every tile).
//
// Online softmax: a wave-uniform branch per 16-row block rescales the accumulator only when a row's tile
// max exceeds its running max (not on the first tile, whose accumulator is still zero), as often as the
// 2d kernel moves its max, but without touching the 256 registers on the other tiles. P = exp2(s - m +
// POFF): the running max maps to 2^POFF (7), so the FP8 cast of P flushes 7 binades less than with
// P <= 1; the softmax scale is folded into the exp2 FMA.
//
// Orientation (16x16x32 FP8 MFMA, D[m][n] = sum_k A[m][k] B[k][n]; A: m = lane%16, k = 8*(lane/16)+s;
// B: n = lane%16, k = 8*(lane/16)+s; D: n = lane%16, m = 4*(lane/16)+t):
//   S^T = K . Q^T   A = K (m = key), B = Q^T (n = row): a lane holds scores of one row, no transposes
//   O^T = V^T . P^T A = V^T (m = dim), B = P^T (n = row, k = the 8 keys the lane already holds)
// The contraction orders are permuted consistently: QK's k-step ks of lane group g covers dims
// 128g + 8ks .. +7; PV's k index 8g+s is key 4g+s (s<4) or 16+4g+s-4.
//
// LDS (64 KB): K[2][32 keys][512] (16-byte chunks XOR-swizzled by key&7) and V^T[2][512 dims][32 keys]
// (rows permuted and 8-byte slots swizzled so the transposed writes and the operand reads are free of
// bank conflicts), double-buffered, one barrier per 32-key tile. In tile j the K(j+2) and V(j+1) stores
// run at the start of QK(j+1), each K store followed by the K(j+3) load into its registers and the V(j+2)
// loads after the V stores, so every global load has a whole tile before its store; P(j)'s exponentials
// run in QK(j+1)'s second half, then PV(j). The prologue keeps the first three tiles' loads in flight
// together.
//
// Work items run longest first. The items of the last round (from n_unsplit on) can be split into nseg
// segments of their full key tiles (segment-major, so a round of segments reads one key range); each
// segment writes its unnormalized output, running max and sum, and ua_long_prefill_gfx942_combine merges
// them. The host picks the split from the call's sequence lengths: a call whose items leave the last
// round of workgroups part-empty (1,694 tokens on Gemma 4 31B: 424 items on 304 CUs, 70% of the CU time)
// then fills the GPU.
//
// MI300X, Gemma 4 31B global layers (32 q / 4 KV heads): 71-81% of the FP8 peak on 16k-token chunks on
// 28-108k of context (the 2d kernel 44-48%), with a lower error against fp32.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include "unified_attention_long_prefill_gfx942.h"

namespace {

typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));

constexpr float POFF = 7.0f;  // P scaled by 2^POFF before its FP8 cast
constexpr int BLOCK_SIZE = 64;  // the KV page size
constexpr int KD = 3, VD = 4;  // K and V operand reads in flight ahead of their MFMA groups
constexpr int HEAD = 512, QPK = 8, TILE = 32, BQ = 16, TPB = BLOCK_SIZE / TILE;
constexpr int KBYTES = TILE * HEAD;  // 16 KB per K or V tile
constexpr int PSTRIDE = 128 * HEAD + 256;  // floats per partial output: 128 rows x 512, max[128], sum[128]

// the device code is gfx942's (its MFMA, AGPRs and FP8 format); other targets of a multi-arch build
// get an empty kernel, which the dispatcher never launches there
#if defined(__gfx942__)
__device__ __forceinline__ floatx4 mfma(uint64_t a, uint64_t b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8((long)a, (long)b, c, 0, 0, 0);
}

// P.V into the accumulator pinned to AGPRs. Inline asm is opaque to the hazard recognizer: VALU reads of
// the accumulator go after acc_fence(), which waits out the MFMA latency; the P operand written by VALU
// goes in after pre_pv_fence().
__device__ __forceinline__ void mfma_acc(floatx4& c, uint64_t a, uint64_t b) {
  asm("v_mfma_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+a"(c) : "v"(a), "v"(b));
}

__device__ __forceinline__ void acc_scale(floatx4& c, float alpha) {
  float x0 = c[0], x1 = c[1], x2 = c[2], x3 = c[3];
  float t0, t1, t2, t3;
  asm volatile(
      "v_accvgpr_read_b32 %4, %0\n\t"
      "v_accvgpr_read_b32 %5, %1\n\t"
      "v_accvgpr_read_b32 %6, %2\n\t"
      "v_accvgpr_read_b32 %7, %3\n\t"
      "v_mul_f32 %4, %4, %8\n\t"
      "v_mul_f32 %5, %5, %8\n\t"
      "v_mul_f32 %6, %6, %8\n\t"
      "v_mul_f32 %7, %7, %8\n\t"
      "v_accvgpr_write_b32 %0, %4\n\t"
      "v_accvgpr_write_b32 %1, %5\n\t"
      "v_accvgpr_write_b32 %2, %6\n\t"
      "v_accvgpr_write_b32 %3, %7"
      : "+a"(x0), "+a"(x1), "+a"(x2), "+a"(x3), "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
      : "v"(alpha));
  c = floatx4{x0, x1, x2, x3};
}

__device__ __forceinline__ floatx4 acc_get(const floatx4& c) {
  float x0, x1, x2, x3;
  asm volatile(
      "v_accvgpr_read_b32 %0, %4\n\t"
      "v_accvgpr_read_b32 %1, %5\n\t"
      "v_accvgpr_read_b32 %2, %6\n\t"
      "v_accvgpr_read_b32 %3, %7"
      : "=v"(x0), "=v"(x1), "=v"(x2), "=v"(x3)
      : "a"(c[0]), "a"(c[1]), "a"(c[2]), "a"(c[3]));
  return floatx4{x0, x1, x2, x3};
}

__device__ __forceinline__ void acc_fence() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_nop 7\n\ts_nop 7\n\ts_nop 7" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void pre_pv_fence() {
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("s_nop 4" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ float wave_max_g(float x) {  // over the 4 lane groups (lane ^ 16, lane ^ 32)
  x = fmaxf(x, __shfl_xor(x, 16));
  x = fmaxf(x, __shfl_xor(x, 32));
  return x;
}

__device__ __forceinline__ float wave_sum_g(float x) {
  x += __shfl_xor(x, 16);
  x += __shfl_xor(x, 32);
  return x;
}

__device__ __forceinline__ uint16_t f2bf(float f) {  // round to nearest even
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

struct KV {
  u32x4 k[4];
  u32x4 v[4];
};

// thread t: K key t>>3, 16-byte chunks (t&7) + 8m; V keys 4(t&7)+i, dims 16(t>>3) .. +15
__device__ __forceinline__ void load_k(KV& r, const uint8_t* kpage, int k_s1, int tid) {
  const uint8_t* p = kpage + (long)(tid >> 3) * k_s1 + (tid & 7) * 16;
#pragma unroll
  for (int m = 0; m < 4; ++m) r.k[m] = *(const u32x4*)(p + m * 128);
}

__device__ __forceinline__ void load_v(KV& r, const uint8_t* vpage, int v_s1, int tid) {
  const uint8_t* p = vpage + (long)(4 * (tid & 7)) * v_s1 + (tid >> 3) * 16;
#pragma unroll
  for (int i = 0; i < 4; ++i) r.v[i] = *(const u32x4*)(p + (long)i * v_s1);
}

// keys at or past nvalid are zeroed: their page slots may hold anything, NaN codes included
__device__ __forceinline__ void load_k_masked(KV& r, const uint8_t* kpage, int k_s1, int tid, int nvalid) {
  int key = tid >> 3;
  const uint8_t* p = kpage + (long)key * k_s1 + (tid & 7) * 16;
#pragma unroll
  for (int m = 0; m < 4; ++m) r.k[m] = key < nvalid ? *(const u32x4*)(p + m * 128) : u32x4{0, 0, 0, 0};
}

__device__ __forceinline__ void load_v_masked(KV& r, const uint8_t* vpage, int v_s1, int tid, int nvalid) {
  const uint8_t* p = vpage + (long)(4 * (tid & 7)) * v_s1 + (tid >> 3) * 16;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    r.v[i] = (4 * (tid & 7) + i) < nvalid ? *(const u32x4*)(p + (long)i * v_s1) : u32x4{0, 0, 0, 0};
}

// per-lane LDS offsets in four registers; every access is base ^ const (+ immediate), recomputed in the
// loop (opaque()) instead of hoisted as one register per access
struct Off {
  int kst;  // K store: key*512 + ((t&7) ^ (key&7))*16, + 128 m
  int vst;  // V^T store: 512dg + 32(dg&3) + 8(q&3) + 4(q>>2), ^ (bb<<5 | k<<3), + 128k
  int kld;  // K operand: l16*512 + 128g + 16(l16&7), ^ (kp<<4), + 8192 kb
  int vld;  // V^T operand: 32 l16 + 8 slot, ^ (x<<5) for x = db&3, + 512 db
};

__device__ __forceinline__ void make_off(Off& o, int tid) {
  const int lane = tid & 63, l16 = lane & 15, g = lane >> 4;
  const int key = tid >> 3;
  o.kst = key * HEAD + (((tid & 7) ^ (key & 7)) << 4);
  const int q = tid & 7, dg = tid >> 3;
  o.vst = 512 * dg + 32 * (dg & 3) + 8 * (q & 3) + 4 * (q >> 2);
  o.kld = l16 * HEAD + 128 * g + 16 * (l16 & 7);
  const int slot = g ^ ((l16 >> 2) & 3);
  o.vld = 32 * l16 + 8 * slot;
}

__device__ __forceinline__ void opaque(Off& o) {
  asm volatile("" : "+v"(o.kst), "+v"(o.vst), "+v"(o.kld), "+v"(o.vld));
}

__device__ __forceinline__ void store_k(const KV& r, uint8_t* kb, const Off& o) {
#pragma unroll
  for (int m = 0; m < 4; ++m) *(u32x4*)(kb + o.kst + 128 * m) = r.k[m];
}

// dims 16dg + 4k .. +3 of the thread's 4 keys: a 4x4 byte transpose, one dword (4 keys) per dim row
__device__ __forceinline__ void store_vt_part(const KV& r, uint8_t* vb, const Off& off, const int k) {
  uint32_t w0 = r.v[0][k], w1 = r.v[1][k], w2 = r.v[2][k], w3 = r.v[3][k];
  uint32_t a = __builtin_amdgcn_perm(w1, w0, 0x05010400u);
  uint32_t b = __builtin_amdgcn_perm(w1, w0, 0x07030602u);
  uint32_t c = __builtin_amdgcn_perm(w3, w2, 0x05010400u);
  uint32_t d = __builtin_amdgcn_perm(w3, w2, 0x07030602u);
  uint32_t o[4];
  o[0] = __builtin_amdgcn_perm(c, a, 0x05040100u);
  o[1] = __builtin_amdgcn_perm(c, a, 0x07060302u);
  o[2] = __builtin_amdgcn_perm(d, b, 0x05040100u);
  o[3] = __builtin_amdgcn_perm(d, b, 0x07060302u);
#pragma unroll
  for (int bb = 0; bb < 4; ++bb) *(uint32_t*)(vb + (off.vst ^ ((bb << 5) | (k << 3))) + 128 * k) = o[bb];
}

__device__ __forceinline__ void store_vt(const KV& r, uint8_t* vb, const Off& off) {
#pragma unroll
  for (int k = 0; k < 4; ++k) store_vt_part(r, vb, off, k);
}

// S^T of one tile for the wave's 2 row blocks: S[rb][kb] (keys 16kb + 4g + t)
__device__ __forceinline__ void qk_tile(floatx4 (&S)[2][2], const uint64_t (&Q)[2][16], const uint8_t* kb_,
                                        const Off& o) {
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    S[0][kb] = floatx4{0, 0, 0, 0};
    S[1][kb] = floatx4{0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
      u32x4 a = *(const u32x4*)(kb_ + (o.kld ^ (kp << 4)) + kb * 16 * HEAD);
      uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
      uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
      S[0][kb] = mfma(a0, Q[0][2 * kp], S[0][kb]);
      S[1][kb] = mfma(a0, Q[1][2 * kp], S[1][kb]);
      S[0][kb] = mfma(a1, Q[0][2 * kp + 1], S[0][kb]);
      S[1][kb] = mfma(a1, Q[1][2 * kp + 1], S[1][kb]);
    }
  }
}

__device__ __forceinline__ void pv_tile(floatx4 (&acc)[2][32], const uint64_t (&P)[2], const uint8_t* vb,
                                        const Off& o) {
  pre_pv_fence();
#pragma unroll
  for (int db = 0; db < 32; ++db) {
    uint64_t a = *(const uint64_t*)(vb + (o.vld ^ ((db & 3) << 5)) + 512 * db);
    mfma_acc(acc[0][db], a, P[0]);
    mfma_acc(acc[1][db], a, P[1]);
  }
}

__device__ __forceinline__ uint64_t pack_p(const float (&p)[2][4]) {
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][0], p[0][1], 0, false);
  lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][2], p[0][3], lo, true);
  int hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][0], p[1][1], 0, false);
  hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][2], p[1][3], hi, true);
  return (uint64_t)(uint32_t)lo | ((uint64_t)(uint32_t)hi << 32);
}

// One tile of the main loop: QK(j+1) with the K(j+2) and V(j+1) stores at its start (each K store
// followed by the K(j+3) load into its registers, the V(j+2) loads after the V stores) and P(j)'s
// exponentials in its second half, then PV(j), the operand reads KD and VD groups ahead. The loads get a
// whole tile before their stores. The fences keep this order (the compiler otherwise clusters the LDS
// writes and sinks the reads).
__device__ __forceinline__ void fused_tile(floatx4 (&S)[2][2], const uint64_t (&Q)[2][16], floatx4 (&acc)[2][32],
                                           const float (&mref)[2], float (&lsum)[2], float qk_scale,
                                           const uint8_t* kread, const uint8_t* vread, uint8_t* kwrite,
                                           uint8_t* vwrite, KV& r, const Off& o, const uint8_t* knext,
                                           const uint8_t* vnext, int k_s1, int v_s1, int tid) {
  float p[2][2][4];
  u32x4 ka[KD + 1];
  const uint8_t* kg = knext + (long)(tid >> 3) * k_s1 + (tid & 7) * 16;
  const uint8_t* vg = vnext + (long)(4 * (tid & 7)) * v_s1 + (tid >> 3) * 16;
#pragma unroll
  for (int g = 0; g < KD; ++g) ka[g] = *(const u32x4*)(kread + (o.kld ^ ((g & 7) << 4)) + (g >> 3) * 16 * HEAD);
  floatx4 Sn[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) Sn[i][0] = Sn[i][1] = floatx4{0, 0, 0, 0};
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const int kb = g >> 3, kp = g & 7;
    if (g + KD < 16)
      ka[(g + KD) % (KD + 1)] =
          *(const u32x4*)(kread + (o.kld ^ (((g + KD) & 7) << 4)) + ((g + KD) >> 3) * 16 * HEAD);
    const u32x4 a = ka[g % (KD + 1)];
    uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
    uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
    Sn[0][kb] = mfma(a0, Q[0][2 * kp], Sn[0][kb]);
    Sn[1][kb] = mfma(a0, Q[1][2 * kp], Sn[1][kb]);
    Sn[0][kb] = mfma(a1, Q[0][2 * kp + 1], Sn[0][kb]);
    Sn[1][kb] = mfma(a1, Q[1][2 * kp + 1], Sn[1][kb]);
    if (g < 4) {
      *(u32x4*)(kwrite + o.kst + 128 * g) = r.k[g];
      r.k[g] = *(const u32x4*)(kg + g * 128);
    }
    if (g >= 4 && g < 8) store_vt_part(r, vwrite, o, g - 4);
    if (g >= 8 && g < 12) r.v[g - 8] = *(const u32x4*)(vg + (long)(g - 8) * v_s1);
    if (g >= 8 && (g & 1) == 0) {  // P(j) piece (rb, kq)
      const int pc = (g - 8) >> 1, rb = pc >> 1, kq = pc & 1;
#pragma unroll
      for (int t = 0; t < 4; ++t) p[rb][kq][t] = __builtin_amdgcn_exp2f(fmaf(S[rb][kq][t], qk_scale, POFF - mref[rb]));
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  uint64_t P[2];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    float sum = 0.f;
#pragma unroll
    for (int kq = 0; kq < 2; ++kq)
#pragma unroll
      for (int t = 0; t < 4; ++t) sum += p[rb][kq][t];
    lsum[rb] += sum;
    P[rb] = pack_p(p[rb]);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    S[i][0] = Sn[i][0];
    S[i][1] = Sn[i][1];
  }
  uint64_t va[VD + 1];
#pragma unroll
  for (int db = 0; db < VD; ++db) va[db] = *(const uint64_t*)(vread + (o.vld ^ ((db & 3) << 5)) + 512 * db);
  pre_pv_fence();
#pragma unroll
  for (int db = 0; db < 32; ++db) {
    if (db + VD < 32)
      va[(db + VD) % (VD + 1)] = *(const uint64_t*)(vread + (o.vld ^ (((db + VD) & 3) << 5)) + 512 * (db + VD));
    const uint64_t a = va[db % (VD + 1)];
    mfma_acc(acc[0][db], a, P[0]);
    mfma_acc(acc[1][db], a, P[1]);
    __builtin_amdgcn_sched_barrier(0);
  }
}

// a new max of any row of a 16-row block (in the units the running max is kept in, so the check
// passes right after the rescale): the block's running max, sum and accumulator move to it
__device__ __forceinline__ void rescale_tile(const floatx4 (&S)[2][2], floatx4 (&acc)[2][32], float (&mref)[2],
                                             float (&lsum)[2], float qk_scale) {
  float mx[2];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    float a = fmaxf(fmaxf(S[rb][0][0], S[rb][0][1]), fmaxf(S[rb][0][2], S[rb][0][3]));
    float b = fmaxf(fmaxf(S[rb][1][0], S[rb][1][1]), fmaxf(S[rb][1][2], S[rb][1][3]));
    mx[rb] = fmaxf(a, b);
  }
  const uint64_t b0 = __builtin_amdgcn_ballot_w64(mx[0] * qk_scale > mref[0]);
  const uint64_t b1 = __builtin_amdgcn_ballot_w64(mx[1] * qk_scale > mref[1]);
  if (b0 | b1) {
    acc_fence();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      if (rb == 0 ? b0 != 0 : b1 != 0) {
        // the first tile (mref = -inf, alpha 0) finds the accumulator still zero
        const bool first = __builtin_amdgcn_readfirstlane(__float_as_uint(mref[rb])) == __float_as_uint(-INFINITY);
        float mn = fmaxf(mref[rb], wave_max_g(mx[rb]) * qk_scale);
        float alpha = __builtin_amdgcn_exp2f(mref[rb] - mn);
        mref[rb] = mn;
        lsum[rb] *= alpha;
        if (!first) {
#pragma unroll
          for (int db = 0; db < 32; ++db) acc_scale(acc[rb][db], alpha);
        }
      }
    }
  }
}

__device__ __forceinline__ void p_tile(const floatx4 (&S)[2][2], const float (&mref)[2], float (&lsum)[2],
                                       uint64_t (&P)[2], float qk_scale) {
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    float p[2][4];
    float s = 0.f;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        p[kb][t] = __builtin_amdgcn_exp2f(fmaf(S[rb][kb][t], qk_scale, POFF - mref[rb]));
        s += p[kb][t];
      }
    lsum[rb] += s;
    P[rb] = pack_p(p);
  }
}
#endif  // __gfx942__

__global__ __launch_bounds__(256, 1) void ua_long_prefill_gfx942_kernel(
    uint16_t* __restrict__ out, const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ bt, const int* __restrict__ seq_lens,
    const int* __restrict__ cu_q, float scale, const float* __restrict__ qd, const float* __restrict__ kd,
    const float* __restrict__ vd, int num_seqs, int bt_stride, int q_s0, int q_s1, int o_s0, int o_s1,
    long k_s0, int k_s1, int k_s2, long v_s0, int v_s1, int v_s2, int n_kv, int n_qb, int n_unsplit, int nseg,
    float* __restrict__ part, int* __restrict__ part_rows) {
#if defined(__gfx942__)
  __shared__ __attribute__((aligned(16))) uint8_t smem[4 * KBYTES];
#define kbuf(i) (smem + (i) * KBYTES)
#define vbuf(i) (smem + (2 + (i)) * KBYTES)

  // work items (KV head, query block) longest first, item i = (head i % n_kv, block n_qb - 1 - i / n_kv),
  // blocks numbered as AITER's (start // BQ + seq); items from n_unsplit on are split into nseg segments
  // of their full key tiles (segment-major, so a round of segments reads one key range), whose partial
  // outputs ua_long_prefill_gfx942_combine merges: the last round's items then fill the GPU
  const int id = blockIdx.x;
  int item = id, seg = 0, nsg = 1;
  if (id >= n_unsplit) {
    const int nsplit = n_kv * n_qb - n_unsplit;
    seg = (id - n_unsplit) / nsplit;
    item = n_unsplit + (id - n_unsplit) % nsplit;
    nsg = nseg;
  }
  const int kv_head = item % n_kv;
  const int qb = n_qb - 1 - item / n_kv;
  const int sidx = item - n_unsplit;  // the split item's index (partial outputs, row map)
  int lo = 0, hi = num_seqs;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    int val = cu_q[mid] / BQ + mid;
    if (val <= qb) lo = mid + 1; else hi = mid;
  }
  const int seq = lo - 1;
  const int q_start = cu_q[seq];
  const int q_len = cu_q[seq + 1] - q_start;
  const int qb_local = qb - (q_start / BQ + seq);
  if (qb_local * BQ >= q_len) {
    if (nsg > 1 && seg == 0 && threadIdx.x < 128) part_rows[sidx * 128 + threadIdx.x] = -1;
    return;
  }
  const int seq_len = seq_lens[seq];
  const int ctx = seq_len - q_len;

  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, l16 = lane & 15, g = lane >> 4;
  const int* bt_row = bt + (long)seq * bt_stride;
  const uint8_t* khead = kc + (long)kv_head * k_s2;
  const uint8_t* vhead = vc + (long)kv_head * v_s2;

  // Q^T operands: row m = 32w + 16rb + l16 -> token 4w + 2rb + l16/8, head l16%8; dims 128g ..
  uint64_t Q[2][16];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    int tok = qb_local * BQ + 4 * w + 2 * rb + (l16 >> 3);
    const uint8_t* qp = q + (long)(q_start + tok) * q_s0 + (long)(kv_head * QPK + (l16 & 7)) * q_s1 + 128 * g;
    bool ok = tok < q_len;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      u32x4 v = ok ? *(const u32x4*)(qp + 16 * i) : u32x4{0, 0, 0, 0};
      Q[rb][2 * i] = (uint64_t)v[0] | ((uint64_t)v[1] << 32);
      Q[rb][2 * i + 1] = (uint64_t)v[2] | ((uint64_t)v[3] << 32);
    }
  }
  const float qk_scale = scale * 1.4426950408889634f * qd[0] * kd[0];
  const float v_scale = vd[0];

  floatx4 acc[2][32];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb)
#pragma unroll
    for (int db = 0; db < 32; ++db) acc[rb][db] = floatx4{0, 0, 0, 0};
  float mref[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.f, 0.f};

  // tiles every row of the block sees whole, then the diagonal ones; a segment takes the full tiles
  // [f0, f1), the last one the diagonal tiles too
  const int first_lim = ctx + qb_local * BQ + 1;
  const int last_lim = min(ctx + qb_local * BQ + BQ, seq_len);
  const int n_full = first_lim / TILE;
  const int f0 = (int)((long)n_full * seg / nsg), f1 = (int)((long)n_full * (seg + 1) / nsg);
  const int n_all = seg == nsg - 1 ? (last_lim + TILE - 1) / TILE : f1;

  // the block table in two VGPR windows of 64 pages (lane i: pages wb + i and wb + 64 + i), read with
  // v_readlane: no scalar loads in the loop (their lgkmcnt would drain the LDS reads)
  const int n_pages = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  int wb = (f0 / TPB) & ~63;
  int bt_lo = wb + lane < n_pages ? bt_row[wb + lane] : 0;
  int bt_hi = wb + 64 + lane < n_pages ? bt_row[wb + 64 + lane] : 0;
  auto page = [&](int p) -> long {
    int idx = p - wb;
    return idx < 64 ? __builtin_amdgcn_readlane(bt_lo, idx) : __builtin_amdgcn_readlane(bt_hi, idx - 64);
  };
  auto advance = [&](int p) {  // keep page p (and p + 1) inside the windows
    if (p - wb >= 64) {
      wb += 64;
      bt_lo = bt_hi;
      bt_hi = wb + 64 + lane < n_pages ? bt_row[wb + 64 + lane] : 0;
    }
  };
  auto kpage = [&](int j) {
    long blk = page(j / TPB);
    return khead + blk * k_s0 + (long)((j % TPB) * TILE) * k_s1;
  };
  auto vpage = [&](int j) {
    long blk = page(j / TPB);
    return vhead + blk * v_s0 + (long)((j % TPB) * TILE) * v_s1;
  };

  floatx4 S[2][2];
  uint64_t P[2];
  KV r;
  Off off;
  make_off(off, tid);
  if (f1 > f0) {
    const int last = f1 - 1;
    {  // the first three tiles' loads in flight together
      KV r1;
      load_k(r1, kpage(f0), k_s1, tid);
      load_v(r1, vpage(f0), v_s1, tid);
      load_k(r, kpage(min(f0 + 1, last)), k_s1, tid);
      load_v(r, vpage(min(f0 + 1, last)), v_s1, tid);
      store_k(r1, kbuf(0), off);
      store_vt(r1, vbuf(0), off);
      load_k(r1, kpage(min(f0 + 2, last)), k_s1, tid);
      store_k(r, kbuf(1), off);
#pragma unroll
      for (int m = 0; m < 4; ++m) r.k[m] = r1.k[m];
    }
    __syncthreads();
    qk_tile(S, Q, kbuf(0), off);
    __syncthreads();
    // iteration j (i = j - f0): S(j) in registers, K(j+1) in kbuf((i+1)&1), V(j) in vbuf(i&1); K(j+2) and
    // V(j+1) in registers go to the buffers read in iteration j-1, K(j+3) and V(j+2) are loaded into them
    for (int j = f0; j < f1; ++j) {
      const int i = j - f0;
      opaque(off);
      rescale_tile(S, acc, mref, lsum, qk_scale);
      advance(min(j + 2, last) / TPB);
      fused_tile(S, Q, acc, mref, lsum, qk_scale, kbuf((i + 1) & 1), vbuf(i & 1), kbuf(i & 1), vbuf((i + 1) & 1),
                 r, off, kpage(min(j + 3, last)), vpage(min(j + 2, last)), k_s1, v_s1, tid);
      __syncthreads();
    }
  }
  // the diagonal tiles: causal mask, keys past seq_len zeroed
  for (int j = f1; j < n_all; ++j) {
    const int nvalid = min(TILE, seq_len - j * TILE);
    advance(j / TPB);
    load_k_masked(r, kpage(j), k_s1, tid, nvalid);
    load_v_masked(r, vpage(j), v_s1, tid, nvalid);
    __syncthreads();
    store_k(r, kbuf(0), off);
    store_vt(r, vbuf(0), off);
    __syncthreads();
    qk_tile(S, Q, kbuf(0), off);
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      int tok = qb_local * BQ + 4 * w + 2 * rb + (l16 >> 3);
      int lim = ctx + tok + 1;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb)
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          int kpos = j * TILE + 16 * kb + 4 * g + t;
          if (kpos >= lim) S[rb][kb][t] = -INFINITY;
        }
    }
    rescale_tile(S, acc, mref, lsum, qk_scale);
    p_tile(S, mref, lsum, P, qk_scale);
    pv_tile(acc, P, vbuf(0), off);
  }

  acc_fence();
  if (nsg > 1) {  // the unnormalized output, its running max and sum, and (segment 0) the rows' output offsets
    float* po = part + (long)(sidx * nseg + seg) * PSTRIDE;
#pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      const int row = 32 * w + 16 * rb + l16;
      const float L = wave_sum_g(lsum[rb]);
#pragma unroll
      for (int db = 0; db < 32; ++db) *(floatx4*)(po + row * HEAD + 16 * db + 4 * g) = acc_get(acc[rb][db]) * v_scale;
      if (g == 0) {
        po[128 * HEAD + row] = mref[rb];
        po[128 * HEAD + 128 + row] = L;
        if (seg == 0) {
          const int tok = qb_local * BQ + 4 * w + 2 * rb + (l16 >> 3);
          part_rows[sidx * 128 + row] =
              tok < q_len ? (q_start + tok) * o_s0 + (kv_head * QPK + (l16 & 7)) * o_s1 : -1;
        }
      }
    }
    return;
  }
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    int tok = qb_local * BQ + 4 * w + 2 * rb + (l16 >> 3);
    float L = wave_sum_g(lsum[rb]);
    float f = v_scale / L;
    if (tok < q_len) {
      uint16_t* op = out + (long)(q_start + tok) * o_s0 + (long)(kv_head * QPK + (l16 & 7)) * o_s1 + 4 * g;
#pragma unroll
      for (int db = 0; db < 32; ++db) {
        floatx4 o = acc_get(acc[rb][db]) * f;
        u32x2 pk;
        pk[0] = (uint32_t)f2bf(o[0]) | ((uint32_t)f2bf(o[1]) << 16);
        pk[1] = (uint32_t)f2bf(o[2]) | ((uint32_t)f2bf(o[3]) << 16);
        *(u32x2*)(op + 16 * db) = pk;
      }
    }
  }
#undef kbuf
#undef vbuf
#endif  // __gfx942__
}

// Merges the segments of the split items of ua_long_prefill_gfx942_kernel: row b % 128 of split item
// b / 128, 4 dims per thread
__global__ __launch_bounds__(128) void ua_long_prefill_gfx942_combine(uint16_t* __restrict__ out,
                                                                const float* __restrict__ part,
                                                                const int* __restrict__ part_rows, int nseg) {
#if defined(__gfx942__)
  const int sidx = blockIdx.x >> 7, row = blockIdx.x & 127;
  const int dst = part_rows[blockIdx.x];
  if (dst < 0) return;
  const float* p0 = part + (long)sidx * nseg * PSTRIDE;
  float M = -INFINITY;
  for (int s = 0; s < nseg; ++s) M = fmaxf(M, p0[(long)s * PSTRIDE + 128 * HEAD + row]);
  floatx4 o = {0, 0, 0, 0};
  float L = 0.f;
  for (int s = 0; s < nseg; ++s) {
    const float* ps = p0 + (long)s * PSTRIDE;
    const float wgt = __builtin_amdgcn_exp2f(ps[128 * HEAD + row] - M);  // 0 for an empty segment (-inf)
    L += wgt * ps[128 * HEAD + 128 + row];
    o += wgt * *(const floatx4*)(ps + row * HEAD + 4 * threadIdx.x);
  }
  o *= 1.f / L;
  u32x2 pk;
  pk[0] = (uint32_t)f2bf(o[0]) | ((uint32_t)f2bf(o[1]) << 16);
  pk[1] = (uint32_t)f2bf(o[2]) | ((uint32_t)f2bf(o[3]) << 16);
  *(u32x2*)(out + dst + 4 * threadIdx.x) = pk;
#endif  // __gfx942__
}

}  // namespace

namespace aiter {

void unified_attention_long_prefill_gfx942(const aiter_tensor_t& out,
                                           const aiter_tensor_t& q,
                                           const aiter_tensor_t& k_cache,
                                           const aiter_tensor_t& v_cache,
                                           const aiter_tensor_t& block_table,
                                           const aiter_tensor_t& seqused_k,
                                           const aiter_tensor_t& cu_seqlens_q,
                                           float softmax_scale,
                                           const aiter_tensor_t& q_descale,
                                           const aiter_tensor_t& k_descale,
                                           const aiter_tensor_t& v_descale,
                                           int num_seqs,
                                           int num_unsplit,
                                           int num_segments,
                                           const aiter_tensor_t& part,
                                           const aiter_tensor_t& part_rows)
{
    AITER_CHECK(q.dtype() == AITER_DTYPE_fp8 && k_cache.dtype() == AITER_DTYPE_fp8 &&
                    v_cache.dtype() == AITER_DTYPE_fp8,
                "unified_attention_long_prefill_gfx942: FP8 q and KV only");
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16, "unified_attention_long_prefill_gfx942: BF16 output only");
    AITER_CHECK(q.dim() == 3 && out.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4,
                "unified_attention_long_prefill_gfx942: q, out [tokens, heads, 512], KV [blocks, 64, kv heads, 512]");
    const int64_t num_tokens = q.size(0), num_kv_heads = k_cache.size(2);
    AITER_CHECK(q.size(2) == HEAD && out.size(2) == HEAD && k_cache.size(3) == HEAD && v_cache.size(3) == HEAD,
                "unified_attention_long_prefill_gfx942: head size 512 only");
    AITER_CHECK(k_cache.size(1) == BLOCK_SIZE && v_cache.size(1) == BLOCK_SIZE,
                "unified_attention_long_prefill_gfx942: KV pages of 64 tokens only");
    AITER_CHECK(q.size(1) == num_kv_heads * QPK && out.size(1) == q.size(1) && v_cache.size(2) == num_kv_heads,
                "unified_attention_long_prefill_gfx942: 8 query heads per KV head only");
    AITER_CHECK(q.stride(2) == 1 && out.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                "unified_attention_long_prefill_gfx942: contiguous head dimension only");
    const int64_t lim = int64_t(1) << 31;
    AITER_CHECK(q.stride(0) < lim && q.stride(1) < lim && out.stride(0) < lim && out.stride(1) < lim &&
                    k_cache.stride(1) < lim && k_cache.stride(2) < lim && v_cache.stride(1) < lim &&
                    v_cache.stride(2) < lim && block_table.stride(0) < lim,
                "unified_attention_long_prefill_gfx942: strides in 32 bits only");
    if(num_tokens == 0 || num_seqs == 0)
        return;

    // work items (KV head, query block of AITER's numbering), longest first; those from num_unsplit on
    // run as num_segments segments each, merged by the combine
    const int n_qb    = int(num_tokens / BQ + num_seqs);
    const int n_items = int(num_kv_heads) * n_qb;
    if(num_segments <= 1 || num_unsplit >= n_items)
    {
        num_unsplit  = n_items;
        num_segments = 1;
    }
    AITER_CHECK(num_unsplit >= 0, "unified_attention_long_prefill_gfx942: num_unsplit >= 0");
    const int nsplit = n_items - num_unsplit;
    if(nsplit > 0)
    {
        AITER_CHECK(part.dtype() == AITER_DTYPE_fp32 &&
                        int64_t(part.numel()) >= int64_t(nsplit) * num_segments * PSTRIDE,
                    "unified_attention_long_prefill_gfx942: part needs (items - num_unsplit) x num_segments x "
                    "(128 x 512 + 256) fp32");
        AITER_CHECK(part_rows.dtype() == AITER_DTYPE_i32 && int64_t(part_rows.numel()) >= int64_t(nsplit) * 128,
                    "unified_attention_long_prefill_gfx942: part_rows needs (items - num_unsplit) x 128 int32");
    }
    const hipStream_t stream = aiter::getCurrentHIPStream();
    ua_long_prefill_gfx942_kernel<<<dim3(num_unsplit + nsplit * num_segments), dim3(256), 0, stream>>>(
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(k_cache.data_ptr()),
        static_cast<const uint8_t*>(v_cache.data_ptr()),
        static_cast<const int*>(block_table.data_ptr()),
        static_cast<const int*>(seqused_k.data_ptr()),
        static_cast<const int*>(cu_seqlens_q.data_ptr()),
        softmax_scale,
        static_cast<const float*>(q_descale.data_ptr()),
        static_cast<const float*>(k_descale.data_ptr()),
        static_cast<const float*>(v_descale.data_ptr()),
        num_seqs,
        int(block_table.stride(0)),
        int(q.stride(0)),
        int(q.stride(1)),
        int(out.stride(0)),
        int(out.stride(1)),
        long(k_cache.stride(0)),
        int(k_cache.stride(1)),
        int(k_cache.stride(2)),
        long(v_cache.stride(0)),
        int(v_cache.stride(1)),
        int(v_cache.stride(2)),
        int(num_kv_heads),
        n_qb,
        num_unsplit,
        num_segments,
        nsplit > 0 ? static_cast<float*>(part.data_ptr()) : nullptr,
        nsplit > 0 ? static_cast<int*>(part_rows.data_ptr()) : nullptr);
    HIP_CALL_LAUNCH(hipGetLastError());
    if(nsplit > 0)
    {
        ua_long_prefill_gfx942_combine<<<dim3(nsplit * 128), dim3(128), 0, stream>>>(
            static_cast<uint16_t*>(out.data_ptr()),
            static_cast<const float*>(part.data_ptr()),
            static_cast<const int*>(part_rows.data_ptr()),
            num_segments);
        HIP_CALL_LAUNCH(hipGetLastError());
    }
}

}  // namespace aiter
