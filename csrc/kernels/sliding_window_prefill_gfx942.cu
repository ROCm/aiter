// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx942 HIP kernel for sliding-window prefill and extend calls of paged attention at head size 256: a
// chunk's BF16 queries over FP8 (e4m3fnuz) KV pages of 32 tokens in place, 2 query heads per KV head, the
// window's band of keys only, FP8 q and P, BF16 out (Gemma 4 31B's 50 sliding-window layers, window 1024).
// It replaces, for these calls, an FP8-to-BF16 gather of the last q + window keys followed by a BF16
// flash-attention forward: on MI300X it is 2.40x that path time-weighted over the shapes a coding-agent
// trace replay runs (1.97-2.48x per shape), at 49% of the measured FP8 MFMA peak.
//
// One workgroup of 4 waves per work item (KV head, block of 64 query tokens x 2 query heads = 128 rows);
// each wave owns 32 rows (two 16-row MFMA blocks), so every K and V fragment read from LDS feeds two MFMAs.
// The 32 x 256 fp32 output accumulator of a wave is 128 AGPRs (a0-a127, named in inline asm so the
// compiler never moves it; the module builds with -amdgpu-spill-vgpr-to-agpr=0), so two workgroups fit a
// CU (two waves per SIMD) and one wave's softmax runs in the other's MFMA time.
//
// A row at position pos sees the keys pos - window_left .. pos. An item walks the 32-key tiles from its
// first row's window start to its last row's position (about 35 tiles for 64 rows at window 1024); the
// tiles at both ends of the band are masked per row (a wave-uniform branch), the ones in between are not.
// Online softmax with a lazy rescale: a wave-uniform branch per 16-row block rescales the accumulator only
// when a row's tile max exceeds its reference max m by more than DELTA (2.5, log2 units); P = exp2(s - m +
// POFF) before its FP8 cast, so P <= 2^(POFF + DELTA) = 2^7.5 stays under the FP8 maximum (240) and values
// under 2^-15 of m flush. The running max starts at a finite floor (MFLOOR), so a row whose first tiles are
// all masked gets P = 0 there, never NaN.
//
// Orientation (16x16x32 FP8 MFMA, D[m][n] = sum_k A[m][k] B[k][n]; A: m = lane%16, k = 8*(lane/16)+s;
// B: n = lane%16, k = 8*(lane/16)+s; D: n = lane%16, m = 4*(lane/16)+t):
//   S^T = K . Q^T   A = K (m = key), B = Q^T (n = row): a lane holds scores of one row, no transposes
//   O^T = V^T . P^T A = V^T (m = dim), B = P^T (n = row, k = the 8 keys the lane already holds)
// QK's k-step ks of lane group g covers dims 64g + 8ks .. +7; PV's k index 8g+s is key 4g+s (s<4) or
// 16+4g+s-4.
//
// LDS (32 KB): K[2][32 keys][256] (16-byte chunks XOR-swizzled by key&7) and V^T[2][256 dims][32 keys]
// (rows permuted and 8-byte slots swizzled so the transposed writes and the operand reads are free of
// bank conflicts), double-buffered, one barrier per 32-key tile, the K/V global loads a whole tile ahead of
// their LDS stores. Keys at or past the sequence's length read as 0 in V (their page slots may hold
// anything, NaN codes included) and are masked in S.
//
// Work items are numbered as the unified-attention kernels number their query blocks (start // 64 + seq),
// the last block first.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include "sliding_window_prefill_gfx942.h"

namespace {

typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));

#ifndef POFF
#define POFF 5.0f
#endif
#ifndef DELTA
#define DELTA 2.5f
#endif
#ifndef KD
#define KD 1
#endif
#ifndef VD
#define VD 2
#endif
#ifndef WPC
#define WPC 2  // workgroups per CU (launch bound)
#endif

constexpr int HEAD = 256, QPK = 2, TILE = 32, BQ = 64;
constexpr int KBYTES = TILE * HEAD;  // 8 KB per K or V tile
constexpr float MFLOOR = -1.0e30f;   // the running max's start: exp2(-inf - MFLOOR) = 0

#if defined(__gfx942__)
__device__ __forceinline__ floatx4 mfma(uint64_t a, uint64_t b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8((long)a, (long)b, c, 0, 0, 0);
}

// The accumulator lives only in inline asm: block n = 16 rb + db is a[4n:4n+3] by name in every asm that
// touches it (each clobbers what it writes, zero_acc all 128), never a C value (iter-49: "+a" operands spill
// once the rescale sits behind a branch). Inline asm is opaque to the hazard recognizer: VALU reads of the
// accumulator go after acc_fence(), which waits out the MFMA latency; the P operand written by VALU goes in
// after pre_pv_fence().
template <int N> __device__ __forceinline__ void mfma_pin(uint64_t v, uint64_t p);  // O^T += V^T . P^T
template <int N> __device__ __forceinline__ floatx4 get_pin();
template <int N> __device__ __forceinline__ void scale_pin(float alpha);
#define ACC_PIN(N, R0, R1, R2, R3)                                                                              \
  template <> __device__ __forceinline__ void mfma_pin<N>(uint64_t v, uint64_t p) {                             \
    asm volatile("v_mfma_f32_16x16x32_fp8_fp8 a[" #R0 ":" #R3 "], %0, %1, a[" #R0 ":" #R3 "]"                  \
                 :                                                                                              \
                 : "v"(v), "v"(p)                                                                               \
                 : "a" #R0, "a" #R1, "a" #R2, "a" #R3);                                                         \
  }                                                                                                             \
  template <> __device__ __forceinline__ floatx4 get_pin<N>() {                                                 \
    float x0, x1, x2, x3;                                                                                       \
    asm volatile("v_accvgpr_read_b32 %0, a" #R0 "\n\tv_accvgpr_read_b32 %1, a" #R1 "\n\t"                       \
                 "v_accvgpr_read_b32 %2, a" #R2 "\n\tv_accvgpr_read_b32 %3, a" #R3                                  \
                 : "=v"(x0), "=v"(x1), "=v"(x2), "=v"(x3));                                                     \
    return floatx4{x0, x1, x2, x3};                                                                             \
  }                                                                                                             \
  template <> __device__ __forceinline__ void scale_pin<N>(float alpha) {                                       \
    float t0, t1, t2, t3;                                                                                       \
    asm volatile("v_accvgpr_read_b32 %0, a" #R0 "\n\tv_accvgpr_read_b32 %1, a" #R1 "\n\t"                       \
                 "v_accvgpr_read_b32 %2, a" #R2 "\n\tv_accvgpr_read_b32 %3, a" #R3 "\n\t"                         \
                 "v_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\t"   \
                 "v_accvgpr_write_b32 a" #R0 ", %0\n\tv_accvgpr_write_b32 a" #R1 ", %1\n\t"                       \
                 "v_accvgpr_write_b32 a" #R2 ", %2\n\tv_accvgpr_write_b32 a" #R3 ", %3"                             \
                 : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)                                                   \
                 : "v"(alpha)                                                                                   \
                 : "a" #R0, "a" #R1, "a" #R2, "a" #R3);                                                         \
  }
ACC_PIN(0, 0, 1, 2, 3)
ACC_PIN(1, 4, 5, 6, 7)
ACC_PIN(2, 8, 9, 10, 11)
ACC_PIN(3, 12, 13, 14, 15)
ACC_PIN(4, 16, 17, 18, 19)
ACC_PIN(5, 20, 21, 22, 23)
ACC_PIN(6, 24, 25, 26, 27)
ACC_PIN(7, 28, 29, 30, 31)
ACC_PIN(8, 32, 33, 34, 35)
ACC_PIN(9, 36, 37, 38, 39)
ACC_PIN(10, 40, 41, 42, 43)
ACC_PIN(11, 44, 45, 46, 47)
ACC_PIN(12, 48, 49, 50, 51)
ACC_PIN(13, 52, 53, 54, 55)
ACC_PIN(14, 56, 57, 58, 59)
ACC_PIN(15, 60, 61, 62, 63)
ACC_PIN(16, 64, 65, 66, 67)
ACC_PIN(17, 68, 69, 70, 71)
ACC_PIN(18, 72, 73, 74, 75)
ACC_PIN(19, 76, 77, 78, 79)
ACC_PIN(20, 80, 81, 82, 83)
ACC_PIN(21, 84, 85, 86, 87)
ACC_PIN(22, 88, 89, 90, 91)
ACC_PIN(23, 92, 93, 94, 95)
ACC_PIN(24, 96, 97, 98, 99)
ACC_PIN(25, 100, 101, 102, 103)
ACC_PIN(26, 104, 105, 106, 107)
ACC_PIN(27, 108, 109, 110, 111)
ACC_PIN(28, 112, 113, 114, 115)
ACC_PIN(29, 116, 117, 118, 119)
ACC_PIN(30, 120, 121, 122, 123)
ACC_PIN(31, 124, 125, 126, 127)

__device__ __forceinline__ void zero_acc() {
  asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a1, 0\n\tv_accvgpr_write_b32 a2, 0\n\tv_accvgpr_write_b32 a3, 0\n\tv_accvgpr_write_b32 a4, 0\n\tv_accvgpr_write_b32 a5, 0\n\tv_accvgpr_write_b32 a6, 0\n\tv_accvgpr_write_b32 a7, 0\n\tv_accvgpr_write_b32 a8, 0\n\tv_accvgpr_write_b32 a9, 0\n\tv_accvgpr_write_b32 a10, 0\n\tv_accvgpr_write_b32 a11, 0\n\tv_accvgpr_write_b32 a12, 0\n\tv_accvgpr_write_b32 a13, 0\n\tv_accvgpr_write_b32 a14, 0\n\tv_accvgpr_write_b32 a15, 0\n\tv_accvgpr_write_b32 a16, 0\n\tv_accvgpr_write_b32 a17, 0\n\tv_accvgpr_write_b32 a18, 0\n\tv_accvgpr_write_b32 a19, 0\n\tv_accvgpr_write_b32 a20, 0\n\tv_accvgpr_write_b32 a21, 0\n\tv_accvgpr_write_b32 a22, 0\n\tv_accvgpr_write_b32 a23, 0\n\tv_accvgpr_write_b32 a24, 0\n\tv_accvgpr_write_b32 a25, 0\n\tv_accvgpr_write_b32 a26, 0\n\tv_accvgpr_write_b32 a27, 0\n\tv_accvgpr_write_b32 a28, 0\n\tv_accvgpr_write_b32 a29, 0\n\tv_accvgpr_write_b32 a30, 0\n\tv_accvgpr_write_b32 a31, 0\n\tv_accvgpr_write_b32 a32, 0\n\tv_accvgpr_write_b32 a33, 0\n\tv_accvgpr_write_b32 a34, 0\n\tv_accvgpr_write_b32 a35, 0\n\tv_accvgpr_write_b32 a36, 0\n\tv_accvgpr_write_b32 a37, 0\n\tv_accvgpr_write_b32 a38, 0\n\tv_accvgpr_write_b32 a39, 0\n\tv_accvgpr_write_b32 a40, 0\n\tv_accvgpr_write_b32 a41, 0\n\tv_accvgpr_write_b32 a42, 0\n\tv_accvgpr_write_b32 a43, 0\n\tv_accvgpr_write_b32 a44, 0\n\tv_accvgpr_write_b32 a45, 0\n\tv_accvgpr_write_b32 a46, 0\n\tv_accvgpr_write_b32 a47, 0\n\tv_accvgpr_write_b32 a48, 0\n\tv_accvgpr_write_b32 a49, 0\n\tv_accvgpr_write_b32 a50, 0\n\tv_accvgpr_write_b32 a51, 0\n\tv_accvgpr_write_b32 a52, 0\n\tv_accvgpr_write_b32 a53, 0\n\tv_accvgpr_write_b32 a54, 0\n\tv_accvgpr_write_b32 a55, 0\n\tv_accvgpr_write_b32 a56, 0\n\tv_accvgpr_write_b32 a57, 0\n\tv_accvgpr_write_b32 a58, 0\n\tv_accvgpr_write_b32 a59, 0\n\tv_accvgpr_write_b32 a60, 0\n\tv_accvgpr_write_b32 a61, 0\n\tv_accvgpr_write_b32 a62, 0\n\tv_accvgpr_write_b32 a63, 0\n\tv_accvgpr_write_b32 a64, 0\n\tv_accvgpr_write_b32 a65, 0\n\tv_accvgpr_write_b32 a66, 0\n\tv_accvgpr_write_b32 a67, 0\n\tv_accvgpr_write_b32 a68, 0\n\tv_accvgpr_write_b32 a69, 0\n\tv_accvgpr_write_b32 a70, 0\n\tv_accvgpr_write_b32 a71, 0\n\tv_accvgpr_write_b32 a72, 0\n\tv_accvgpr_write_b32 a73, 0\n\tv_accvgpr_write_b32 a74, 0\n\tv_accvgpr_write_b32 a75, 0\n\tv_accvgpr_write_b32 a76, 0\n\tv_accvgpr_write_b32 a77, 0\n\tv_accvgpr_write_b32 a78, 0\n\tv_accvgpr_write_b32 a79, 0\n\tv_accvgpr_write_b32 a80, 0\n\tv_accvgpr_write_b32 a81, 0\n\tv_accvgpr_write_b32 a82, 0\n\tv_accvgpr_write_b32 a83, 0\n\tv_accvgpr_write_b32 a84, 0\n\tv_accvgpr_write_b32 a85, 0\n\tv_accvgpr_write_b32 a86, 0\n\tv_accvgpr_write_b32 a87, 0\n\tv_accvgpr_write_b32 a88, 0\n\tv_accvgpr_write_b32 a89, 0\n\tv_accvgpr_write_b32 a90, 0\n\tv_accvgpr_write_b32 a91, 0\n\tv_accvgpr_write_b32 a92, 0\n\tv_accvgpr_write_b32 a93, 0\n\tv_accvgpr_write_b32 a94, 0\n\tv_accvgpr_write_b32 a95, 0\n\tv_accvgpr_write_b32 a96, 0\n\tv_accvgpr_write_b32 a97, 0\n\tv_accvgpr_write_b32 a98, 0\n\tv_accvgpr_write_b32 a99, 0\n\tv_accvgpr_write_b32 a100, 0\n\tv_accvgpr_write_b32 a101, 0\n\tv_accvgpr_write_b32 a102, 0\n\tv_accvgpr_write_b32 a103, 0\n\tv_accvgpr_write_b32 a104, 0\n\tv_accvgpr_write_b32 a105, 0\n\tv_accvgpr_write_b32 a106, 0\n\tv_accvgpr_write_b32 a107, 0\n\tv_accvgpr_write_b32 a108, 0\n\tv_accvgpr_write_b32 a109, 0\n\tv_accvgpr_write_b32 a110, 0\n\tv_accvgpr_write_b32 a111, 0\n\tv_accvgpr_write_b32 a112, 0\n\tv_accvgpr_write_b32 a113, 0\n\tv_accvgpr_write_b32 a114, 0\n\tv_accvgpr_write_b32 a115, 0\n\tv_accvgpr_write_b32 a116, 0\n\tv_accvgpr_write_b32 a117, 0\n\tv_accvgpr_write_b32 a118, 0\n\tv_accvgpr_write_b32 a119, 0\n\tv_accvgpr_write_b32 a120, 0\n\tv_accvgpr_write_b32 a121, 0\n\tv_accvgpr_write_b32 a122, 0\n\tv_accvgpr_write_b32 a123, 0\n\tv_accvgpr_write_b32 a124, 0\n\tv_accvgpr_write_b32 a125, 0\n\tv_accvgpr_write_b32 a126, 0\n\tv_accvgpr_write_b32 a127, 0"
               :
               :
               : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127");
}

template <int I, int E, class F> __device__ __forceinline__ void unroll(F&& f) {
  if constexpr (I < E) {
    f(std::integral_constant<int, I>{});
    unroll<I + 1, E>(f);
  }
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
  u32x4 k[2];
  u32x2 v[4];
};

// thread t: K key t>>3, 16-byte chunks (t&7) + 8m; V keys 4(t&7)+i, dims 16(t>>4) + 8((t>>3)&1) .. +7
__device__ __forceinline__ const uint8_t* k_src(const uint8_t* kpage, int k_s1, int tid) {
  return kpage + (long)(tid >> 3) * k_s1 + (tid & 7) * 16;
}

__device__ __forceinline__ const uint8_t* v_src(const uint8_t* vpage, int v_s1, int tid) {
  return vpage + (long)(4 * (tid & 7)) * v_s1 + (tid >> 4) * 16 + ((tid >> 3) & 1) * 8;
}

__device__ __forceinline__ void load_k(KV& r, const uint8_t* kpage, int k_s1, int tid) {
  const uint8_t* p = k_src(kpage, k_s1, tid);
#pragma unroll
  for (int m = 0; m < 2; ++m) r.k[m] = *(const u32x4*)(p + m * 128);
}

// keys at or past nvalid read as 0
__device__ __forceinline__ void load_v(KV& r, const uint8_t* vpage, int v_s1, int tid, int nvalid) {
  const uint8_t* p = v_src(vpage, v_s1, tid);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    r.v[i] = (4 * (tid & 7) + i) < nvalid ? *(const u32x2*)(p + (long)i * v_s1) : u32x2{0, 0};
}

// per-lane LDS offsets; every access is base ^ const (+ immediate), recomputed in the loop (opaque())
struct Off {
  int kst;  // K store: key*256 + ((t&7) ^ (key&7))*16, + 128 m
  int vst;  // V^T store, the thread's half h folded in: (512dg + 32(dg&3) + 8(q&3) + 4(q>>2)) ^ (h<<4), + 256h
  int kld;  // K operand: l16*256 + 16((4g) ^ (l16&7)), ^ (kp<<4), + 4096 kb
  int vld;  // V^T operand: 32 l16 + 8 slot, ^ (x<<5) for x = db&3, + 512 db
};

__device__ __forceinline__ void make_off(Off& o, int tid) {
  const int lane = tid & 63, l16 = lane & 15, g = lane >> 4;
  const int key = tid >> 3;
  o.kst = key * HEAD + (((tid & 7) ^ (key & 7)) << 4);
  const int q = tid & 7, dg = tid >> 4, h = (tid >> 3) & 1;
  o.vst = ((512 * dg + 32 * (dg & 3) + 8 * (q & 3) + 4 * (q >> 2)) ^ (h << 4)) + 256 * h;
  o.kld = l16 * HEAD + 16 * ((4 * g) ^ (l16 & 7));
  const int slot = g ^ ((l16 >> 2) & 3);
  o.vld = 32 * l16 + 8 * slot;
}

__device__ __forceinline__ void opaque(Off& o) {
  asm volatile("" : "+v"(o.kst), "+v"(o.vst), "+v"(o.kld), "+v"(o.vld));
}

__device__ __forceinline__ void store_k(const KV& r, uint8_t* kb, const Off& o) {
#pragma unroll
  for (int m = 0; m < 2; ++m) *(u32x4*)(kb + o.kst + 128 * m) = r.k[m];
}

// dims 16dg + 4(2h + kk) .. +3 of the thread's 4 keys: a 4x4 byte transpose, one dword (4 keys) per dim row
__device__ __forceinline__ void store_vt_part(const KV& r, uint8_t* vb, const Off& off, const int kk) {
  uint32_t w0 = r.v[0][kk], w1 = r.v[1][kk], w2 = r.v[2][kk], w3 = r.v[3][kk];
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
  for (int bb = 0; bb < 4; ++bb) *(uint32_t*)(vb + (off.vst ^ ((bb << 5) | (kk << 3))) + 128 * kk) = o[bb];
}

__device__ __forceinline__ void store_vt(const KV& r, uint8_t* vb, const Off& off) {
  store_vt_part(r, vb, off, 0);
  store_vt_part(r, vb, off, 1);
}

// S^T of one tile for the wave's 2 row blocks: S[rb][kb] (keys 16kb + 4g + t)
__device__ __forceinline__ void qk_tile(floatx4 (&S)[2][2], const uint64_t (&Q)[2][8], const uint8_t* kb_,
                                        const Off& o) {
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    S[0][kb] = floatx4{0, 0, 0, 0};
    S[1][kb] = floatx4{0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 4; ++kp) {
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

__device__ __forceinline__ uint64_t pack_p(const float (&p)[2][4]) {
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][0], p[0][1], 0, false);
  lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][2], p[0][3], lo, true);
  int hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][0], p[1][1], 0, false);
  hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][2], p[1][3], hi, true);
  return (uint64_t)(uint32_t)lo | ((uint64_t)(uint32_t)hi << 32);
}

// One tile of the main loop: QK(j+1) with the K(j+2) and V(j+1) stores at its start (each K store followed
// by the K(j+3) load into its registers, the V(j+2) loads after the V stores) and P(j)'s exponentials in its
// first half, then PV(j), the operand reads KD and VD groups ahead.
__device__ __forceinline__ void fused_tile(floatx4 (&S)[2][2], floatx4 (&Sn)[2][2], const uint64_t (&Q)[2][8],
                                           const float (&mref)[2], float (&lsum)[2],
                                           float qk_scale, const uint8_t* kread, const uint8_t* vread,
                                           uint8_t* kwrite, uint8_t* vwrite, KV& r, const Off& o,
                                           const uint8_t* knext, const uint8_t* vnext, int vvalid, int k_s1,
                                           int v_s1, int tid) {
  float p[2][2][4];
  uint64_t P[2];
  u32x4 ka[KD + 1];
  const uint8_t* kg = k_src(knext, k_s1, tid);
  const uint8_t* vg = v_src(vnext, v_s1, tid);
#pragma unroll
  for (int g = 0; g < KD; ++g) ka[g] = *(const u32x4*)(kread + (o.kld ^ ((g & 3) << 4)) + (g >> 2) * 16 * HEAD);
#pragma unroll
  for (int i = 0; i < 2; ++i) Sn[i][0] = Sn[i][1] = floatx4{0, 0, 0, 0};
  __builtin_amdgcn_sched_barrier(0);
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int kb = g >> 2, kp = g & 3;
    if (g + KD < 8)
      ka[(g + KD) % (KD + 1)] =
          *(const u32x4*)(kread + (o.kld ^ (((g + KD) & 3) << 4)) + ((g + KD) >> 2) * 16 * HEAD);
    const u32x4 a = ka[g % (KD + 1)];
    uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
    uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
    Sn[0][kb] = mfma(a0, Q[0][2 * kp], Sn[0][kb]);
    Sn[1][kb] = mfma(a0, Q[1][2 * kp], Sn[1][kb]);
    Sn[0][kb] = mfma(a1, Q[0][2 * kp + 1], Sn[0][kb]);
    Sn[1][kb] = mfma(a1, Q[1][2 * kp + 1], Sn[1][kb]);
    if (g < 2) {
      *(u32x4*)(kwrite + o.kst + 128 * g) = r.k[g];
      r.k[g] = *(const u32x4*)(kg + g * 128);
    }
    if (g >= 2 && g < 4) store_vt_part(r, vwrite, o, g - 2);
    if (g >= 4) {
      const int i = g - 4;
      r.v[i] = (4 * (tid & 7) + i) < vvalid ? *(const u32x2*)(vg + (long)i * v_s1) : u32x2{0, 0};
    }
    if (g < 4) {  // P(j) piece (rb, kq) in QK(j+1)'s first half, so S(j) dies before S(j+1)'s second key block
      const int rb = g >> 1, kq = g & 1;
#pragma unroll
      for (int t = 0; t < 4; ++t) p[rb][kq][t] = __builtin_amdgcn_exp2f(fmaf(S[rb][kq][t], qk_scale, POFF - mref[rb]));
      if (kq == 1) {
        float sum = 0.f;
#pragma unroll
        for (int q2 = 0; q2 < 2; ++q2)
#pragma unroll
          for (int t = 0; t < 4; ++t) sum += p[rb][q2][t];
        lsum[rb] += sum;
        P[rb] = pack_p(p[rb]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }
  uint64_t va[VD + 1];
#pragma unroll
  for (int db = 0; db < VD; ++db) va[db] = *(const uint64_t*)(vread + (o.vld ^ ((db & 3) << 5)) + 512 * db);
  pre_pv_fence();
  unroll<0, 16>([&](auto D) {
    constexpr int db = D;
    if constexpr (db + VD < 16)
      va[(db + VD) % (VD + 1)] = *(const uint64_t*)(vread + (o.vld ^ (((db + VD) & 3) << 5)) + 512 * (db + VD));
    const uint64_t a = va[db % (VD + 1)];
    mfma_pin<db>(a, P[0]);
    mfma_pin<16 + db>(a, P[1]);
    __builtin_amdgcn_sched_barrier(0);
  });
}

// the window mask of tile j for the lane's rows (keys 16kb + 4g + t of the tile): outside pos - wl .. pos
__device__ __forceinline__ void mask_tile(floatx4 (&S)[2][2], int j, const int (&pos)[2], int wl, int g) {
#pragma unroll
  for (int rb = 0; rb < 2; ++rb)
#pragma unroll
    for (int kb = 0; kb < 2; ++kb)
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int kpos = j * TILE + 16 * kb + 4 * g + t;
        if (kpos > pos[rb] || kpos < pos[rb] - wl) S[rb][kb][t] = -INFINITY;
      }
}

// a new max of any row of a 16-row block (in the units the running max is kept in, so the check passes
// right after the rescale): the block's running max, sum and accumulator move to it
__device__ __forceinline__ void rescale_tile(const floatx4 (&S)[2][2], float (&mref)[2],
                                             float (&lsum)[2], float qk_scale) {
  float mx[2];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    float a = fmaxf(fmaxf(S[rb][0][0], S[rb][0][1]), fmaxf(S[rb][0][2], S[rb][0][3]));
    float b = fmaxf(fmaxf(S[rb][1][0], S[rb][1][1]), fmaxf(S[rb][1][2], S[rb][1][3]));
    mx[rb] = fmaxf(a, b);
  }
  const uint64_t b0 = __builtin_amdgcn_ballot_w64(mx[0] * qk_scale > mref[0] + DELTA);
  const uint64_t b1 = __builtin_amdgcn_ballot_w64(mx[1] * qk_scale > mref[1] + DELTA);
  if (b0 | b1) {
    acc_fence();
    unroll<0, 2>([&](auto R) {
      constexpr int rb = R;
      if (rb == 0 ? b0 != 0 : b1 != 0) {
        // a block whose every row still has the floor finds the accumulator zero
        const bool first = __builtin_amdgcn_ballot_w64(mref[rb] != MFLOOR) == 0;
        float mn = fmaxf(mref[rb], wave_max_g(mx[rb]) * qk_scale);
        float alpha = __builtin_amdgcn_exp2f(mref[rb] - mn);
        mref[rb] = mn;
        lsum[rb] *= alpha;
        if (!first) unroll<0, 16>([&](auto D) { scale_pin<16 * rb + D>(alpha); });
      }
    });
  }
}
#endif  // __gfx942__

__global__ __launch_bounds__(256, WPC) void swa_prefill_gfx942_kernel(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ q, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ bt, const int* __restrict__ seq_lens,
    const int* __restrict__ cu_q, float scale, const float* __restrict__ kd, const float* __restrict__ vd,
    int num_seqs, int bt_stride, int q_s0, int q_s1, int o_s0, int o_s1, long k_s0, int k_s1, int k_s2,
    long v_s0, int v_s1, int v_s2, int n_kv, int n_qb, int wl) {
#if defined(__gfx942__)
  __shared__ __attribute__((aligned(16))) uint8_t smem[4 * KBYTES];
#define kbuf(i) (smem + (i) * KBYTES)
#define vbuf(i) (smem + (2 + (i)) * KBYTES)

  // work items (KV head, query block), item i = (head i % n_kv, block n_qb - 1 - i / n_kv), blocks numbered
  // as AITER's (start // BQ + seq)
  const int item = blockIdx.x;
  const int kv_head = item % n_kv;
  const int qb = n_qb - 1 - item / n_kv;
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
  if (qb_local * BQ >= q_len) return;
  const int seq_len = seq_lens[seq];
  const int ctx = seq_len - q_len;

  const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6, l16 = lane & 15, g = lane >> 4;
  const int* bt_row = bt + (long)seq * bt_stride;
  const uint8_t* khead = kc + (long)kv_head * k_s2;
  const uint8_t* vhead = vc + (long)kv_head * v_s2;

  // Q^T operands, cast to FP8 (scale 1): row m = 32w + 16rb + l16 -> token 16w + 8rb + l16/2, head l16%2;
  // dims 64g .. +63. A row past the chunk takes the last row's position (never written).
  uint64_t Q[2][8];
  int pos[2];
#pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    const int tok = qb_local * BQ + 16 * w + 8 * rb + (l16 >> 1);
    pos[rb] = ctx + min(tok, q_len - 1);
    const uint16_t* qp = q + (long)(q_start + tok) * q_s0 + (long)(kv_head * QPK + (l16 & 1)) * q_s1 + 64 * g;
    const bool ok = tok < q_len;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      u32x4 v = ok ? *(const u32x4*)(qp + 8 * i) : u32x4{0, 0, 0, 0};
      float f[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        f[2 * e] = __uint_as_float(v[e] << 16);
        f[2 * e + 1] = __uint_as_float(v[e] & 0xFFFF0000u);
      }
      int x0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[0], f[1], 0, false);
      x0 = __builtin_amdgcn_cvt_pk_fp8_f32(f[2], f[3], x0, true);
      int x1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[4], f[5], 0, false);
      x1 = __builtin_amdgcn_cvt_pk_fp8_f32(f[6], f[7], x1, true);
      Q[rb][i] = (uint64_t)(uint32_t)x0 | ((uint64_t)(uint32_t)x1 << 32);
    }
  }
  const float qk_scale = scale * 1.4426950408889634f * kd[0];
  const float v_scale = vd[0];

  float mref[2] = {MFLOOR, MFLOOR}, lsum[2] = {0.f, 0.f};

  // the item's band: from the first row's window start to the last row's position; tiles [full0, full1)
  // need no mask for any of its rows
  const int p_first = ctx + qb_local * BQ;
  const int p_last = min(p_first + BQ, seq_len) - 1;
  const int t0 = max(0, p_first - wl) / TILE;
  const int t1 = p_last / TILE + 1;
  const int full0 = (max(0, p_last - wl) + TILE - 1) / TILE;
  const int full1 = (p_first + 1) / TILE;
  const int last = t1 - 1;
  auto edge = [&](int j) { return j < full0 || j >= full1; };
  auto kpage = [&](int j) { return khead + (long)bt_row[j] * k_s0; };
  auto vpage = [&](int j) { return vhead + (long)bt_row[j] * v_s0; };
  auto vvalid = [&](int j) { return seq_len - j * TILE; };

  floatx4 S[2][2], Sn[2][2];
  KV r;
  Off off;
  make_off(off, tid);
  {  // the first three tiles' loads in flight together
    KV r1;
    load_k(r1, kpage(t0), k_s1, tid);
    load_v(r1, vpage(t0), v_s1, tid, vvalid(t0));
    load_k(r, kpage(min(t0 + 1, last)), k_s1, tid);
    load_v(r, vpage(min(t0 + 1, last)), v_s1, tid, vvalid(min(t0 + 1, last)));
    store_k(r1, kbuf(0), off);
    store_vt(r1, vbuf(0), off);
    load_k(r1, kpage(min(t0 + 2, last)), k_s1, tid);
    store_k(r, kbuf(1), off);
#pragma unroll
    for (int m = 0; m < 2; ++m) r.k[m] = r1.k[m];
  }
  __syncthreads();
  qk_tile(S, Q, kbuf(0), off);
  __syncthreads();
  zero_acc();  // the accumulator: a0-a127, from here on no other value may live in an AGPR
  // iteration j (i = j - t0): S(j) in registers, K(j+1) in kbuf((i+1)&1), V(j) in vbuf(i&1); K(j+2) and
  // V(j+1) in registers go to the buffers read in iteration j-1, K(j+3) and V(j+2) are loaded into them
  for (int j = t0; j < t1; ++j) {
    const int i = j - t0;
    opaque(off);
    if (edge(j)) mask_tile(S, j, pos, wl, g);
    rescale_tile(S, mref, lsum, qk_scale);
    const int jv = min(j + 2, last);
    fused_tile(S, Sn, Q, mref, lsum, qk_scale, kbuf((i + 1) & 1), vbuf(i & 1), kbuf(i & 1),
               vbuf((i + 1) & 1), r, off, kpage(min(j + 3, last)), vpage(jv), vvalid(jv), k_s1, v_s1, tid);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      S[a][0] = Sn[a][0];
      S[a][1] = Sn[a][1];
    }
    __syncthreads();
  }

  acc_fence();
  unroll<0, 2>([&](auto R) {
    constexpr int rb = R;
    const int tok = qb_local * BQ + 16 * w + 8 * rb + (l16 >> 1);
    const float L = wave_sum_g(lsum[rb]);
    const float f = v_scale / L;
    if (tok < q_len) {
      uint16_t* op = out + (long)(q_start + tok) * o_s0 + (long)(kv_head * QPK + (l16 & 1)) * o_s1 + 4 * g;
      unroll<0, 16>([&](auto D) {
        floatx4 o = get_pin<16 * rb + D>() * f;
        u32x2 pk;
        pk[0] = (uint32_t)f2bf(o[0]) | ((uint32_t)f2bf(o[1]) << 16);
        pk[1] = (uint32_t)f2bf(o[2]) | ((uint32_t)f2bf(o[3]) << 16);
        *(u32x2*)(op + 16 * D) = pk;
      });
    }
  });
#endif  // __gfx942__
}

#undef kbuf
#undef vbuf

}  // namespace

namespace aiter {

void sliding_window_prefill_gfx942(const aiter_tensor_t& out,
                                   const aiter_tensor_t& q,
                                   const aiter_tensor_t& k_cache,
                                   const aiter_tensor_t& v_cache,
                                   const aiter_tensor_t& block_table,
                                   const aiter_tensor_t& seq_lens,
                                   const aiter_tensor_t& cu_seqlens_q,
                                   float softmax_scale,
                                   const aiter_tensor_t& k_descale,
                                   const aiter_tensor_t& v_descale,
                                   int num_seqs,
                                   int window_left)
{
    AITER_CHECK(q.dtype() == AITER_DTYPE_bf16 && out.dtype() == AITER_DTYPE_bf16,
                "sliding_window_prefill_gfx942: BF16 q and output only");
    AITER_CHECK(k_cache.dtype() == AITER_DTYPE_fp8 && v_cache.dtype() == AITER_DTYPE_fp8,
                "sliding_window_prefill_gfx942: FP8 KV cache only");
    AITER_CHECK(q.dim() == 3 && out.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4,
                "sliding_window_prefill_gfx942: q, out [tokens, heads, 256], KV [blocks, 32, kv heads, 256]");
    const int64_t num_tokens = q.size(0), num_kv_heads = k_cache.size(2);
    AITER_CHECK(q.size(2) == HEAD && out.size(2) == HEAD && k_cache.size(3) == HEAD && v_cache.size(3) == HEAD,
                "sliding_window_prefill_gfx942: head size 256 only");
    AITER_CHECK(k_cache.size(1) == TILE && v_cache.size(1) == TILE,
                "sliding_window_prefill_gfx942: KV pages of 32 tokens only");
    AITER_CHECK(q.size(1) == num_kv_heads * QPK && out.size(1) == q.size(1) && v_cache.size(2) == num_kv_heads,
                "sliding_window_prefill_gfx942: 2 query heads per KV head only");
    AITER_CHECK(out.size(0) >= num_tokens, "sliding_window_prefill_gfx942: out has fewer rows than q");
    AITER_CHECK(q.stride(2) == 1 && out.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                "sliding_window_prefill_gfx942: contiguous head dimension only");
    AITER_CHECK(block_table.dtype() == AITER_DTYPE_i32 && block_table.stride(1) == 1 &&
                    seq_lens.dtype() == AITER_DTYPE_i32 && cu_seqlens_q.dtype() == AITER_DTYPE_i32,
                "sliding_window_prefill_gfx942: int32 block table (contiguous rows), seq_lens, cu_seqlens_q");
    AITER_CHECK(k_descale.dtype() == AITER_DTYPE_fp32 && v_descale.dtype() == AITER_DTYPE_fp32,
                "sliding_window_prefill_gfx942: fp32 descales (one each)");
    const int64_t lim = int64_t(1) << 31;
    AITER_CHECK(q.stride(0) < lim && q.stride(1) < lim && out.stride(0) < lim && out.stride(1) < lim &&
                    k_cache.stride(1) < lim && k_cache.stride(2) < lim && v_cache.stride(1) < lim &&
                    v_cache.stride(2) < lim && block_table.stride(0) < lim,
                "sliding_window_prefill_gfx942: strides in 32 bits only");
    AITER_CHECK(window_left >= 0, "sliding_window_prefill_gfx942: a sliding window (window_left >= 0)");
    if(num_tokens == 0 || num_seqs == 0)
        return;

    // work items (KV head, query block of the unified-attention numbering), the last block first
    const int n_qb = int(num_tokens / BQ + num_seqs);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    swa_prefill_gfx942_kernel<<<dim3(int(num_kv_heads) * n_qb), dim3(256), 0, stream>>>(
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<const uint16_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(k_cache.data_ptr()),
        static_cast<const uint8_t*>(v_cache.data_ptr()),
        static_cast<const int*>(block_table.data_ptr()),
        static_cast<const int*>(seq_lens.data_ptr()),
        static_cast<const int*>(cu_seqlens_q.data_ptr()),
        softmax_scale,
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
        window_left);
    HIP_CALL_LAUNCH(hipGetLastError());
}

}  // namespace aiter
