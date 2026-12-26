// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx942 HIP kernels for speculative-decode verify calls of paged attention at head size 512: 1 + K query
// tokens per sequence (at most 64 query rows per KV head), 8 query heads per KV head, FP8 (e4m3fnuz) q and KV
// pages of 64 tokens, BF16 out (Gemma 4 31B's 10 global layers with MTP, K = 5: 48 rows per KV head).
//
// One workgroup of 4 waves per work item, one workgroup per CU; wave w owns row block w (rows 16w .. 16w+15:
// token 2w + r/8, query head r%8), so at K = 5 waves 0-2 compute and wave 3 only takes its share of the
// cooperative loads and LDS stores. A wave's 16 x 512 fp32 accumulator lives in AGPRs a0-a127, named in inline
// asm so the compiler never moves it. K[2][32 keys][512] and V^T[2][512][32] are double-buffered in 64 KB of
// LDS with one barrier per 32-key tile and each global load two tiles ahead of its LDS store; the online
// softmax rescales the accumulator only on tiles where a row's max moves, and only the register class
// t = row % 4 of the rows that moved; P = exp2(s - m + POFF) before its FP8 cast.
//
//   S^T = K . Q^T   A = K (m = key), B = Q^T (n = row): a lane holds the scores of row lane%16
//   O = P . V       A = P (m = row), B = V^T (n = dim): register t of a lane holds dim 16db + lane%16 of row
//                   4(lane/16) + t
//
// Work split:
// - ua_verify_gfx942_split_kernel: the split-KV kernels' split of each sequence's key range into NUM_SEGMENTS
//   segments, their fp32 partials ([tokens, query heads, segments, 512], max and sum in log2 units), merged by
//   reduce_segments. The workgroups take the sequences longest first.
// - ua_verify_gfx942_balanced_kernel: the call's key tiles (items (sequence, KV head) in order) split evenly
//   over one workgroup per CU, each workgroup's pieces of the items it overlaps written to a workspace slot;
//   ua_verify_gfx942_combine_kernel merges them into the output (one workgroup per token and query head).
//
// K-as-V (k_as_v_rot_half > 0): for a layer whose V equals its K on every dim RoPE leaves unrotated (K and V of
// one projection, K's per-layer norm scale folded into the softmax scale, as Gemma 4's attention_k_eq_v layers
// allow), dims [r, 256) and [256 + r, 512) of V are read from the key's K row (K and V caches with equal
// strides, at a fixed distance), so the V cache is read on its 2r rotated dims only (r = 64 for Gemma 4: a
// quarter of V's bytes).
//
// MI300X, kernel plus merge, against the split-KV Triton path (kernel_unified_attention_3d + reduce_segments)
// at batch 32 on 1.27M keys: 2,671 -> 1,422 us; against a Gluon kernel that reads each KV tile once:
// 1,896 -> 1,422 us (0.75x), batch 1 on 98k keys 180 -> 147 us. In a server replaying coding-agent traces
// at 16 concurrent sessions the global verify call takes 1,342 us at batch 32 and 137 us at batch 1.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include "unified_attention_verify_gfx942.h"

namespace {

typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

#ifndef POFF
#define POFF 7.0f
#endif
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 64
#endif
#ifndef KD
#define KD 3
#endif
#ifndef VD
#define VD 4
#endif

constexpr int HEAD = 512, QPK = 8, TILE = 32, TPB = BLOCK_SIZE / TILE;
constexpr int KBYTES = TILE * HEAD;  // 16 KB per K or V tile
constexpr int PSLOT = 64 * HEAD + 128;  // floats per balanced-mode partial slot

#if defined(__gfx942__)
__device__ __forceinline__ floatx4 mfma(uint64_t a, uint64_t b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8((long)a, (long)b, c, 0, 0, 0);
}

// The accumulator lives only in inline asm: block (rb, db) is a[4(32rb+db):+3] by name in every asm that touches it
// (each clobbers what it writes), never a C value. VALU reads of it go after acc_fence(); the P operand written
// by VALU goes in after pre_pv_fence().
template <int N> __device__ __forceinline__ void mfma_pin(uint64_t v, uint64_t p);  // O += P . V
template <int N> __device__ __forceinline__ floatx4 get_pin();
#define ACC_PIN(N, R0, R1, R2, R3)                                                                              \
  template <> __device__ __forceinline__ void mfma_pin<N>(uint64_t v, uint64_t p) {                             \
    asm volatile("v_mfma_f32_16x16x32_fp8_fp8 a[" #R0 ":" #R3 "], %1, %0, a[" #R0 ":" #R3 "]"                  \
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
#undef ACC_PIN

// register class t of row block RB (rows 16RB + 4g + t), dim blocks 4Q .. 4Q+3 (a[4(32RB + db) + t]) times alpha
template <int RB, int T, int Q> __device__ __forceinline__ void scale_cls(float alpha);
template <> __device__ __forceinline__ void scale_cls<0, 0, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a0\n\tv_accvgpr_read_b32 %1, a4\n\tv_accvgpr_read_b32 %2, a8\n\tv_accvgpr_read_b32 %3, a12\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a0, %0\n\tv_accvgpr_write_b32 a4, %1\n\tv_accvgpr_write_b32 a8, %2\n\tv_accvgpr_write_b32 a12, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a0", "a4", "a8", "a12");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a16\n\tv_accvgpr_read_b32 %1, a20\n\tv_accvgpr_read_b32 %2, a24\n\tv_accvgpr_read_b32 %3, a28\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a16, %0\n\tv_accvgpr_write_b32 a20, %1\n\tv_accvgpr_write_b32 a24, %2\n\tv_accvgpr_write_b32 a28, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a16", "a20", "a24", "a28");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a32\n\tv_accvgpr_read_b32 %1, a36\n\tv_accvgpr_read_b32 %2, a40\n\tv_accvgpr_read_b32 %3, a44\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a32, %0\n\tv_accvgpr_write_b32 a36, %1\n\tv_accvgpr_write_b32 a40, %2\n\tv_accvgpr_write_b32 a44, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a32", "a36", "a40", "a44");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a48\n\tv_accvgpr_read_b32 %1, a52\n\tv_accvgpr_read_b32 %2, a56\n\tv_accvgpr_read_b32 %3, a60\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a48, %0\n\tv_accvgpr_write_b32 a52, %1\n\tv_accvgpr_write_b32 a56, %2\n\tv_accvgpr_write_b32 a60, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a48", "a52", "a56", "a60");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a64\n\tv_accvgpr_read_b32 %1, a68\n\tv_accvgpr_read_b32 %2, a72\n\tv_accvgpr_read_b32 %3, a76\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a64, %0\n\tv_accvgpr_write_b32 a68, %1\n\tv_accvgpr_write_b32 a72, %2\n\tv_accvgpr_write_b32 a76, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a64", "a68", "a72", "a76");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a80\n\tv_accvgpr_read_b32 %1, a84\n\tv_accvgpr_read_b32 %2, a88\n\tv_accvgpr_read_b32 %3, a92\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a80, %0\n\tv_accvgpr_write_b32 a84, %1\n\tv_accvgpr_write_b32 a88, %2\n\tv_accvgpr_write_b32 a92, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a80", "a84", "a88", "a92");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a96\n\tv_accvgpr_read_b32 %1, a100\n\tv_accvgpr_read_b32 %2, a104\n\tv_accvgpr_read_b32 %3, a108\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a96, %0\n\tv_accvgpr_write_b32 a100, %1\n\tv_accvgpr_write_b32 a104, %2\n\tv_accvgpr_write_b32 a108, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a96", "a100", "a104", "a108");
}
template <> __device__ __forceinline__ void scale_cls<0, 0, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a112\n\tv_accvgpr_read_b32 %1, a116\n\tv_accvgpr_read_b32 %2, a120\n\tv_accvgpr_read_b32 %3, a124\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a112, %0\n\tv_accvgpr_write_b32 a116, %1\n\tv_accvgpr_write_b32 a120, %2\n\tv_accvgpr_write_b32 a124, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a112", "a116", "a120", "a124");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a1\n\tv_accvgpr_read_b32 %1, a5\n\tv_accvgpr_read_b32 %2, a9\n\tv_accvgpr_read_b32 %3, a13\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a1, %0\n\tv_accvgpr_write_b32 a5, %1\n\tv_accvgpr_write_b32 a9, %2\n\tv_accvgpr_write_b32 a13, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a1", "a5", "a9", "a13");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a17\n\tv_accvgpr_read_b32 %1, a21\n\tv_accvgpr_read_b32 %2, a25\n\tv_accvgpr_read_b32 %3, a29\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a17, %0\n\tv_accvgpr_write_b32 a21, %1\n\tv_accvgpr_write_b32 a25, %2\n\tv_accvgpr_write_b32 a29, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a17", "a21", "a25", "a29");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a33\n\tv_accvgpr_read_b32 %1, a37\n\tv_accvgpr_read_b32 %2, a41\n\tv_accvgpr_read_b32 %3, a45\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a33, %0\n\tv_accvgpr_write_b32 a37, %1\n\tv_accvgpr_write_b32 a41, %2\n\tv_accvgpr_write_b32 a45, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a33", "a37", "a41", "a45");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a49\n\tv_accvgpr_read_b32 %1, a53\n\tv_accvgpr_read_b32 %2, a57\n\tv_accvgpr_read_b32 %3, a61\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a49, %0\n\tv_accvgpr_write_b32 a53, %1\n\tv_accvgpr_write_b32 a57, %2\n\tv_accvgpr_write_b32 a61, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a49", "a53", "a57", "a61");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a65\n\tv_accvgpr_read_b32 %1, a69\n\tv_accvgpr_read_b32 %2, a73\n\tv_accvgpr_read_b32 %3, a77\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a65, %0\n\tv_accvgpr_write_b32 a69, %1\n\tv_accvgpr_write_b32 a73, %2\n\tv_accvgpr_write_b32 a77, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a65", "a69", "a73", "a77");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a81\n\tv_accvgpr_read_b32 %1, a85\n\tv_accvgpr_read_b32 %2, a89\n\tv_accvgpr_read_b32 %3, a93\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a81, %0\n\tv_accvgpr_write_b32 a85, %1\n\tv_accvgpr_write_b32 a89, %2\n\tv_accvgpr_write_b32 a93, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a81", "a85", "a89", "a93");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a97\n\tv_accvgpr_read_b32 %1, a101\n\tv_accvgpr_read_b32 %2, a105\n\tv_accvgpr_read_b32 %3, a109\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a97, %0\n\tv_accvgpr_write_b32 a101, %1\n\tv_accvgpr_write_b32 a105, %2\n\tv_accvgpr_write_b32 a109, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a97", "a101", "a105", "a109");
}
template <> __device__ __forceinline__ void scale_cls<0, 1, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a113\n\tv_accvgpr_read_b32 %1, a117\n\tv_accvgpr_read_b32 %2, a121\n\tv_accvgpr_read_b32 %3, a125\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a113, %0\n\tv_accvgpr_write_b32 a117, %1\n\tv_accvgpr_write_b32 a121, %2\n\tv_accvgpr_write_b32 a125, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a113", "a117", "a121", "a125");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a2\n\tv_accvgpr_read_b32 %1, a6\n\tv_accvgpr_read_b32 %2, a10\n\tv_accvgpr_read_b32 %3, a14\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a2, %0\n\tv_accvgpr_write_b32 a6, %1\n\tv_accvgpr_write_b32 a10, %2\n\tv_accvgpr_write_b32 a14, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a2", "a6", "a10", "a14");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a18\n\tv_accvgpr_read_b32 %1, a22\n\tv_accvgpr_read_b32 %2, a26\n\tv_accvgpr_read_b32 %3, a30\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a18, %0\n\tv_accvgpr_write_b32 a22, %1\n\tv_accvgpr_write_b32 a26, %2\n\tv_accvgpr_write_b32 a30, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a18", "a22", "a26", "a30");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a34\n\tv_accvgpr_read_b32 %1, a38\n\tv_accvgpr_read_b32 %2, a42\n\tv_accvgpr_read_b32 %3, a46\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a34, %0\n\tv_accvgpr_write_b32 a38, %1\n\tv_accvgpr_write_b32 a42, %2\n\tv_accvgpr_write_b32 a46, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a34", "a38", "a42", "a46");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a50\n\tv_accvgpr_read_b32 %1, a54\n\tv_accvgpr_read_b32 %2, a58\n\tv_accvgpr_read_b32 %3, a62\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a50, %0\n\tv_accvgpr_write_b32 a54, %1\n\tv_accvgpr_write_b32 a58, %2\n\tv_accvgpr_write_b32 a62, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a50", "a54", "a58", "a62");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a66\n\tv_accvgpr_read_b32 %1, a70\n\tv_accvgpr_read_b32 %2, a74\n\tv_accvgpr_read_b32 %3, a78\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a66, %0\n\tv_accvgpr_write_b32 a70, %1\n\tv_accvgpr_write_b32 a74, %2\n\tv_accvgpr_write_b32 a78, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a66", "a70", "a74", "a78");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a82\n\tv_accvgpr_read_b32 %1, a86\n\tv_accvgpr_read_b32 %2, a90\n\tv_accvgpr_read_b32 %3, a94\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a82, %0\n\tv_accvgpr_write_b32 a86, %1\n\tv_accvgpr_write_b32 a90, %2\n\tv_accvgpr_write_b32 a94, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a82", "a86", "a90", "a94");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a98\n\tv_accvgpr_read_b32 %1, a102\n\tv_accvgpr_read_b32 %2, a106\n\tv_accvgpr_read_b32 %3, a110\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a98, %0\n\tv_accvgpr_write_b32 a102, %1\n\tv_accvgpr_write_b32 a106, %2\n\tv_accvgpr_write_b32 a110, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a98", "a102", "a106", "a110");
}
template <> __device__ __forceinline__ void scale_cls<0, 2, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a114\n\tv_accvgpr_read_b32 %1, a118\n\tv_accvgpr_read_b32 %2, a122\n\tv_accvgpr_read_b32 %3, a126\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a114, %0\n\tv_accvgpr_write_b32 a118, %1\n\tv_accvgpr_write_b32 a122, %2\n\tv_accvgpr_write_b32 a126, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a114", "a118", "a122", "a126");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a3\n\tv_accvgpr_read_b32 %1, a7\n\tv_accvgpr_read_b32 %2, a11\n\tv_accvgpr_read_b32 %3, a15\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a3, %0\n\tv_accvgpr_write_b32 a7, %1\n\tv_accvgpr_write_b32 a11, %2\n\tv_accvgpr_write_b32 a15, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a3", "a7", "a11", "a15");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a19\n\tv_accvgpr_read_b32 %1, a23\n\tv_accvgpr_read_b32 %2, a27\n\tv_accvgpr_read_b32 %3, a31\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a19, %0\n\tv_accvgpr_write_b32 a23, %1\n\tv_accvgpr_write_b32 a27, %2\n\tv_accvgpr_write_b32 a31, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a19", "a23", "a27", "a31");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a35\n\tv_accvgpr_read_b32 %1, a39\n\tv_accvgpr_read_b32 %2, a43\n\tv_accvgpr_read_b32 %3, a47\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a35, %0\n\tv_accvgpr_write_b32 a39, %1\n\tv_accvgpr_write_b32 a43, %2\n\tv_accvgpr_write_b32 a47, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a35", "a39", "a43", "a47");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a51\n\tv_accvgpr_read_b32 %1, a55\n\tv_accvgpr_read_b32 %2, a59\n\tv_accvgpr_read_b32 %3, a63\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a51, %0\n\tv_accvgpr_write_b32 a55, %1\n\tv_accvgpr_write_b32 a59, %2\n\tv_accvgpr_write_b32 a63, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a51", "a55", "a59", "a63");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a67\n\tv_accvgpr_read_b32 %1, a71\n\tv_accvgpr_read_b32 %2, a75\n\tv_accvgpr_read_b32 %3, a79\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a67, %0\n\tv_accvgpr_write_b32 a71, %1\n\tv_accvgpr_write_b32 a75, %2\n\tv_accvgpr_write_b32 a79, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a67", "a71", "a75", "a79");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a83\n\tv_accvgpr_read_b32 %1, a87\n\tv_accvgpr_read_b32 %2, a91\n\tv_accvgpr_read_b32 %3, a95\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a83, %0\n\tv_accvgpr_write_b32 a87, %1\n\tv_accvgpr_write_b32 a91, %2\n\tv_accvgpr_write_b32 a95, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a83", "a87", "a91", "a95");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a99\n\tv_accvgpr_read_b32 %1, a103\n\tv_accvgpr_read_b32 %2, a107\n\tv_accvgpr_read_b32 %3, a111\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a99, %0\n\tv_accvgpr_write_b32 a103, %1\n\tv_accvgpr_write_b32 a107, %2\n\tv_accvgpr_write_b32 a111, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a99", "a103", "a107", "a111");
}
template <> __device__ __forceinline__ void scale_cls<0, 3, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a115\n\tv_accvgpr_read_b32 %1, a119\n\tv_accvgpr_read_b32 %2, a123\n\tv_accvgpr_read_b32 %3, a127\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a115, %0\n\tv_accvgpr_write_b32 a119, %1\n\tv_accvgpr_write_b32 a123, %2\n\tv_accvgpr_write_b32 a127, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a115", "a119", "a123", "a127");
}

// the 128 accumulator registers zeroed (the clobbers also make the kernel allocate them)
__device__ __forceinline__ void zero_acc() {
  asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a1, 0\n\tv_accvgpr_write_b32 a2, 0\n\tv_accvgpr_write_b32 a3, 0\n\tv_accvgpr_write_b32 a4, 0\n\tv_accvgpr_write_b32 a5, 0\n\tv_accvgpr_write_b32 a6, 0\n\tv_accvgpr_write_b32 a7, 0\n\tv_accvgpr_write_b32 a8, 0\n\tv_accvgpr_write_b32 a9, 0\n\tv_accvgpr_write_b32 a10, 0\n\tv_accvgpr_write_b32 a11, 0\n\tv_accvgpr_write_b32 a12, 0\n\tv_accvgpr_write_b32 a13, 0\n\tv_accvgpr_write_b32 a14, 0\n\tv_accvgpr_write_b32 a15, 0\n\tv_accvgpr_write_b32 a16, 0\n\tv_accvgpr_write_b32 a17, 0\n\tv_accvgpr_write_b32 a18, 0\n\tv_accvgpr_write_b32 a19, 0\n\tv_accvgpr_write_b32 a20, 0\n\tv_accvgpr_write_b32 a21, 0\n\tv_accvgpr_write_b32 a22, 0\n\tv_accvgpr_write_b32 a23, 0\n\tv_accvgpr_write_b32 a24, 0\n\tv_accvgpr_write_b32 a25, 0\n\tv_accvgpr_write_b32 a26, 0\n\tv_accvgpr_write_b32 a27, 0\n\tv_accvgpr_write_b32 a28, 0\n\tv_accvgpr_write_b32 a29, 0\n\tv_accvgpr_write_b32 a30, 0\n\tv_accvgpr_write_b32 a31, 0\n\tv_accvgpr_write_b32 a32, 0\n\tv_accvgpr_write_b32 a33, 0\n\tv_accvgpr_write_b32 a34, 0\n\tv_accvgpr_write_b32 a35, 0\n\tv_accvgpr_write_b32 a36, 0\n\tv_accvgpr_write_b32 a37, 0\n\tv_accvgpr_write_b32 a38, 0\n\tv_accvgpr_write_b32 a39, 0\n\tv_accvgpr_write_b32 a40, 0\n\tv_accvgpr_write_b32 a41, 0\n\tv_accvgpr_write_b32 a42, 0\n\tv_accvgpr_write_b32 a43, 0\n\tv_accvgpr_write_b32 a44, 0\n\tv_accvgpr_write_b32 a45, 0\n\tv_accvgpr_write_b32 a46, 0\n\tv_accvgpr_write_b32 a47, 0\n\tv_accvgpr_write_b32 a48, 0\n\tv_accvgpr_write_b32 a49, 0\n\tv_accvgpr_write_b32 a50, 0\n\tv_accvgpr_write_b32 a51, 0\n\tv_accvgpr_write_b32 a52, 0\n\tv_accvgpr_write_b32 a53, 0\n\tv_accvgpr_write_b32 a54, 0\n\tv_accvgpr_write_b32 a55, 0\n\tv_accvgpr_write_b32 a56, 0\n\tv_accvgpr_write_b32 a57, 0\n\tv_accvgpr_write_b32 a58, 0\n\tv_accvgpr_write_b32 a59, 0\n\tv_accvgpr_write_b32 a60, 0\n\tv_accvgpr_write_b32 a61, 0\n\tv_accvgpr_write_b32 a62, 0\n\tv_accvgpr_write_b32 a63, 0\n\tv_accvgpr_write_b32 a64, 0\n\tv_accvgpr_write_b32 a65, 0\n\tv_accvgpr_write_b32 a66, 0\n\tv_accvgpr_write_b32 a67, 0\n\tv_accvgpr_write_b32 a68, 0\n\tv_accvgpr_write_b32 a69, 0\n\tv_accvgpr_write_b32 a70, 0\n\tv_accvgpr_write_b32 a71, 0\n\tv_accvgpr_write_b32 a72, 0\n\tv_accvgpr_write_b32 a73, 0\n\tv_accvgpr_write_b32 a74, 0\n\tv_accvgpr_write_b32 a75, 0\n\tv_accvgpr_write_b32 a76, 0\n\tv_accvgpr_write_b32 a77, 0\n\tv_accvgpr_write_b32 a78, 0\n\tv_accvgpr_write_b32 a79, 0\n\tv_accvgpr_write_b32 a80, 0\n\tv_accvgpr_write_b32 a81, 0\n\tv_accvgpr_write_b32 a82, 0\n\tv_accvgpr_write_b32 a83, 0\n\tv_accvgpr_write_b32 a84, 0\n\tv_accvgpr_write_b32 a85, 0\n\tv_accvgpr_write_b32 a86, 0\n\tv_accvgpr_write_b32 a87, 0\n\tv_accvgpr_write_b32 a88, 0\n\tv_accvgpr_write_b32 a89, 0\n\tv_accvgpr_write_b32 a90, 0\n\tv_accvgpr_write_b32 a91, 0\n\tv_accvgpr_write_b32 a92, 0\n\tv_accvgpr_write_b32 a93, 0\n\tv_accvgpr_write_b32 a94, 0\n\tv_accvgpr_write_b32 a95, 0\n\tv_accvgpr_write_b32 a96, 0\n\tv_accvgpr_write_b32 a97, 0\n\tv_accvgpr_write_b32 a98, 0\n\tv_accvgpr_write_b32 a99, 0\n\tv_accvgpr_write_b32 a100, 0\n\tv_accvgpr_write_b32 a101, 0\n\tv_accvgpr_write_b32 a102, 0\n\tv_accvgpr_write_b32 a103, 0\n\tv_accvgpr_write_b32 a104, 0\n\tv_accvgpr_write_b32 a105, 0\n\tv_accvgpr_write_b32 a106, 0\n\tv_accvgpr_write_b32 a107, 0\n\tv_accvgpr_write_b32 a108, 0\n\tv_accvgpr_write_b32 a109, 0\n\tv_accvgpr_write_b32 a110, 0\n\tv_accvgpr_write_b32 a111, 0\n\tv_accvgpr_write_b32 a112, 0\n\tv_accvgpr_write_b32 a113, 0\n\tv_accvgpr_write_b32 a114, 0\n\tv_accvgpr_write_b32 a115, 0\n\tv_accvgpr_write_b32 a116, 0\n\tv_accvgpr_write_b32 a117, 0\n\tv_accvgpr_write_b32 a118, 0\n\tv_accvgpr_write_b32 a119, 0\n\tv_accvgpr_write_b32 a120, 0\n\tv_accvgpr_write_b32 a121, 0\n\tv_accvgpr_write_b32 a122, 0\n\tv_accvgpr_write_b32 a123, 0\n\tv_accvgpr_write_b32 a124, 0\n\tv_accvgpr_write_b32 a125, 0\n\tv_accvgpr_write_b32 a126, 0\n\tv_accvgpr_write_b32 a127, 0"
               :
               :
               : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127");
}

template <int I, int E, class F>
__device__ __forceinline__ void unroll(F&& f) {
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

__device__ __forceinline__ float wave_max_g(float x) {  // over the 4 lane groups
  const float a = __shfl_xor(x, 16), b = __shfl_xor(x, 32), c = __shfl_xor(x, 48);
  return fmaxf(fmaxf(x, a), fmaxf(b, c));
}

__device__ __forceinline__ float wave_sum_g(float x) {
  x += __shfl_xor(x, 16);
  x += __shfl_xor(x, 32);
  return x;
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

__device__ __forceinline__ uint64_t pack_p(const float (&p)[2][4]) {
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][0], p[0][1], 0, false);
  lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][2], p[0][3], lo, true);
  int hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][0], p[1][1], 0, false);
  hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][2], p[1][3], hi, true);
  return (uint64_t)(uint32_t)lo | ((uint64_t)(uint32_t)hi << 32);
}

struct Lds {
  uint32_t kld[8];   // K operand: kld ^ (kp << 4)
  uint32_t vld[4];   // V^T operand: vld ^ (x << 5)
  uint32_t vst[16];  // V^T store of part k, dword bb: vst ^ ((bb << 5) | (k << 3))
  uint32_t kst;      // K store
};

__device__ __forceinline__ void make_lds(Lds& L, const Off& o) {
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) L.kld[kp] = o.kld ^ (kp << 4);
#pragma unroll
  for (int x = 0; x < 4; ++x) L.vld[x] = o.vld ^ (x << 5);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int bb = 0; bb < 4; ++bb) L.vst[4 * k + bb] = o.vst ^ ((bb << 5) | (k << 3));
  L.kst = o.kst;
  asm volatile("" : "+v"(L.kld[0]), "+v"(L.kld[1]), "+v"(L.kld[2]), "+v"(L.kld[3]), "+v"(L.kld[4]), "+v"(L.kld[5]),
               "+v"(L.kld[6]), "+v"(L.kld[7]), "+v"(L.vld[0]), "+v"(L.vld[1]), "+v"(L.vld[2]), "+v"(L.vld[3]), "+v"(L.kst));
  asm volatile("" : "+v"(L.vst[0]), "+v"(L.vst[1]), "+v"(L.vst[2]), "+v"(L.vst[3]), "+v"(L.vst[4]), "+v"(L.vst[5]),
               "+v"(L.vst[6]), "+v"(L.vst[7]), "+v"(L.vst[8]), "+v"(L.vst[9]), "+v"(L.vst[10]), "+v"(L.vst[11]),
               "+v"(L.vst[12]), "+v"(L.vst[13]), "+v"(L.vst[14]), "+v"(L.vst[15]));
}

#define kbuf(i) (smem + (i) * KBYTES)
#define vbuf(i) (smem + (2 + (i)) * KBYTES)

// S^T of one tile for the wave's row block (NB 1; NB 0: none): S[0][kb] (keys 16kb + 4g + t)
template <int NB>
__device__ __forceinline__ void qk_tile(floatx4 (&S)[2][2], const uint64_t (&Q)[2][16], const uint8_t* kb_,
                                        const Off& o) {
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
    for (int rb = 0; rb < NB; ++rb) S[rb][kb] = floatx4{0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 8; ++kp) {
      u32x4 a = *(const u32x4*)(kb_ + (o.kld ^ (kp << 4)) + kb * 16 * HEAD);
      uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
      uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
#pragma unroll
      for (int rb = 0; rb < NB; ++rb) S[rb][kb] = mfma(a0, Q[rb][2 * kp], S[rb][kb]);
#pragma unroll
      for (int rb = 0; rb < NB; ++rb) S[rb][kb] = mfma(a1, Q[rb][2 * kp + 1], S[rb][kb]);
    }
  }
}

template <int NB>
__device__ __forceinline__ void pv_tile(const uint64_t (&P)[2], const uint8_t* vb, const Off& o) {
  pre_pv_fence();
  unroll<0, 32>([&](auto I) {
    constexpr int db = decltype(I)::value;
    uint64_t a = *(const uint64_t*)(vb + (o.vld ^ ((db & 3) << 5)) + 512 * db);
    mfma_pin<db>(a, P[0]);
  });
}

// One tile of the main loop with the buffers of parity PAR (i = j - f0 even: QK(j+1) reads kbuf 1, PV(j) vbuf 0,
// the stores go to kbuf 0 and vbuf 1; odd: the other way round): QK(j+1) into Sn with the K(j+2) stores at steps
// 0-3 (each followed by the next K load of the stage), the V(j+1) stores at steps 4-11, the stage's V loads at
// 12-15 and P(j)'s exponentials from step 8, then PV(j). A wave without rows (NB 0) does only its share of the
// stores and loads.
template <int PAR, int NB>
__device__ __forceinline__ void fused(const floatx4 (&S)[2][2], floatx4 (&Sn)[2][2], const uint64_t (&Q)[2][16],
                                      const float (&mref)[2], float (&lsum)[2], float qk_scale, uint8_t* smem, KV& r,
                                      const Lds& L, const uint8_t* kg, const uint8_t* vg, int v_s1) {
  constexpr int KR = (1 - PAR) * KBYTES, VR = (2 + PAR) * KBYTES, KW = PAR * KBYTES, VW = (3 - PAR) * KBYTES;
  float p[2][2][4];
  uint32_t vto[4];
  u32x4 ka[KD + 1];
  if constexpr (NB > 0) {
#pragma unroll
    for (int g = 0; g < KD; ++g) ka[g] = *(const u32x4*)(smem + KR + (g >> 3) * 16 * HEAD + L.kld[g & 7]);
#pragma unroll
    for (int rb = 0; rb < NB; ++rb) Sn[rb][0] = Sn[rb][1] = floatx4{0, 0, 0, 0};
  }
  __builtin_amdgcn_sched_barrier(0);
  unroll<0, 16>([&](auto G) {
    constexpr int g = decltype(G)::value;
    constexpr int kb = g >> 3, kp = g & 7;
    if constexpr (NB > 0) {
      if constexpr (g + KD < 16)
        ka[(g + KD) % (KD + 1)] = *(const u32x4*)(smem + KR + ((g + KD) >> 3) * 16 * HEAD + L.kld[(g + KD) & 7]);
      const u32x4 a = ka[g % (KD + 1)];
      uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
      uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
      Sn[0][kb] = mfma(a0, Q[0][2 * kp], Sn[0][kb]);
      Sn[0][kb] = mfma(a1, Q[0][2 * kp + 1], Sn[0][kb]);
    }
    if constexpr (g < 4) {
      *(u32x4*)(smem + KW + 128 * g + L.kst) = r.k[g];
      r.k[g] = *(const u32x4*)(kg + g * 128);
    }
    if constexpr (g >= 4 && g < 12 && (g & 1) == 0) {
      constexpr int k = (g - 4) >> 1;
      uint32_t w0 = r.v[0][k], w1 = r.v[1][k], w2 = r.v[2][k], w3 = r.v[3][k];
      uint32_t a_ = __builtin_amdgcn_perm(w1, w0, 0x05010400u);
      uint32_t b_ = __builtin_amdgcn_perm(w1, w0, 0x07030602u);
      uint32_t c_ = __builtin_amdgcn_perm(w3, w2, 0x05010400u);
      uint32_t d_ = __builtin_amdgcn_perm(w3, w2, 0x07030602u);
      vto[0] = __builtin_amdgcn_perm(c_, a_, 0x05040100u);
      vto[1] = __builtin_amdgcn_perm(c_, a_, 0x07060302u);
      vto[2] = __builtin_amdgcn_perm(d_, b_, 0x05040100u);
      vto[3] = __builtin_amdgcn_perm(d_, b_, 0x07060302u);
    }
    if constexpr (g >= 5 && g < 12 && (g & 1) == 1) {
      constexpr int k = (g - 5) >> 1;
#pragma unroll
      for (int bb = 0; bb < 4; ++bb) *(uint32_t*)(smem + VW + 128 * k + L.vst[4 * k + bb]) = vto[bb];
    }
    if constexpr (g >= 12) r.v[g - 12] = *(const u32x4*)(vg + (long)(g - 12) * v_s1);
    if constexpr (NB == 1 && g >= 8) {  // one exponential per step
      constexpr int kq = (g - 8) >> 2, t = (g - 8) & 3;
      p[0][kq][t] = __builtin_amdgcn_exp2f(fmaf(S[0][kq][t], qk_scale, POFF - mref[0]));
    }
    __builtin_amdgcn_sched_barrier(0);
  });
  if constexpr (NB > 0) {
    uint64_t P[2];
#pragma unroll
    for (int rb = 0; rb < NB; ++rb) {
      float sum = 0.f;
#pragma unroll
      for (int kq = 0; kq < 2; ++kq)
#pragma unroll
        for (int t = 0; t < 4; ++t) sum += p[rb][kq][t];
      lsum[rb] += sum;
      P[rb] = pack_p(p[rb]);
    }
    uint64_t va[VD + 1];
#pragma unroll
    for (int db = 0; db < VD; ++db) va[db] = *(const uint64_t*)(smem + VR + 512 * db + L.vld[db & 3]);
    pre_pv_fence();
    unroll<0, 32>([&](auto I) {
      constexpr int db = decltype(I)::value;
      if constexpr (db + VD < 32)
        va[(db + VD) % (VD + 1)] = *(const uint64_t*)(smem + VR + 512 * (db + VD) + L.vld[(db + VD) & 3]);
      const uint64_t a = va[db % (VD + 1)];
      mfma_pin<db>(a, P[0]);
      __builtin_amdgcn_sched_barrier(0);
    });
  }
}

// A new max of any row of a block (in the units the running max is kept in): the row's running max and sum move
// to it, and the accumulator's register classes holding a row with a new max (not on a work item's first tile,
// whose accumulator is still zero). A row that has seen no key yet keeps -inf (alpha 1).
template <int NB>
__device__ __forceinline__ void rescale_tile(const floatx4 (&S)[2][2], float (&mref)[2], float (&lsum)[2],
                                             float qk_scale, bool first) {
  uint64_t bl[2] = {0, 0};
  float mx[2];
#pragma unroll
  for (int rb = 0; rb < NB; ++rb) {
    mx[rb] = fmaxf(fmaxf(fmaxf(S[rb][0][0], S[rb][0][1]), fmaxf(S[rb][0][2], S[rb][0][3])),
                   fmaxf(fmaxf(S[rb][1][0], S[rb][1][1]), fmaxf(S[rb][1][2], S[rb][1][3])));
    bl[rb] = __builtin_amdgcn_ballot_w64(mx[rb] * qk_scale > mref[rb]);
  }
  if (bl[0] | bl[1]) {
    unroll<0, NB>([&](auto R) {
      constexpr int rb = decltype(R)::value;
      const uint64_t b = bl[rb];
      if (b) {
        const float mn = fmaxf(mref[rb], wave_max_g(mx[rb]) * qk_scale);
        const float alpha = mn == -INFINITY ? 1.f : __builtin_amdgcn_exp2f(mref[rb] - mn);
        mref[rb] = mn;
        lsum[rb] *= alpha;
        if (!first) {
          uint64_t f = b | (b >> 32);
          f |= f >> 16;
          f |= f >> 8;
          f |= f >> 4;
          const int cls = __builtin_amdgcn_readfirstlane((int)(f & 15));
          const int src = 4 * ((int)(threadIdx.x & 63) >> 4);
          float at[4];
#pragma unroll
          for (int t = 0; t < 4; ++t) at[t] = __shfl(alpha, src + t);
          acc_fence();
          unroll<0, 4>([&](auto T) {
            constexpr int t = decltype(T)::value;
            if (cls & (1 << t)) unroll<0, 8>([&](auto Q) { scale_cls<rb, t, decltype(Q)::value>(at[t]); });
          });
        }
      }
    });
  }
}

struct Call {
  float* segm_out;
  float* segm_max;
  float* segm_expsum;
  const uint8_t* q;
  const int* bt_row;
  const uint8_t* khead;
  const uint8_t* vhead;
  int q_s0, q_s1, k_s1, v_s1;
  uint32_t ks0, vs0, kt, vt;
  int q_start, q_len, seq_len, ctx, kv_head, seg, nseg, n_qh;
  int f0, f1, t1;
  float qk_scale, v_scale;
  long kv_delta;  // K-as-V: K's address minus V's for the same key, head and dim
  int rot_half;   // K-as-V: rotated dims at the start of each half of the head (0: V read whole)
  float* part;  // balanced mode: the piece's slot (64 rows x 512, max[64], sum[64]); null: AITER's partials
};


// The work item for a wave with NB row blocks from row block B0 on (rows 16B + r: token 2B + r/8, head r%8);
// every wave runs the same barriers.
template <int NB>
__device__ __forceinline__ void run(const Call c, uint8_t* smem, int B0) {
  // lane-derived values from an opaque copy of the thread id: in the balanced kernel's piece loop the compiler
  // would otherwise hoist every per-lane address out of it, past the 256 VGPRs, into AGPRs the accumulator owns
  int tid = threadIdx.x;
  asm volatile("" : "+v"(tid));
  const int lane = tid & 63, l16 = lane & 15, g = lane >> 4;
  uint64_t Q[2][16];
#pragma unroll
  for (int rb = 0; rb < NB; ++rb) {
    const int tok = 2 * (B0 + rb) + (l16 >> 3);
    const uint8_t* qp = c.q + (long)(c.q_start + tok) * c.q_s0 + (long)(c.kv_head * QPK + (l16 & 7)) * c.q_s1 + 128 * g;
    const bool ok = tok < c.q_len;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      u32x4 v = ok ? *(const u32x4*)(qp + 16 * i) : u32x4{0, 0, 0, 0};
      Q[rb][2 * i] = (uint64_t)v[0] | ((uint64_t)v[1] << 32);
      Q[rb][2 * i + 1] = (uint64_t)v[2] | ((uint64_t)v[3] << 32);
    }
  }
  if constexpr (NB == 1) zero_acc();
  float mref[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.f, 0.f};
  const float qk_scale = c.qk_scale;
  const int f0 = c.f0, f1 = c.f1;

  const int n_pages = (c.seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
  int wb = (f0 / TPB) & ~63;
  int bt_lo = wb + lane < n_pages ? c.bt_row[wb + lane] : 0;
  int bt_hi = wb + 64 + lane < n_pages ? c.bt_row[wb + 64 + lane] : 0;
  auto page = [&](uint32_t p) -> uint32_t {
    const uint32_t idx = p - (uint32_t)wb;
    const uint32_t a = __builtin_amdgcn_readlane(bt_lo, idx & 63), b = __builtin_amdgcn_readlane(bt_hi, idx & 63);
    return idx < 64 ? a : b;
  };
  auto advance = [&](uint32_t p) {
    if (__builtin_expect(p - (uint32_t)wb >= 64, 0)) {
      wb += 64;
      bt_lo = bt_hi;
      bt_hi = wb + 64 + lane < n_pages ? c.bt_row[wb + 64 + lane] : 0;
    }
  };
  auto kpage = [&](uint32_t j) { return c.khead + ((uint64_t)page(j / TPB) * c.ks0 + (j % TPB) * c.kt); };
  auto vpage = [&](uint32_t j) { return c.vhead + ((uint64_t)page(j / TPB) * c.vs0 + (j % TPB) * c.vt); };

  // K-as-V (iter-60): a thread whose V dims (16 (tid >> 3) .. + 15) RoPE leaves unrotated reads them from the
  // key's K row, bytewise equal on a folded cache (model/k_as_v_fold.py), so the V cache is read on the rotated
  // dims only
  const long vdl = (c.rot_half > 0 && ((16 * (tid >> 3)) & (HEAD / 2 - 1)) >= c.rot_half) ? c.kv_delta : 0;

  floatx4 S[2][2], S2[2][2];
  KV r, rB;
  Off off;
  make_off(off, tid);
  if (f1 > f0) {
    const int last = f1 - 1;
    {  // the first four tiles' loads in flight together: r = K(f0+2), V(f0+1); rB = K(f0+3), V(f0+2)
      KV r1;
      load_k(r1, kpage(f0), c.k_s1, tid);
      load_v(r1, vpage(f0) + vdl, c.v_s1, tid);
      load_k(r, kpage(min(f0 + 1, last)), c.k_s1, tid);
      load_v(r, vpage(min(f0 + 1, last)) + vdl, c.v_s1, tid);
      load_v(rB, vpage(min(f0 + 2, last)) + vdl, c.v_s1, tid);
      store_k(r1, kbuf(0), off);
      store_vt(r1, vbuf(0), off);
      load_k(r1, kpage(min(f0 + 2, last)), c.k_s1, tid);
      load_k(rB, kpage(min(f0 + 3, last)), c.k_s1, tid);
      store_k(r, kbuf(1), off);
#pragma unroll
      for (int m = 0; m < 4; ++m) r.k[m] = r1.k[m];
    }
    __syncthreads();
    if constexpr (NB > 0) qk_tile<NB>(S, Q, kbuf(0), off);
    __syncthreads();
    Lds L;
    make_lds(L, off);
    const long kgo = (long)(tid >> 3) * c.k_s1 + (tid & 7) * 16,
               vgo = (long)(4 * (tid & 7)) * c.v_s1 + (tid >> 3) * 16 + vdl;
    // iteration j stores K(j+2), V(j+1) from its stage (r: even i, rB: odd) and loads K(j+4), V(j+3) into it
    int j = f0;
    for (; j + 1 < f1; j += 2) {
      if constexpr (NB > 0) rescale_tile<NB>(S, mref, lsum, qk_scale, j == f0);
      advance(min(j + 3, last) / TPB);
      fused<0, NB>(S, S2, Q, mref, lsum, qk_scale, smem, r, L, kpage(min(j + 4, last)) + kgo,
                   vpage(min(j + 3, last)) + vgo, c.v_s1);
      __syncthreads();
      if constexpr (NB > 0) rescale_tile<NB>(S2, mref, lsum, qk_scale, false);
      advance(min(j + 4, last) / TPB);
      fused<1, NB>(S2, S, Q, mref, lsum, qk_scale, smem, rB, L, kpage(min(j + 5, last)) + kgo,
                   vpage(min(j + 4, last)) + vgo, c.v_s1);
      __syncthreads();
    }
    if (j < f1) {
      if constexpr (NB > 0) rescale_tile<NB>(S, mref, lsum, qk_scale, j == f0);
      advance(min(j + 3, last) / TPB);
      fused<0, NB>(S, S2, Q, mref, lsum, qk_scale, smem, r, L, kpage(min(j + 4, last)) + kgo,
                   vpage(min(j + 3, last)) + vgo, c.v_s1);
      __syncthreads();
    }
  }
  // the causal tail: masked keys, keys past seq_len zeroed (pages read directly)
  for (int j = f1; j < c.t1; ++j) {
    const int nvalid = min(TILE, c.seq_len - j * TILE);
    const uint32_t blk = (uint32_t)c.bt_row[j / TPB];
    load_k_masked(r, c.khead + ((uint64_t)blk * c.ks0 + (j % TPB) * c.kt), c.k_s1, tid, nvalid);
    load_v_masked(r, c.vhead + ((uint64_t)blk * c.vs0 + (j % TPB) * c.vt) + vdl, c.v_s1, tid, nvalid);
    __syncthreads();
    store_k(r, kbuf(0), off);
    store_vt(r, vbuf(0), off);
    __syncthreads();
    if constexpr (NB > 0) {
      qk_tile<NB>(S, Q, kbuf(0), off);
#pragma unroll
      for (int rb = 0; rb < NB; ++rb) {
        const int lim = c.ctx + 2 * (B0 + rb) + (l16 >> 3) + 1;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
          for (int t = 0; t < 4; ++t)
            if (j * TILE + 16 * kb + 4 * g + t >= lim) S[rb][kb][t] = -INFINITY;
      }
      rescale_tile<NB>(S, mref, lsum, qk_scale, j == f0);
      uint64_t P[2];
#pragma unroll
      for (int rb = 0; rb < NB; ++rb) {
        const float mu = mref[rb] == -INFINITY ? 0.f : mref[rb];  // a row that has seen no key: P = 0
        float p[2][4];
        float s = 0.f;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb)
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            p[kb][t] = __builtin_amdgcn_exp2f(fmaf(S[rb][kb][t], qk_scale, POFF - mu));
            s += p[kb][t];
          }
        lsum[rb] += s;
        P[rb] = pack_p(p);
      }
      pv_tile<NB>(P, vbuf(0), off);
    }
  }

  if constexpr (NB > 0) {
    acc_fence();
    if (c.part) {  // the piece's slot: row 16B + r, the unnormalized output, max and sum
      unroll<0, NB>([&](auto R) {
        constexpr int rb = decltype(R)::value;
        const int B = B0 + rb;
        const float Lr = wave_sum_g(lsum[rb]);
        unroll<0, 32>([&](auto I) {
          constexpr int db = decltype(I)::value;
          const floatx4 o = get_pin<32 * rb + db>() * c.v_scale;
#pragma unroll
          for (int t = 0; t < 4; ++t)
            if (2 * B + ((4 * g + t) >> 3) < c.q_len) c.part[(16 * B + 4 * g + t) * HEAD + 16 * db + l16] = o[t];
        });
        if (g == 0 && 2 * B + (l16 >> 3) < c.q_len) {
          c.part[64 * HEAD + 16 * B + l16] = mref[rb];
          c.part[64 * HEAD + 64 + 16 * B + l16] = Lr;
        }
      });
      return;
    }
    // AITER's partials: the unnormalized output, the row max (log2 units) and sum; P's 2^POFF is in both
    const long seg_off = (long)c.seg * HEAD;
    unroll<0, NB>([&](auto R) {
      constexpr int rb = decltype(R)::value;
      const int B = B0 + rb;
      const float Lr = wave_sum_g(lsum[rb]);
      unroll<0, 32>([&](auto I) {  // register t: row 4g + t, dim 16db + l16
        constexpr int db = decltype(I)::value;
        const floatx4 o = get_pin<32 * rb + db>() * c.v_scale;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const int rr = 4 * g + t, tok = 2 * B + (rr >> 3);
          if (tok < c.q_len)
            c.segm_out[((long)(c.q_start + tok) * c.n_qh + c.kv_head * QPK + (rr & 7)) * c.nseg * HEAD + seg_off +
                       16 * db + l16] = o[t];
        }
      });
      const int tok = 2 * B + (l16 >> 3);
      if (g == 0 && tok < c.q_len) {
        const long s = ((long)(c.q_start + tok) * c.n_qh + c.kv_head * QPK + (l16 & 7)) * c.nseg + c.seg;
        c.segm_max[s] = mref[rb];
        c.segm_expsum[s] = Lr;
      }
    });
  }
}

// grid: segment fastest, then KV head, then the sequences longest first (each workgroup ranks the batch's
// lengths), so a sequence's segments spread over the XCDs and the longest work items never start last
#endif  // __gfx942__
__global__ __launch_bounds__(256, 1) void ua_verify_gfx942_split_kernel(
    float* __restrict__ segm_out, float* __restrict__ segm_max, float* __restrict__ segm_expsum,
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ bt, const int* __restrict__ seq_lens, const int* __restrict__ cu_q, float scale,
    const float* __restrict__ qd, const float* __restrict__ kd, const float* __restrict__ vd, int num_seqs,
    int bt_stride, int q_s0, int q_s1, long k_s0, int k_s1, int k_s2, long v_s0, int v_s1, int v_s2, int n_kv,
    int nseg, int n_qh, long kv_delta, int rot_half) {
#if defined(__gfx942__)
  __shared__ __attribute__((aligned(16))) uint8_t smem[4 * KBYTES];

  const int lane = threadIdx.x & 63, w = threadIdx.x >> 6;
  const int pid = blockIdx.x;
  const int seg = pid % nseg;
  const int kv_head = (pid / nseg) % n_kv;
  const int rank = pid / (nseg * n_kv);
  int seq = 0;  // the sequence of this rank, longest first (ties by index): every wave finds it
  for (int base = 0; base < num_seqs; base += 64) {
    const int i = base + lane;
    bool hit = false;
    if (i < num_seqs) {
      const int li = seq_lens[i];
      int rk = 0;
      for (int k = 0; k < num_seqs; ++k) {
        const int lk = seq_lens[k];
        rk += (lk > li) || (lk == li && k < i);
      }
      hit = rk == rank;
    }
    const uint64_t m = __builtin_amdgcn_ballot_w64(hit);
    if (m) {
      seq = base + __builtin_ctzll(m);
      break;
    }
  }
  Call c;
  c.seq_len = seq_lens[seq];
  c.q_start = cu_q[seq];
  c.q_len = cu_q[seq + 1] - c.q_start;
  // AITER's split (reduce_segments reads the same one)
  const int tps = (c.seq_len + nseg * TILE - 1) / (nseg * TILE);
  const int t0 = seg * tps;
  if (t0 * TILE >= c.seq_len) return;
  c.ctx = c.seq_len - c.q_len;
  c.t1 = min(t0 + tps, (c.seq_len + TILE - 1) / TILE);
  c.f0 = t0;
  c.f1 = max(min(c.t1, (c.ctx + 1) / TILE), t0);  // tiles every query row sees whole, then the tail
  c.segm_out = segm_out;
  c.segm_max = segm_max;
  c.segm_expsum = segm_expsum;
  c.q = q;
  c.bt_row = bt + (long)seq * bt_stride;
  c.khead = kc + (long)kv_head * k_s2;
  c.vhead = vc + (long)kv_head * v_s2;
  c.q_s0 = q_s0;
  c.q_s1 = q_s1;
  c.k_s1 = k_s1;
  c.v_s1 = v_s1;
  c.ks0 = (uint32_t)k_s0;
  c.vs0 = (uint32_t)v_s0;
  c.kt = (uint32_t)(TILE * k_s1);
  c.vt = (uint32_t)(TILE * v_s1);
  c.kv_head = kv_head;
  c.seg = seg;
  c.nseg = nseg;
  c.n_qh = n_qh;
  c.qk_scale = scale * 1.4426950408889634f * qd[0] * kd[0];
  c.v_scale = vd[0];
  c.kv_delta = kv_delta;
  c.rot_half = rot_half;
  c.part = nullptr;
  // wave w takes row block w when the sequence's queries reach it (wave-uniform)
  if (16 * w < c.q_len * QPK) run<1>(c, smem, w);
  else run<0>(c, smem, w);
#endif  // __gfx942__
}
#if defined(__gfx942__)

// Balanced mode: the call's key tiles (items (sequence, KV head) in order, cdiv(seq_len, 32) tiles each) split
// evenly over the grid's G workgroups, one per CU: workgroup w takes tiles [w B, (w + 1) B) of the concatenation,
// B = cdiv(T, G), as pieces of the items it overlaps; the piece of item i in workgroup w writes slot w + i (an
// item's pieces are consecutive workgroups, so the slots never collide), and ua_verify_hip_combine merges them.
__device__ __forceinline__ int seq_tiles(int len) { return (len + TILE - 1) / TILE; }

#endif  // __gfx942__
__global__ __launch_bounds__(256, 1) void ua_verify_gfx942_balanced_kernel(
    float* __restrict__ part, const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc, const int* __restrict__ bt, const int* __restrict__ seq_lens,
    const int* __restrict__ cu_q, float scale, const float* __restrict__ qd, const float* __restrict__ kd,
    const float* __restrict__ vd, int num_seqs, int bt_stride, int q_s0, int q_s1, long k_s0, int k_s1, int k_s2,
    long v_s0, int v_s1, int v_s2, int n_kv, long kv_delta, int rot_half) {
#if defined(__gfx942__)
  __shared__ __attribute__((aligned(16))) uint8_t smem[4 * KBYTES];
  const int w = threadIdx.x >> 6;
  const int G = gridDim.x;
  long T = 0;
  for (int s = 0; s < num_seqs; ++s) T += (long)n_kv * seq_tiles(seq_lens[s]);
  const long Bt = (T + G - 1) / G;
  const long lo = (long)blockIdx.x * Bt, hi = min(T, lo + Bt);
  if (lo >= hi) return;
  Call c;
  c.q = q;
  c.q_s0 = q_s0;
  c.q_s1 = q_s1;
  c.k_s1 = k_s1;
  c.v_s1 = v_s1;
  c.ks0 = (uint32_t)k_s0;
  c.vs0 = (uint32_t)v_s0;
  c.kt = (uint32_t)(TILE * k_s1);
  c.vt = (uint32_t)(TILE * v_s1);
  c.seg = 0;
  c.nseg = 1;
  c.n_qh = 0;
  c.segm_out = c.segm_max = c.segm_expsum = nullptr;
  c.qk_scale = scale * 1.4426950408889634f * qd[0] * kd[0];
  c.v_scale = vd[0];
  c.kv_delta = kv_delta;
  c.rot_half = rot_half;
  long a = 0;  // the first tile of item i in the concatenation
  int first = 1;
  for (int s = 0; s < num_seqs && a < hi; ++s) {
    const int len = seq_lens[s], nt = seq_tiles(len);
    for (int h = 0; h < n_kv && a < hi; ++h, a += nt) {
      if (a + nt <= lo) continue;
      const int p0 = (int)(max(lo, a) - a), p1 = (int)(min(hi, a + nt) - a);
      if (!first) __syncthreads();  // the previous piece's last LDS reads
      first = 0;
      const int i = s * n_kv + h;
      c.seq_len = len;
      c.q_start = cu_q[s];
      c.q_len = cu_q[s + 1] - c.q_start;
      c.ctx = len - c.q_len;
      c.kv_head = h;
      c.bt_row = bt + (long)s * bt_stride;
      c.khead = kc + (long)h * k_s2;
      c.vhead = vc + (long)h * v_s2;
      c.f0 = p0;
      c.f1 = max(min(p1, (c.ctx + 1) / TILE), p0);
      c.t1 = p1;
      c.part = part + (long)(blockIdx.x + i) * PSLOT;
      if (16 * w < c.q_len * QPK) run<1>(c, smem, w);
      else run<0>(c, smem, w);
    }
  }
#endif  // __gfx942__
}
#if defined(__gfx942__)

// Merges the balanced mode's pieces: one workgroup per (token, query head), 128 threads x 4 dims
#endif  // __gfx942__
__global__ __launch_bounds__(128) void ua_verify_gfx942_combine_kernel(
    uint16_t* __restrict__ out, const float* __restrict__ part, const int* __restrict__ seq_lens,
    const int* __restrict__ cu_q, int num_seqs, int n_kv, int n_qh, int o_s0, int o_s1, int G) {
#if defined(__gfx942__)
  const int tok = blockIdx.x, head = blockIdx.y;
  if (tok >= cu_q[num_seqs]) return;  // a CUDA graph's padding token
  // the token's sequence: the last k with cu_q[k] <= tok (an empty sequence, a graph's padding, starts where the
  // next one does and owns no token)
  int s = 0;
  long A = 0, T = 0;
  for (int k = 0; k < num_seqs; ++k) {
    if (cu_q[k] <= tok) s = k;
    T += (long)n_kv * seq_tiles(seq_lens[k]);
  }
  for (int k = 0; k < s; ++k) A += (long)n_kv * seq_tiles(seq_lens[k]);
  const int kvh = head / QPK, nt = seq_tiles(seq_lens[s]);
  A += (long)kvh * nt;
  const int i = s * n_kv + kvh;
  const int row = (tok - cu_q[s]) * QPK + head % QPK;
  const long Bt = (T + G - 1) / G;
  const int wa = (int)(A / Bt), wb = (int)((A + nt - 1) / Bt), np = wb - wa + 1;
  // the pieces' max and sum through LDS (a piece per thread), then the outputs eight pieces at a time: an item
  // of a short batch has up to G pieces, and a dependent load per piece would leave this latency-bound
  __shared__ float wgt[512];
  __shared__ float red[2];
  float m = -INFINITY;
  for (int x = threadIdx.x; x < np; x += 128) m = fmaxf(m, part[(long)(wa + x + i) * PSLOT + 64 * HEAD + row]);
  m = fmaxf(m, __shfl_xor(m, 32));
  m = fmaxf(m, __shfl_xor(m, 16));
  m = fmaxf(m, __shfl_xor(m, 8));
  m = fmaxf(m, __shfl_xor(m, 4));
  m = fmaxf(m, __shfl_xor(m, 2));
  m = fmaxf(m, __shfl_xor(m, 1));
  if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = m;
  __syncthreads();
  const float M = fmaxf(red[0], red[1]);
  float l = 0.f;
  for (int x = threadIdx.x; x < np; x += 128) {
    const float* ps = part + (long)(wa + x + i) * PSLOT;
    const float e = __builtin_amdgcn_exp2f(ps[64 * HEAD + row] - M);
    wgt[x] = e;
    l += e * ps[64 * HEAD + 64 + row];
  }
  l += __shfl_xor(l, 32);
  l += __shfl_xor(l, 16);
  l += __shfl_xor(l, 8);
  l += __shfl_xor(l, 4);
  l += __shfl_xor(l, 2);
  l += __shfl_xor(l, 1);
  __syncthreads();
  if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = l;
  __syncthreads();
  const float L = red[0] + red[1];
  floatx4 o = {0, 0, 0, 0};
  const float* base = part + (long)(wa + i) * PSLOT + row * HEAD + 4 * threadIdx.x;
  int x = 0;
  for (; x + 8 <= np; x += 8) {
    floatx4 v[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) v[u] = *(const floatx4*)(base + (long)(x + u) * PSLOT);
#pragma unroll
    for (int u = 0; u < 8; ++u) o += wgt[x + u] * v[u];
  }
  for (; x < np; ++x) o += wgt[x] * *(const floatx4*)(base + (long)x * PSLOT);
  o *= 1.f / L;
  uint32_t pk0, pk1;
  {
    auto bf = [](float f) -> uint32_t {
      uint32_t u = __float_as_uint(f);
      u += 0x7FFFu + ((u >> 16) & 1u);
      return u >> 16;
    };
    pk0 = bf(o[0]) | (bf(o[1]) << 16);
    pk1 = bf(o[2]) | (bf(o[3]) << 16);
  }
  uint32_t* dst = (uint32_t*)(out + (long)tok * o_s0 + (long)head * o_s1 + 4 * threadIdx.x);
  dst[0] = pk0;
  dst[1] = pk1;
#endif  // __gfx942__
}
#if defined(__gfx942__)
#endif  // __gfx942__

#undef kbuf
#undef vbuf

}  // namespace

namespace aiter {

namespace {

void check_common(const char* op,
                  const aiter_tensor_t& q,
                  const aiter_tensor_t& k_cache,
                  const aiter_tensor_t& v_cache,
                  const aiter_tensor_t& block_table,
                  const aiter_tensor_t& seq_lens,
                  const aiter_tensor_t& cu_seqlens_q,
                  const aiter_tensor_t& q_descale,
                  const aiter_tensor_t& k_descale,
                  const aiter_tensor_t& v_descale,
                  int max_seqlen_q,
                  int k_as_v_rot_half)
{
    AITER_CHECK(q.dtype() == AITER_DTYPE_fp8 && k_cache.dtype() == AITER_DTYPE_fp8 &&
                    v_cache.dtype() == AITER_DTYPE_fp8,
                op, ": FP8 q and KV cache only");
    AITER_CHECK(q.dim() == 3 && k_cache.dim() == 4 && v_cache.dim() == 4,
                op, ": q [tokens, heads, 512], KV [blocks, 64, kv heads, 512]");
    AITER_CHECK(q.size(2) == HEAD && k_cache.size(3) == HEAD && v_cache.size(3) == HEAD, op, ": head size 512 only");
    AITER_CHECK(k_cache.size(1) == BLOCK_SIZE && v_cache.size(1) == BLOCK_SIZE, op, ": KV pages of 64 tokens only");
    AITER_CHECK(q.size(1) == k_cache.size(2) * QPK && v_cache.size(2) == k_cache.size(2),
                op, ": 8 query heads per KV head only");
    AITER_CHECK(max_seqlen_q >= 1 && max_seqlen_q * QPK <= 64, op, ": at most 64 query rows per KV head");
    AITER_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                op, ": contiguous head dimension only");
    AITER_CHECK(block_table.dtype() == AITER_DTYPE_i32 && block_table.stride(1) == 1 &&
                    seq_lens.dtype() == AITER_DTYPE_i32 && cu_seqlens_q.dtype() == AITER_DTYPE_i32,
                op, ": int32 block table (contiguous rows), seq_lens, cu_seqlens_q");
    AITER_CHECK(q_descale.dtype() == AITER_DTYPE_fp32 && k_descale.dtype() == AITER_DTYPE_fp32 &&
                    v_descale.dtype() == AITER_DTYPE_fp32,
                op, ": fp32 descales (one each)");
    const int64_t lim = int64_t(1) << 31;
    AITER_CHECK(q.stride(0) < lim && q.stride(1) < lim && k_cache.stride(1) < lim && k_cache.stride(2) < lim &&
                    v_cache.stride(1) < lim && v_cache.stride(2) < lim && block_table.stride(0) < lim &&
                    k_cache.stride(0) < (int64_t(1) << 32) && v_cache.stride(0) < (int64_t(1) << 32),
                op, ": strides in 32 bits only");
    AITER_CHECK(k_as_v_rot_half >= 0 && k_as_v_rot_half < HEAD / 2 && k_as_v_rot_half % 16 == 0,
                op, ": k_as_v_rot_half a multiple of 16 in [0, 256)");
    AITER_CHECK(k_as_v_rot_half == 0 ||
                    (k_cache.stride(0) == v_cache.stride(0) && k_cache.stride(1) == v_cache.stride(1) &&
                     k_cache.stride(2) == v_cache.stride(2)),
                op, ": K-as-V needs K and V caches with equal strides");
}

long kv_delta(const aiter_tensor_t& k_cache, const aiter_tensor_t& v_cache, int k_as_v_rot_half)
{
    return k_as_v_rot_half ? long(static_cast<const uint8_t*>(k_cache.data_ptr()) -
                                  static_cast<const uint8_t*>(v_cache.data_ptr()))
                           : 0;
}

}  // namespace

void unified_attention_verify_gfx942_split(const aiter_tensor_t& segm_output,
                                           const aiter_tensor_t& segm_max,
                                           const aiter_tensor_t& segm_expsum,
                                           const aiter_tensor_t& q,
                                           const aiter_tensor_t& k_cache,
                                           const aiter_tensor_t& v_cache,
                                           const aiter_tensor_t& block_table,
                                           const aiter_tensor_t& seq_lens,
                                           const aiter_tensor_t& cu_seqlens_q,
                                           float softmax_scale,
                                           const aiter_tensor_t& q_descale,
                                           const aiter_tensor_t& k_descale,
                                           const aiter_tensor_t& v_descale,
                                           int num_seqs,
                                           int max_seqlen_q,
                                           int num_segments,
                                           int k_as_v_rot_half)
{
    const char* op = "unified_attention_verify_gfx942_split";
    check_common(op, q, k_cache, v_cache, block_table, seq_lens, cu_seqlens_q, q_descale, k_descale, v_descale,
                 max_seqlen_q, k_as_v_rot_half);
    const int64_t num_tokens = q.size(0), num_heads = q.size(1);
    AITER_CHECK(segm_output.dtype() == AITER_DTYPE_fp32 && segm_max.dtype() == AITER_DTYPE_fp32 &&
                    segm_expsum.dtype() == AITER_DTYPE_fp32,
                op, ": fp32 partials");
    AITER_CHECK(segm_output.is_contiguous() && segm_max.is_contiguous() && segm_expsum.is_contiguous() &&
                    segm_output.dim() == 4 && segm_output.size(0) >= num_tokens &&
                    segm_output.size(1) == num_heads && segm_output.size(2) == num_segments &&
                    segm_output.size(3) == HEAD && segm_max.numel() >= size_t(num_tokens * num_heads * num_segments) &&
                    segm_expsum.numel() >= size_t(num_tokens * num_heads * num_segments),
                op, ": contiguous partials [tokens, heads, num_segments, 512], max and sum [tokens, heads, num_segments]");
    AITER_CHECK(num_segments >= 1, op, ": num_segments >= 1");
    if(num_tokens == 0 || num_seqs == 0)
        return;
    const int n_kv = int(k_cache.size(2));
    const hipStream_t stream = aiter::getCurrentHIPStream();
    ua_verify_gfx942_split_kernel<<<dim3(num_segments * n_kv * num_seqs), dim3(256), 0, stream>>>(
        static_cast<float*>(segm_output.data_ptr()),
        static_cast<float*>(segm_max.data_ptr()),
        static_cast<float*>(segm_expsum.data_ptr()),
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(k_cache.data_ptr()),
        static_cast<const uint8_t*>(v_cache.data_ptr()),
        static_cast<const int*>(block_table.data_ptr()),
        static_cast<const int*>(seq_lens.data_ptr()),
        static_cast<const int*>(cu_seqlens_q.data_ptr()),
        softmax_scale,
        static_cast<const float*>(q_descale.data_ptr()),
        static_cast<const float*>(k_descale.data_ptr()),
        static_cast<const float*>(v_descale.data_ptr()),
        num_seqs,
        int(block_table.stride(0)),
        int(q.stride(0)),
        int(q.stride(1)),
        long(k_cache.stride(0)),
        int(k_cache.stride(1)),
        int(k_cache.stride(2)),
        long(v_cache.stride(0)),
        int(v_cache.stride(1)),
        int(v_cache.stride(2)),
        n_kv,
        num_segments,
        int(num_heads),
        kv_delta(k_cache, v_cache, k_as_v_rot_half),
        k_as_v_rot_half);
    HIP_CALL_LAUNCH(hipGetLastError());
}

void unified_attention_verify_gfx942_balanced(const aiter_tensor_t& out,
                                              const aiter_tensor_t& workspace,
                                              const aiter_tensor_t& q,
                                              const aiter_tensor_t& k_cache,
                                              const aiter_tensor_t& v_cache,
                                              const aiter_tensor_t& block_table,
                                              const aiter_tensor_t& seq_lens,
                                              const aiter_tensor_t& cu_seqlens_q,
                                              float softmax_scale,
                                              const aiter_tensor_t& q_descale,
                                              const aiter_tensor_t& k_descale,
                                              const aiter_tensor_t& v_descale,
                                              int num_seqs,
                                              int max_seqlen_q,
                                              int num_workgroups,
                                              int k_as_v_rot_half)
{
    const char* op = "unified_attention_verify_gfx942_balanced";
    check_common(op, q, k_cache, v_cache, block_table, seq_lens, cu_seqlens_q, q_descale, k_descale, v_descale,
                 max_seqlen_q, k_as_v_rot_half);
    const int64_t num_tokens = q.size(0), num_heads = q.size(1);
    const int n_kv = int(k_cache.size(2));
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16 && out.dim() == 3 && out.size(0) >= num_tokens &&
                    out.size(1) == num_heads && out.size(2) == HEAD && out.stride(2) == 1 &&
                    out.stride(0) < (int64_t(1) << 31) && out.stride(1) < (int64_t(1) << 31),
                op, ": BF16 out [tokens, heads, 512], contiguous head dimension, 32-bit strides");
    // the combine holds a weight per piece in LDS: an item has at most num_workgroups pieces
    AITER_CHECK(num_workgroups >= 1 && num_workgroups <= 512, op, ": 1 to 512 workgroups");
    AITER_CHECK(workspace.dtype() == AITER_DTYPE_fp32 &&
                    workspace.numel() >= size_t(num_workgroups + int64_t(num_seqs) * n_kv) * PSLOT,
                op, ": fp32 workspace of (num_workgroups + num_seqs * kv heads) * (64 * 512 + 128) floats");
    if(num_tokens == 0 || num_seqs == 0)
        return;
    const hipStream_t stream = aiter::getCurrentHIPStream();
    float* part = static_cast<float*>(workspace.data_ptr());
    ua_verify_gfx942_balanced_kernel<<<dim3(num_workgroups), dim3(256), 0, stream>>>(
        part,
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(k_cache.data_ptr()),
        static_cast<const uint8_t*>(v_cache.data_ptr()),
        static_cast<const int*>(block_table.data_ptr()),
        static_cast<const int*>(seq_lens.data_ptr()),
        static_cast<const int*>(cu_seqlens_q.data_ptr()),
        softmax_scale,
        static_cast<const float*>(q_descale.data_ptr()),
        static_cast<const float*>(k_descale.data_ptr()),
        static_cast<const float*>(v_descale.data_ptr()),
        num_seqs,
        int(block_table.stride(0)),
        int(q.stride(0)),
        int(q.stride(1)),
        long(k_cache.stride(0)),
        int(k_cache.stride(1)),
        int(k_cache.stride(2)),
        long(v_cache.stride(0)),
        int(v_cache.stride(1)),
        int(v_cache.stride(2)),
        n_kv,
        kv_delta(k_cache, v_cache, k_as_v_rot_half),
        k_as_v_rot_half);
    HIP_CALL_LAUNCH(hipGetLastError());
    // a token past cu_seqlens_q[num_seqs] (a CUDA graph's padding) is skipped by the combine
    ua_verify_gfx942_combine_kernel<<<dim3(int(num_tokens), int(num_heads)), dim3(128), 0, stream>>>(
        static_cast<uint16_t*>(out.data_ptr()),
        part,
        static_cast<const int*>(seq_lens.data_ptr()),
        static_cast<const int*>(cu_seqlens_q.data_ptr()),
        num_seqs,
        n_kv,
        int(num_heads),
        int(out.stride(0)),
        int(out.stride(1)),
        num_workgroups);
    HIP_CALL_LAUNCH(hipGetLastError());
}

}  // namespace aiter
