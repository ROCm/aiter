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
// in AGPRs at one wave per SIMD; it lives only in inline asm that names its AGPRs (a0-a255), the P.V
// MFMAs and the rescale, so the compiler never moves it (with "+a" operands its allocator splits the
// accumulator between VGPRs and AGPRs, or spills it once the rescale sits behind per-row branches).
//
// Online softmax: a wave-uniform branch per 16-row block rescales the accumulator only when a row's tile
// max exceeds its running max (not on the first tile, whose accumulator is still zero), as often as the
// 2d kernel moves its max, but without touching the 256 registers on the other tiles. The accumulator is
// O = P . V, so a lane holds one head dim of rows 4(lane/16) + t in its register t: a row's new max
// scales only the register class t = row % 4 of its block (32 of the block's 128 registers) with that
// row's alpha, fetched from the lane that holds the row's scores. Rows of a class without a new max have
// alpha 1 and the other classes are not touched, so the output is bitwise that of rescaling the whole
// block. A row's new maxima follow the harmonic series (about ln(tiles) per row), so the scaled registers
// per tile drop 3.4x against rescaling the block. P = exp2(s - m + POFF): the running max maps to 2^POFF
// (7), so the FP8 cast of P flushes 7 binades less than with P <= 1; the softmax scale is folded into the
// exp2 FMA.
//
// Orientation (16x16x32 FP8 MFMA, D[m][n] = sum_k A[m][k] B[k][n]; A: m = lane%16, k = 8*(lane/16)+s;
// B: n = lane%16, k = 8*(lane/16)+s; D: n = lane%16, m = 4*(lane/16)+t):
//   S^T = K . Q^T   A = K (m = key), B = Q^T (n = row): a lane holds scores of one row, no transposes
//   O = P . V       A = P (m = row, k = the 8 keys the lane already holds), B = V^T (n = dim); D: a lane
//                   holds dim n = lane%16 of rows m = 4*(lane/16)+t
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
// The kernel is issue-bound at one wave per SIMD: the wave issues one instruction per 4 cycles and a
// 16x16x32 FP8 MFMA takes 16, so every VALU, SALU or LDS instruction that does not fit an MFMA's shadow
// adds its issue time. The main loop is therefore unrolled by two, so each half's K and V buffers are
// compile-time: every LDS access is one of 29 loop-invariant lane offsets plus an immediate, and S(j) and
// S(j+1) alternate between two register sets instead of being copied. The loop head's page and address
// arithmetic runs in unsigned 32-bit pieces (KV block strides under 2^32 bytes, which the launcher checks)
// and reads both block-table windows instead of branching between them. In the QK steps the V(j+1) stores
// take two steps per part (transposes, then LDS writes), the V(j+2) loads follow them, and P(j)'s
// exponentials run two per step, so the work fits the MFMA shadows.
//
// MI300X, Gemma 4 31B global layers (32 q / 4 KV heads): 84-89% of the measured FP8 peak on 16k-token
// chunks on 28-108k of context (the 2d kernel 44-48%), with a lower error against fp32.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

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

// The accumulator lives only in inline asm: block n = 32 rb + db is a[4n:4n+3] by name in every asm that
// touches it (each clobbers what it writes, zero_acc all 256), never a C value. Inline asm is opaque to the
// hazard recognizer: VALU reads of the accumulator go after acc_fence(), which waits out the MFMA latency;
// the P operand written by VALU goes in after pre_pv_fence().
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
ACC_PIN(32, 128, 129, 130, 131)
ACC_PIN(33, 132, 133, 134, 135)
ACC_PIN(34, 136, 137, 138, 139)
ACC_PIN(35, 140, 141, 142, 143)
ACC_PIN(36, 144, 145, 146, 147)
ACC_PIN(37, 148, 149, 150, 151)
ACC_PIN(38, 152, 153, 154, 155)
ACC_PIN(39, 156, 157, 158, 159)
ACC_PIN(40, 160, 161, 162, 163)
ACC_PIN(41, 164, 165, 166, 167)
ACC_PIN(42, 168, 169, 170, 171)
ACC_PIN(43, 172, 173, 174, 175)
ACC_PIN(44, 176, 177, 178, 179)
ACC_PIN(45, 180, 181, 182, 183)
ACC_PIN(46, 184, 185, 186, 187)
ACC_PIN(47, 188, 189, 190, 191)
ACC_PIN(48, 192, 193, 194, 195)
ACC_PIN(49, 196, 197, 198, 199)
ACC_PIN(50, 200, 201, 202, 203)
ACC_PIN(51, 204, 205, 206, 207)
ACC_PIN(52, 208, 209, 210, 211)
ACC_PIN(53, 212, 213, 214, 215)
ACC_PIN(54, 216, 217, 218, 219)
ACC_PIN(55, 220, 221, 222, 223)
ACC_PIN(56, 224, 225, 226, 227)
ACC_PIN(57, 228, 229, 230, 231)
ACC_PIN(58, 232, 233, 234, 235)
ACC_PIN(59, 236, 237, 238, 239)
ACC_PIN(60, 240, 241, 242, 243)
ACC_PIN(61, 244, 245, 246, 247)
ACC_PIN(62, 248, 249, 250, 251)
ACC_PIN(63, 252, 253, 254, 255)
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
template <> __device__ __forceinline__ void scale_cls<1, 0, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a128\n\tv_accvgpr_read_b32 %1, a132\n\tv_accvgpr_read_b32 %2, a136\n\tv_accvgpr_read_b32 %3, a140\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a128, %0\n\tv_accvgpr_write_b32 a132, %1\n\tv_accvgpr_write_b32 a136, %2\n\tv_accvgpr_write_b32 a140, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a128", "a132", "a136", "a140");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a144\n\tv_accvgpr_read_b32 %1, a148\n\tv_accvgpr_read_b32 %2, a152\n\tv_accvgpr_read_b32 %3, a156\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a144, %0\n\tv_accvgpr_write_b32 a148, %1\n\tv_accvgpr_write_b32 a152, %2\n\tv_accvgpr_write_b32 a156, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a144", "a148", "a152", "a156");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a160\n\tv_accvgpr_read_b32 %1, a164\n\tv_accvgpr_read_b32 %2, a168\n\tv_accvgpr_read_b32 %3, a172\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a160, %0\n\tv_accvgpr_write_b32 a164, %1\n\tv_accvgpr_write_b32 a168, %2\n\tv_accvgpr_write_b32 a172, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a160", "a164", "a168", "a172");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a176\n\tv_accvgpr_read_b32 %1, a180\n\tv_accvgpr_read_b32 %2, a184\n\tv_accvgpr_read_b32 %3, a188\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a176, %0\n\tv_accvgpr_write_b32 a180, %1\n\tv_accvgpr_write_b32 a184, %2\n\tv_accvgpr_write_b32 a188, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a176", "a180", "a184", "a188");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a192\n\tv_accvgpr_read_b32 %1, a196\n\tv_accvgpr_read_b32 %2, a200\n\tv_accvgpr_read_b32 %3, a204\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a192, %0\n\tv_accvgpr_write_b32 a196, %1\n\tv_accvgpr_write_b32 a200, %2\n\tv_accvgpr_write_b32 a204, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a192", "a196", "a200", "a204");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a208\n\tv_accvgpr_read_b32 %1, a212\n\tv_accvgpr_read_b32 %2, a216\n\tv_accvgpr_read_b32 %3, a220\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a208, %0\n\tv_accvgpr_write_b32 a212, %1\n\tv_accvgpr_write_b32 a216, %2\n\tv_accvgpr_write_b32 a220, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a208", "a212", "a216", "a220");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a224\n\tv_accvgpr_read_b32 %1, a228\n\tv_accvgpr_read_b32 %2, a232\n\tv_accvgpr_read_b32 %3, a236\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a224, %0\n\tv_accvgpr_write_b32 a228, %1\n\tv_accvgpr_write_b32 a232, %2\n\tv_accvgpr_write_b32 a236, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a224", "a228", "a232", "a236");
}
template <> __device__ __forceinline__ void scale_cls<1, 0, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a240\n\tv_accvgpr_read_b32 %1, a244\n\tv_accvgpr_read_b32 %2, a248\n\tv_accvgpr_read_b32 %3, a252\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a240, %0\n\tv_accvgpr_write_b32 a244, %1\n\tv_accvgpr_write_b32 a248, %2\n\tv_accvgpr_write_b32 a252, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a240", "a244", "a248", "a252");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a129\n\tv_accvgpr_read_b32 %1, a133\n\tv_accvgpr_read_b32 %2, a137\n\tv_accvgpr_read_b32 %3, a141\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a129, %0\n\tv_accvgpr_write_b32 a133, %1\n\tv_accvgpr_write_b32 a137, %2\n\tv_accvgpr_write_b32 a141, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a129", "a133", "a137", "a141");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a145\n\tv_accvgpr_read_b32 %1, a149\n\tv_accvgpr_read_b32 %2, a153\n\tv_accvgpr_read_b32 %3, a157\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a145, %0\n\tv_accvgpr_write_b32 a149, %1\n\tv_accvgpr_write_b32 a153, %2\n\tv_accvgpr_write_b32 a157, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a145", "a149", "a153", "a157");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a161\n\tv_accvgpr_read_b32 %1, a165\n\tv_accvgpr_read_b32 %2, a169\n\tv_accvgpr_read_b32 %3, a173\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a161, %0\n\tv_accvgpr_write_b32 a165, %1\n\tv_accvgpr_write_b32 a169, %2\n\tv_accvgpr_write_b32 a173, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a161", "a165", "a169", "a173");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a177\n\tv_accvgpr_read_b32 %1, a181\n\tv_accvgpr_read_b32 %2, a185\n\tv_accvgpr_read_b32 %3, a189\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a177, %0\n\tv_accvgpr_write_b32 a181, %1\n\tv_accvgpr_write_b32 a185, %2\n\tv_accvgpr_write_b32 a189, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a177", "a181", "a185", "a189");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a193\n\tv_accvgpr_read_b32 %1, a197\n\tv_accvgpr_read_b32 %2, a201\n\tv_accvgpr_read_b32 %3, a205\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a193, %0\n\tv_accvgpr_write_b32 a197, %1\n\tv_accvgpr_write_b32 a201, %2\n\tv_accvgpr_write_b32 a205, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a193", "a197", "a201", "a205");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a209\n\tv_accvgpr_read_b32 %1, a213\n\tv_accvgpr_read_b32 %2, a217\n\tv_accvgpr_read_b32 %3, a221\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a209, %0\n\tv_accvgpr_write_b32 a213, %1\n\tv_accvgpr_write_b32 a217, %2\n\tv_accvgpr_write_b32 a221, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a209", "a213", "a217", "a221");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a225\n\tv_accvgpr_read_b32 %1, a229\n\tv_accvgpr_read_b32 %2, a233\n\tv_accvgpr_read_b32 %3, a237\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a225, %0\n\tv_accvgpr_write_b32 a229, %1\n\tv_accvgpr_write_b32 a233, %2\n\tv_accvgpr_write_b32 a237, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a225", "a229", "a233", "a237");
}
template <> __device__ __forceinline__ void scale_cls<1, 1, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a241\n\tv_accvgpr_read_b32 %1, a245\n\tv_accvgpr_read_b32 %2, a249\n\tv_accvgpr_read_b32 %3, a253\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a241, %0\n\tv_accvgpr_write_b32 a245, %1\n\tv_accvgpr_write_b32 a249, %2\n\tv_accvgpr_write_b32 a253, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a241", "a245", "a249", "a253");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a130\n\tv_accvgpr_read_b32 %1, a134\n\tv_accvgpr_read_b32 %2, a138\n\tv_accvgpr_read_b32 %3, a142\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a130, %0\n\tv_accvgpr_write_b32 a134, %1\n\tv_accvgpr_write_b32 a138, %2\n\tv_accvgpr_write_b32 a142, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a130", "a134", "a138", "a142");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a146\n\tv_accvgpr_read_b32 %1, a150\n\tv_accvgpr_read_b32 %2, a154\n\tv_accvgpr_read_b32 %3, a158\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a146, %0\n\tv_accvgpr_write_b32 a150, %1\n\tv_accvgpr_write_b32 a154, %2\n\tv_accvgpr_write_b32 a158, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a146", "a150", "a154", "a158");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a162\n\tv_accvgpr_read_b32 %1, a166\n\tv_accvgpr_read_b32 %2, a170\n\tv_accvgpr_read_b32 %3, a174\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a162, %0\n\tv_accvgpr_write_b32 a166, %1\n\tv_accvgpr_write_b32 a170, %2\n\tv_accvgpr_write_b32 a174, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a162", "a166", "a170", "a174");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a178\n\tv_accvgpr_read_b32 %1, a182\n\tv_accvgpr_read_b32 %2, a186\n\tv_accvgpr_read_b32 %3, a190\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a178, %0\n\tv_accvgpr_write_b32 a182, %1\n\tv_accvgpr_write_b32 a186, %2\n\tv_accvgpr_write_b32 a190, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a178", "a182", "a186", "a190");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a194\n\tv_accvgpr_read_b32 %1, a198\n\tv_accvgpr_read_b32 %2, a202\n\tv_accvgpr_read_b32 %3, a206\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a194, %0\n\tv_accvgpr_write_b32 a198, %1\n\tv_accvgpr_write_b32 a202, %2\n\tv_accvgpr_write_b32 a206, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a194", "a198", "a202", "a206");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a210\n\tv_accvgpr_read_b32 %1, a214\n\tv_accvgpr_read_b32 %2, a218\n\tv_accvgpr_read_b32 %3, a222\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a210, %0\n\tv_accvgpr_write_b32 a214, %1\n\tv_accvgpr_write_b32 a218, %2\n\tv_accvgpr_write_b32 a222, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a210", "a214", "a218", "a222");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a226\n\tv_accvgpr_read_b32 %1, a230\n\tv_accvgpr_read_b32 %2, a234\n\tv_accvgpr_read_b32 %3, a238\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a226, %0\n\tv_accvgpr_write_b32 a230, %1\n\tv_accvgpr_write_b32 a234, %2\n\tv_accvgpr_write_b32 a238, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a226", "a230", "a234", "a238");
}
template <> __device__ __forceinline__ void scale_cls<1, 2, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a242\n\tv_accvgpr_read_b32 %1, a246\n\tv_accvgpr_read_b32 %2, a250\n\tv_accvgpr_read_b32 %3, a254\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a242, %0\n\tv_accvgpr_write_b32 a246, %1\n\tv_accvgpr_write_b32 a250, %2\n\tv_accvgpr_write_b32 a254, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a242", "a246", "a250", "a254");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 0>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a131\n\tv_accvgpr_read_b32 %1, a135\n\tv_accvgpr_read_b32 %2, a139\n\tv_accvgpr_read_b32 %3, a143\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a131, %0\n\tv_accvgpr_write_b32 a135, %1\n\tv_accvgpr_write_b32 a139, %2\n\tv_accvgpr_write_b32 a143, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a131", "a135", "a139", "a143");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 1>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a147\n\tv_accvgpr_read_b32 %1, a151\n\tv_accvgpr_read_b32 %2, a155\n\tv_accvgpr_read_b32 %3, a159\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a147, %0\n\tv_accvgpr_write_b32 a151, %1\n\tv_accvgpr_write_b32 a155, %2\n\tv_accvgpr_write_b32 a159, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a147", "a151", "a155", "a159");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 2>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a163\n\tv_accvgpr_read_b32 %1, a167\n\tv_accvgpr_read_b32 %2, a171\n\tv_accvgpr_read_b32 %3, a175\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a163, %0\n\tv_accvgpr_write_b32 a167, %1\n\tv_accvgpr_write_b32 a171, %2\n\tv_accvgpr_write_b32 a175, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a163", "a167", "a171", "a175");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 3>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a179\n\tv_accvgpr_read_b32 %1, a183\n\tv_accvgpr_read_b32 %2, a187\n\tv_accvgpr_read_b32 %3, a191\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a179, %0\n\tv_accvgpr_write_b32 a183, %1\n\tv_accvgpr_write_b32 a187, %2\n\tv_accvgpr_write_b32 a191, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a179", "a183", "a187", "a191");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 4>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a195\n\tv_accvgpr_read_b32 %1, a199\n\tv_accvgpr_read_b32 %2, a203\n\tv_accvgpr_read_b32 %3, a207\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a195, %0\n\tv_accvgpr_write_b32 a199, %1\n\tv_accvgpr_write_b32 a203, %2\n\tv_accvgpr_write_b32 a207, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a195", "a199", "a203", "a207");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 5>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a211\n\tv_accvgpr_read_b32 %1, a215\n\tv_accvgpr_read_b32 %2, a219\n\tv_accvgpr_read_b32 %3, a223\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a211, %0\n\tv_accvgpr_write_b32 a215, %1\n\tv_accvgpr_write_b32 a219, %2\n\tv_accvgpr_write_b32 a223, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a211", "a215", "a219", "a223");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 6>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a227\n\tv_accvgpr_read_b32 %1, a231\n\tv_accvgpr_read_b32 %2, a235\n\tv_accvgpr_read_b32 %3, a239\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a227, %0\n\tv_accvgpr_write_b32 a231, %1\n\tv_accvgpr_write_b32 a235, %2\n\tv_accvgpr_write_b32 a239, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a227", "a231", "a235", "a239");
}
template <> __device__ __forceinline__ void scale_cls<1, 3, 7>(float alpha) {
  float t0, t1, t2, t3;
  asm volatile("v_accvgpr_read_b32 %0, a243\n\tv_accvgpr_read_b32 %1, a247\n\tv_accvgpr_read_b32 %2, a251\n\tv_accvgpr_read_b32 %3, a255\n\tv_mul_f32 %0, %0, %4\n\tv_mul_f32 %1, %1, %4\n\tv_mul_f32 %2, %2, %4\n\tv_mul_f32 %3, %3, %4\n\tv_accvgpr_write_b32 a243, %0\n\tv_accvgpr_write_b32 a247, %1\n\tv_accvgpr_write_b32 a251, %2\n\tv_accvgpr_write_b32 a255, %3"
               : "=&v"(t0), "=&v"(t1), "=&v"(t2), "=&v"(t3)
               : "v"(alpha)
               : "a243", "a247", "a251", "a255");
}

// all 256 accumulator registers zeroed (the clobbers also make the kernel allocate them)
__device__ __forceinline__ void zero_acc() {
  asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a1, 0\n\tv_accvgpr_write_b32 a2, 0\n\tv_accvgpr_write_b32 a3, 0\n\tv_accvgpr_write_b32 a4, 0\n\tv_accvgpr_write_b32 a5, 0\n\tv_accvgpr_write_b32 a6, 0\n\tv_accvgpr_write_b32 a7, 0\n\tv_accvgpr_write_b32 a8, 0\n\tv_accvgpr_write_b32 a9, 0\n\tv_accvgpr_write_b32 a10, 0\n\tv_accvgpr_write_b32 a11, 0\n\tv_accvgpr_write_b32 a12, 0\n\tv_accvgpr_write_b32 a13, 0\n\tv_accvgpr_write_b32 a14, 0\n\tv_accvgpr_write_b32 a15, 0\n\tv_accvgpr_write_b32 a16, 0\n\tv_accvgpr_write_b32 a17, 0\n\tv_accvgpr_write_b32 a18, 0\n\tv_accvgpr_write_b32 a19, 0\n\tv_accvgpr_write_b32 a20, 0\n\tv_accvgpr_write_b32 a21, 0\n\tv_accvgpr_write_b32 a22, 0\n\tv_accvgpr_write_b32 a23, 0\n\tv_accvgpr_write_b32 a24, 0\n\tv_accvgpr_write_b32 a25, 0\n\tv_accvgpr_write_b32 a26, 0\n\tv_accvgpr_write_b32 a27, 0\n\tv_accvgpr_write_b32 a28, 0\n\tv_accvgpr_write_b32 a29, 0\n\tv_accvgpr_write_b32 a30, 0\n\tv_accvgpr_write_b32 a31, 0\n\tv_accvgpr_write_b32 a32, 0\n\tv_accvgpr_write_b32 a33, 0\n\tv_accvgpr_write_b32 a34, 0\n\tv_accvgpr_write_b32 a35, 0\n\tv_accvgpr_write_b32 a36, 0\n\tv_accvgpr_write_b32 a37, 0\n\tv_accvgpr_write_b32 a38, 0\n\tv_accvgpr_write_b32 a39, 0\n\tv_accvgpr_write_b32 a40, 0\n\tv_accvgpr_write_b32 a41, 0\n\tv_accvgpr_write_b32 a42, 0\n\tv_accvgpr_write_b32 a43, 0\n\tv_accvgpr_write_b32 a44, 0\n\tv_accvgpr_write_b32 a45, 0\n\tv_accvgpr_write_b32 a46, 0\n\tv_accvgpr_write_b32 a47, 0\n\tv_accvgpr_write_b32 a48, 0\n\tv_accvgpr_write_b32 a49, 0\n\tv_accvgpr_write_b32 a50, 0\n\tv_accvgpr_write_b32 a51, 0\n\tv_accvgpr_write_b32 a52, 0\n\tv_accvgpr_write_b32 a53, 0\n\tv_accvgpr_write_b32 a54, 0\n\tv_accvgpr_write_b32 a55, 0\n\tv_accvgpr_write_b32 a56, 0\n\tv_accvgpr_write_b32 a57, 0\n\tv_accvgpr_write_b32 a58, 0\n\tv_accvgpr_write_b32 a59, 0\n\tv_accvgpr_write_b32 a60, 0\n\tv_accvgpr_write_b32 a61, 0\n\tv_accvgpr_write_b32 a62, 0\n\tv_accvgpr_write_b32 a63, 0\n\tv_accvgpr_write_b32 a64, 0\n\tv_accvgpr_write_b32 a65, 0\n\tv_accvgpr_write_b32 a66, 0\n\tv_accvgpr_write_b32 a67, 0\n\tv_accvgpr_write_b32 a68, 0\n\tv_accvgpr_write_b32 a69, 0\n\tv_accvgpr_write_b32 a70, 0\n\tv_accvgpr_write_b32 a71, 0\n\tv_accvgpr_write_b32 a72, 0\n\tv_accvgpr_write_b32 a73, 0\n\tv_accvgpr_write_b32 a74, 0\n\tv_accvgpr_write_b32 a75, 0\n\tv_accvgpr_write_b32 a76, 0\n\tv_accvgpr_write_b32 a77, 0\n\tv_accvgpr_write_b32 a78, 0\n\tv_accvgpr_write_b32 a79, 0\n\tv_accvgpr_write_b32 a80, 0\n\tv_accvgpr_write_b32 a81, 0\n\tv_accvgpr_write_b32 a82, 0\n\tv_accvgpr_write_b32 a83, 0\n\tv_accvgpr_write_b32 a84, 0\n\tv_accvgpr_write_b32 a85, 0\n\tv_accvgpr_write_b32 a86, 0\n\tv_accvgpr_write_b32 a87, 0\n\tv_accvgpr_write_b32 a88, 0\n\tv_accvgpr_write_b32 a89, 0\n\tv_accvgpr_write_b32 a90, 0\n\tv_accvgpr_write_b32 a91, 0\n\tv_accvgpr_write_b32 a92, 0\n\tv_accvgpr_write_b32 a93, 0\n\tv_accvgpr_write_b32 a94, 0\n\tv_accvgpr_write_b32 a95, 0\n\tv_accvgpr_write_b32 a96, 0\n\tv_accvgpr_write_b32 a97, 0\n\tv_accvgpr_write_b32 a98, 0\n\tv_accvgpr_write_b32 a99, 0\n\tv_accvgpr_write_b32 a100, 0\n\tv_accvgpr_write_b32 a101, 0\n\tv_accvgpr_write_b32 a102, 0\n\tv_accvgpr_write_b32 a103, 0\n\tv_accvgpr_write_b32 a104, 0\n\tv_accvgpr_write_b32 a105, 0\n\tv_accvgpr_write_b32 a106, 0\n\tv_accvgpr_write_b32 a107, 0\n\tv_accvgpr_write_b32 a108, 0\n\tv_accvgpr_write_b32 a109, 0\n\tv_accvgpr_write_b32 a110, 0\n\tv_accvgpr_write_b32 a111, 0\n\tv_accvgpr_write_b32 a112, 0\n\tv_accvgpr_write_b32 a113, 0\n\tv_accvgpr_write_b32 a114, 0\n\tv_accvgpr_write_b32 a115, 0\n\tv_accvgpr_write_b32 a116, 0\n\tv_accvgpr_write_b32 a117, 0\n\tv_accvgpr_write_b32 a118, 0\n\tv_accvgpr_write_b32 a119, 0\n\tv_accvgpr_write_b32 a120, 0\n\tv_accvgpr_write_b32 a121, 0\n\tv_accvgpr_write_b32 a122, 0\n\tv_accvgpr_write_b32 a123, 0\n\tv_accvgpr_write_b32 a124, 0\n\tv_accvgpr_write_b32 a125, 0\n\tv_accvgpr_write_b32 a126, 0\n\tv_accvgpr_write_b32 a127, 0\n\tv_accvgpr_write_b32 a128, 0\n\tv_accvgpr_write_b32 a129, 0\n\tv_accvgpr_write_b32 a130, 0\n\tv_accvgpr_write_b32 a131, 0\n\tv_accvgpr_write_b32 a132, 0\n\tv_accvgpr_write_b32 a133, 0\n\tv_accvgpr_write_b32 a134, 0\n\tv_accvgpr_write_b32 a135, 0\n\tv_accvgpr_write_b32 a136, 0\n\tv_accvgpr_write_b32 a137, 0\n\tv_accvgpr_write_b32 a138, 0\n\tv_accvgpr_write_b32 a139, 0\n\tv_accvgpr_write_b32 a140, 0\n\tv_accvgpr_write_b32 a141, 0\n\tv_accvgpr_write_b32 a142, 0\n\tv_accvgpr_write_b32 a143, 0\n\tv_accvgpr_write_b32 a144, 0\n\tv_accvgpr_write_b32 a145, 0\n\tv_accvgpr_write_b32 a146, 0\n\tv_accvgpr_write_b32 a147, 0\n\tv_accvgpr_write_b32 a148, 0\n\tv_accvgpr_write_b32 a149, 0\n\tv_accvgpr_write_b32 a150, 0\n\tv_accvgpr_write_b32 a151, 0\n\tv_accvgpr_write_b32 a152, 0\n\tv_accvgpr_write_b32 a153, 0\n\tv_accvgpr_write_b32 a154, 0\n\tv_accvgpr_write_b32 a155, 0\n\tv_accvgpr_write_b32 a156, 0\n\tv_accvgpr_write_b32 a157, 0\n\tv_accvgpr_write_b32 a158, 0\n\tv_accvgpr_write_b32 a159, 0\n\tv_accvgpr_write_b32 a160, 0\n\tv_accvgpr_write_b32 a161, 0\n\tv_accvgpr_write_b32 a162, 0\n\tv_accvgpr_write_b32 a163, 0\n\tv_accvgpr_write_b32 a164, 0\n\tv_accvgpr_write_b32 a165, 0\n\tv_accvgpr_write_b32 a166, 0\n\tv_accvgpr_write_b32 a167, 0\n\tv_accvgpr_write_b32 a168, 0\n\tv_accvgpr_write_b32 a169, 0\n\tv_accvgpr_write_b32 a170, 0\n\tv_accvgpr_write_b32 a171, 0\n\tv_accvgpr_write_b32 a172, 0\n\tv_accvgpr_write_b32 a173, 0\n\tv_accvgpr_write_b32 a174, 0\n\tv_accvgpr_write_b32 a175, 0\n\tv_accvgpr_write_b32 a176, 0\n\tv_accvgpr_write_b32 a177, 0\n\tv_accvgpr_write_b32 a178, 0\n\tv_accvgpr_write_b32 a179, 0\n\tv_accvgpr_write_b32 a180, 0\n\tv_accvgpr_write_b32 a181, 0\n\tv_accvgpr_write_b32 a182, 0\n\tv_accvgpr_write_b32 a183, 0\n\tv_accvgpr_write_b32 a184, 0\n\tv_accvgpr_write_b32 a185, 0\n\tv_accvgpr_write_b32 a186, 0\n\tv_accvgpr_write_b32 a187, 0\n\tv_accvgpr_write_b32 a188, 0\n\tv_accvgpr_write_b32 a189, 0\n\tv_accvgpr_write_b32 a190, 0\n\tv_accvgpr_write_b32 a191, 0\n\tv_accvgpr_write_b32 a192, 0\n\tv_accvgpr_write_b32 a193, 0\n\tv_accvgpr_write_b32 a194, 0\n\tv_accvgpr_write_b32 a195, 0\n\tv_accvgpr_write_b32 a196, 0\n\tv_accvgpr_write_b32 a197, 0\n\tv_accvgpr_write_b32 a198, 0\n\tv_accvgpr_write_b32 a199, 0\n\tv_accvgpr_write_b32 a200, 0\n\tv_accvgpr_write_b32 a201, 0\n\tv_accvgpr_write_b32 a202, 0\n\tv_accvgpr_write_b32 a203, 0\n\tv_accvgpr_write_b32 a204, 0\n\tv_accvgpr_write_b32 a205, 0\n\tv_accvgpr_write_b32 a206, 0\n\tv_accvgpr_write_b32 a207, 0\n\tv_accvgpr_write_b32 a208, 0\n\tv_accvgpr_write_b32 a209, 0\n\tv_accvgpr_write_b32 a210, 0\n\tv_accvgpr_write_b32 a211, 0\n\tv_accvgpr_write_b32 a212, 0\n\tv_accvgpr_write_b32 a213, 0\n\tv_accvgpr_write_b32 a214, 0\n\tv_accvgpr_write_b32 a215, 0\n\tv_accvgpr_write_b32 a216, 0\n\tv_accvgpr_write_b32 a217, 0\n\tv_accvgpr_write_b32 a218, 0\n\tv_accvgpr_write_b32 a219, 0\n\tv_accvgpr_write_b32 a220, 0\n\tv_accvgpr_write_b32 a221, 0\n\tv_accvgpr_write_b32 a222, 0\n\tv_accvgpr_write_b32 a223, 0\n\tv_accvgpr_write_b32 a224, 0\n\tv_accvgpr_write_b32 a225, 0\n\tv_accvgpr_write_b32 a226, 0\n\tv_accvgpr_write_b32 a227, 0\n\tv_accvgpr_write_b32 a228, 0\n\tv_accvgpr_write_b32 a229, 0\n\tv_accvgpr_write_b32 a230, 0\n\tv_accvgpr_write_b32 a231, 0\n\tv_accvgpr_write_b32 a232, 0\n\tv_accvgpr_write_b32 a233, 0\n\tv_accvgpr_write_b32 a234, 0\n\tv_accvgpr_write_b32 a235, 0\n\tv_accvgpr_write_b32 a236, 0\n\tv_accvgpr_write_b32 a237, 0\n\tv_accvgpr_write_b32 a238, 0\n\tv_accvgpr_write_b32 a239, 0\n\tv_accvgpr_write_b32 a240, 0\n\tv_accvgpr_write_b32 a241, 0\n\tv_accvgpr_write_b32 a242, 0\n\tv_accvgpr_write_b32 a243, 0\n\tv_accvgpr_write_b32 a244, 0\n\tv_accvgpr_write_b32 a245, 0\n\tv_accvgpr_write_b32 a246, 0\n\tv_accvgpr_write_b32 a247, 0\n\tv_accvgpr_write_b32 a248, 0\n\tv_accvgpr_write_b32 a249, 0\n\tv_accvgpr_write_b32 a250, 0\n\tv_accvgpr_write_b32 a251, 0\n\tv_accvgpr_write_b32 a252, 0\n\tv_accvgpr_write_b32 a253, 0\n\tv_accvgpr_write_b32 a254, 0\n\tv_accvgpr_write_b32 a255, 0"
               :
               :
               : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15",
                 "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31",
                 "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47",
                 "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63",
                 "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79",
                 "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95",
                 "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111",
                 "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127",
                 "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143",
                 "a144", "a145", "a146", "a147", "a148", "a149", "a150", "a151", "a152", "a153", "a154", "a155", "a156", "a157", "a158", "a159",
                 "a160", "a161", "a162", "a163", "a164", "a165", "a166", "a167", "a168", "a169", "a170", "a171", "a172", "a173", "a174", "a175",
                 "a176", "a177", "a178", "a179", "a180", "a181", "a182", "a183", "a184", "a185", "a186", "a187", "a188", "a189", "a190", "a191",
                 "a192", "a193", "a194", "a195", "a196", "a197", "a198", "a199", "a200", "a201", "a202", "a203", "a204", "a205", "a206", "a207",
                 "a208", "a209", "a210", "a211", "a212", "a213", "a214", "a215", "a216", "a217", "a218", "a219", "a220", "a221", "a222", "a223",
                 "a224", "a225", "a226", "a227", "a228", "a229", "a230", "a231", "a232", "a233", "a234", "a235", "a236", "a237", "a238", "a239",
                 "a240", "a241", "a242", "a243", "a244", "a245", "a246", "a247", "a248", "a249", "a250", "a251", "a252", "a253", "a254", "a255");
}

// compile-time unrolling: f(std::integral_constant<int, I>) for I in [B, E)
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

__device__ __forceinline__ float wave_max_g(float x) {  // over the 4 lane groups, the 3 exchanges together
  const float a = __shfl_xor(x, 16), b = __shfl_xor(x, 32), c = __shfl_xor(x, 48);
  return fmaxf(fmaxf(x, a), fmaxf(b, c));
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

// per-lane LDS offsets in four registers; make_lds expands them into the loop-invariant offsets of each access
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

__device__ __forceinline__ void pv_tile(const uint64_t (&P)[2], const uint8_t* vb, const Off& o) {
  pre_pv_fence();
  unroll<0, 32>([&](auto I) {
    constexpr int db = decltype(I)::value;
    uint64_t a = *(const uint64_t*)(vb + (o.vld ^ ((db & 3) << 5)) + 512 * db);
    mfma_pin<db>(a, P[0]);
    mfma_pin<32 + db>(a, P[1]);
  });
}

__device__ __forceinline__ uint64_t pack_p(const float (&p)[2][4]) {
  int lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][0], p[0][1], 0, false);
  lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0][2], p[0][3], lo, true);
  int hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][0], p[1][1], 0, false);
  hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[1][2], p[1][3], hi, true);
  return (uint64_t)(uint32_t)lo | ((uint64_t)(uint32_t)hi << 32);
}

// the loop-invariant LDS lane offsets (each access adds only an immediate: the buffer and the step)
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
  // opaque: computed once, never rematerialized in the loop
  asm volatile("" : "+v"(L.kld[0]), "+v"(L.kld[1]), "+v"(L.kld[2]), "+v"(L.kld[3]), "+v"(L.kld[4]), "+v"(L.kld[5]),
               "+v"(L.kld[6]), "+v"(L.kld[7]), "+v"(L.vld[0]), "+v"(L.vld[1]), "+v"(L.vld[2]), "+v"(L.vld[3]), "+v"(L.kst));
  asm volatile("" : "+v"(L.vst[0]), "+v"(L.vst[1]), "+v"(L.vst[2]), "+v"(L.vst[3]), "+v"(L.vst[4]), "+v"(L.vst[5]),
               "+v"(L.vst[6]), "+v"(L.vst[7]), "+v"(L.vst[8]), "+v"(L.vst[9]), "+v"(L.vst[10]), "+v"(L.vst[11]),
               "+v"(L.vst[12]), "+v"(L.vst[13]), "+v"(L.vst[14]), "+v"(L.vst[15]));
}

// One tile of the main loop with the buffers of parity PAR (i = j - f0 even: QK(j+1) reads kbuf 1, PV(j) vbuf 0,
// the stores go to kbuf 0 and vbuf 1; odd: the other way round): QK(j+1) into Sn (the other register set than
// S = S(j)) with the K(j+2) stores at steps 0-3 (each followed by the K(j+3) load into its registers), the V(j+1)
// stores at steps 4-11 (a part's transposes and its writes on alternate steps), the V(j+2) loads at 12-15 and
// P(j)'s exponentials two per step from step 8, then PV(j), the operand reads KD and VD groups ahead. The loads
// get a whole tile before their stores. The sched_barriers keep this placement: the work between two QK steps'
// MFMAs fits their issue shadow better spread than in blocks (iter-52: 86.1% against 85.0% on profile 18's 26
// shapes with the V parts on single steps and four exponentials on every other step).
template <int PAR>
__device__ __forceinline__ void fused2(const floatx4 (&S)[2][2], floatx4 (&Sn)[2][2], const uint64_t (&Q)[2][16],
                                       const float (&mref)[2], float (&lsum)[2], float qk_scale, uint8_t* smem, KV& r,
                                       const Lds& L, const uint8_t* kg, const uint8_t* vg, int v_s1) {
  constexpr int KR = (1 - PAR) * KBYTES, VR = (2 + PAR) * KBYTES, KW = PAR * KBYTES, VW = (3 - PAR) * KBYTES;
  float p[2][2][4];
  uint32_t vto[4];
  u32x4 ka[KD + 1];
#pragma unroll
  for (int g = 0; g < KD; ++g) ka[g] = *(const u32x4*)(smem + KR + (g >> 3) * 16 * HEAD + L.kld[g & 7]);
#pragma unroll
  for (int i = 0; i < 2; ++i) Sn[i][0] = Sn[i][1] = floatx4{0, 0, 0, 0};
  __builtin_amdgcn_sched_barrier(0);
  unroll<0, 16>([&](auto G) {
    constexpr int g = decltype(G)::value;
    constexpr int kb = g >> 3, kp = g & 7;
    if constexpr (g + KD < 16)
      ka[(g + KD) % (KD + 1)] = *(const u32x4*)(smem + KR + ((g + KD) >> 3) * 16 * HEAD + L.kld[(g + KD) & 7]);
    const u32x4 a = ka[g % (KD + 1)];
    uint64_t a0 = (uint64_t)a[0] | ((uint64_t)a[1] << 32);
    uint64_t a1 = (uint64_t)a[2] | ((uint64_t)a[3] << 32);
    Sn[0][kb] = mfma(a0, Q[0][2 * kp], Sn[0][kb]);
    Sn[1][kb] = mfma(a0, Q[1][2 * kp], Sn[1][kb]);
    Sn[0][kb] = mfma(a1, Q[0][2 * kp + 1], Sn[0][kb]);
    Sn[1][kb] = mfma(a1, Q[1][2 * kp + 1], Sn[1][kb]);
    if constexpr (g < 4) {
      *(u32x4*)(smem + KW + 128 * g + L.kst) = r.k[g];
      r.k[g] = *(const u32x4*)(kg + g * 128);
    }
    // V part k over two steps: its 4x4 byte transposes at step 4 + 2k, its LDS writes at 5 + 2k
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
    if constexpr (g >= 12) r.v[g - 12] = *(const u32x4*)(vg + (long)(g - 12) * v_s1);  // after the last V part
    if constexpr (g >= 8) {  // P(j)'s exponentials, two per step: (rb, kq, t pair) = ((g-8) >> 2, ((g-8) >> 1) & 1, (g-8) & 1)
      constexpr int pc = g - 8, rb = pc >> 2, kq = (pc >> 1) & 1, t0 = 2 * (pc & 1);
#pragma unroll
      for (int t = t0; t < t0 + 2; ++t) p[rb][kq][t] = __builtin_amdgcn_exp2f(fmaf(S[rb][kq][t], qk_scale, POFF - mref[rb]));
    }
    __builtin_amdgcn_sched_barrier(0);
  });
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
    mfma_pin<32 + db>(a, P[1]);
    __builtin_amdgcn_sched_barrier(0);
  });
}

// a new max of any row of a 16-row block (in the units the running max is kept in, so the check
// passes right after the rescale): the block's running max and sum move to it, and the accumulator's
// register classes holding a row with a new max
__device__ __forceinline__ void rescale_tile(const floatx4 (&S)[2][2], float (&mref)[2], float (&lsum)[2],
                                             float qk_scale) {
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
          // class t: the rows 4g + t (lanes with lane % 4 == t hold their scores); its alpha from the lane
          // of row 4g + t
          const uint64_t b = rb == 0 ? b0 : b1;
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
            if (cls & (1 << t))
              unroll<0, 8>([&](auto Q) {
                if (rb == 0) scale_cls<0, t, decltype(Q)::value>(at[t]); else scale_cls<1, t, decltype(Q)::value>(at[t]);
              });
          });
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

  zero_acc();  // the accumulator: a0-a255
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
  // tiles, pages and strides are non-negative and the block strides fit 32 bits (the host checks): unsigned
  // shifts and masks, a 32x32->64 multiply per address, both windows read and the page picked by a select
  const uint32_t ks0 = (uint32_t)k_s0, vs0 = (uint32_t)v_s0;
  const uint32_t kt = (uint32_t)(TILE * k_s1), vt = (uint32_t)(TILE * v_s1);
  auto page = [&](uint32_t p) -> uint32_t {
    const uint32_t idx = p - (uint32_t)wb;
    const uint32_t a = __builtin_amdgcn_readlane(bt_lo, idx & 63), b = __builtin_amdgcn_readlane(bt_hi, idx & 63);
    return idx < 64 ? a : b;
  };
  auto advance = [&](uint32_t p) {  // keep page p (and p + 1) inside the windows
    if (__builtin_expect(p - (uint32_t)wb >= 64, 0)) {
      wb += 64;
      bt_lo = bt_hi;
      bt_hi = wb + 64 + lane < n_pages ? bt_row[wb + 64 + lane] : 0;
    }
  };
  auto kpage = [&](uint32_t j) {
    const uint32_t blk = page(j / TPB);
    return khead + ((uint64_t)blk * ks0 + (j % TPB) * kt);
  };
  auto vpage = [&](uint32_t j) {
    const uint32_t blk = page(j / TPB);
    return vhead + ((uint64_t)blk * vs0 + (j % TPB) * vt);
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
    Lds L;
    make_lds(L, off);
    const long kgo = (long)(tid >> 3) * k_s1 + (tid & 7) * 16, vgo = (long)(4 * (tid & 7)) * v_s1 + (tid >> 3) * 16;
    floatx4 S2[2][2];
    int j = f0;
    for (; j + 1 < f1; j += 2) {
      rescale_tile(S, mref, lsum, qk_scale);
      advance(min(j + 2, last) / TPB);
      fused2<0>(S, S2, Q, mref, lsum, qk_scale, smem, r, L, kpage(min(j + 3, last)) + kgo,
                vpage(min(j + 2, last)) + vgo, v_s1);
      __syncthreads();
      rescale_tile(S2, mref, lsum, qk_scale);
      advance(min(j + 3, last) / TPB);
      fused2<1>(S2, S, Q, mref, lsum, qk_scale, smem, r, L, kpage(min(j + 4, last)) + kgo,
                vpage(min(j + 3, last)) + vgo, v_s1);
      __syncthreads();
    }
    if (j < f1) {
      rescale_tile(S, mref, lsum, qk_scale);
      advance(min(j + 2, last) / TPB);
      fused2<0>(S, S2, Q, mref, lsum, qk_scale, smem, r, L, kpage(min(j + 3, last)) + kgo,
                vpage(min(j + 2, last)) + vgo, v_s1);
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
    rescale_tile(S, mref, lsum, qk_scale);
    p_tile(S, mref, lsum, P, qk_scale);
    pv_tile(P, vbuf(0), off);
  }

  acc_fence();
  if (nsg > 1) {  // the unnormalized output, its running max and sum, and (segment 0) the rows' output offsets
    float* po = part + (long)(sidx * nseg + seg) * PSTRIDE;
    unroll<0, 2>([&](auto R) {
      constexpr int rb = decltype(R)::value;
      const int row = 32 * w + 16 * rb + l16;
      const float L = wave_sum_g(lsum[rb]);
      unroll<0, 32>([&](auto I) {  // register t: row 32w + 16rb + 4g + t, dim 16db + l16
        constexpr int db = decltype(I)::value;
        const floatx4 o = get_pin<32 * rb + db>() * v_scale;
#pragma unroll
        for (int t = 0; t < 4; ++t) po[(32 * w + 16 * rb + 4 * g + t) * HEAD + 16 * db + l16] = o[t];
      });
      if (g == 0) {
        po[128 * HEAD + row] = mref[rb];
        po[128 * HEAD + 128 + row] = L;
        if (seg == 0) {
          const int tok = qb_local * BQ + 4 * w + 2 * rb + (l16 >> 3);
          part_rows[sidx * 128 + row] =
              tok < q_len ? (q_start + tok) * o_s0 + (kv_head * QPK + (l16 & 7)) * o_s1 : -1;
        }
      }
    });
    return;
  }
  unroll<0, 2>([&](auto R) {
    constexpr int rb = decltype(R)::value;
    const float f = v_scale / wave_sum_g(lsum[rb]);  // row l16's factor
    float ft[4];
    uint16_t* op[4];
    bool ok[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {  // register t holds row r = 4g + t: token 4w + 2rb + r/8, head r%8
      const int r = 4 * g + t;
      ft[t] = __shfl(f, r);
      const int tok = qb_local * BQ + 4 * w + 2 * rb + (r >> 3);
      ok[t] = tok < q_len;
      op[t] = out + (long)(q_start + tok) * o_s0 + (long)(kv_head * QPK + (r & 7)) * o_s1 + l16;
    }
    unroll<0, 32>([&](auto I) {
      constexpr int db = decltype(I)::value;
      const floatx4 o = get_pin<32 * rb + db>();
#pragma unroll
      for (int t = 0; t < 4; ++t)
        if (ok[t]) op[t][16 * db] = f2bf(o[t] * ft[t]);
    });
  });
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
    AITER_CHECK(k_cache.stride(0) < (int64_t(1) << 32) && v_cache.stride(0) < (int64_t(1) << 32),
                "unified_attention_long_prefill_gfx942: KV block strides under 2^32 only");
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
