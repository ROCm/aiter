// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// The device code of gemm_a8w8_blockscale_verify_gfx942.cu for MT row tiles of 32 (2 to 6, M up to 32 MT): no
// include guard, the .cu includes it once per MT, each inside its own namespace with MT defined.
//
// gfx942 FP8 blockscale GEMM for the speculative-decode verify batches: C[M, N] = (X * xs) @ (W * ws)^T with
// M <= 32 MT, X FP8 E4M3FNUZ [M, K] contiguous, W FP8 [N, K] with row stride ldw (vLLM's padded rows), xs FP32
// [M, K/128] with row stride xs_sm (K blocks contiguous), ws FP32 [N/128, K/128], C BF16.
//
// A workgroup holds one 128-row block of W (one ws block: one weight scale per K block) and every row of X, so
// every weight byte is read once per call. Wave w owns W rows 32w..32w+31 of the block (W is the MFMA A operand)
// and all MT row tiles of X as the B operand, read from LDS: v_mfma_f32_32x32x16_fp8 then leaves one X row per
// lane, so the blockscale fold of a K block is one FMA per accumulator value with one scale per lane and tile.
// The K order inside a 128-K block is permuted the same way for both operands: lane half h holds bytes
// 64h..64h+63 of its row, k-step s its bytes 8s..8s+7.
//
// The K loop's global loads are inline asm into fixed AGPRs, so the compiler neither waits for them nor copies
// them: W three K blocks ahead (a ring of 4 x 16 AGPRs), X and xs two ahead (2 x (4 MT + MT) AGPRs). Each use
// sits behind an explicit s_waitcnt vmcnt(n) counted from the fixed issue order; the MFMAs that read W are asm
// too, the accumulators and partials stay compiler VGPRs (the module builds with -amdgpu-spill-vgpr-to-agpr=0).
// One barrier per K block, after the next-to-last tile: the X store of K block k+1 goes before it, tile 0's B
// operands of k+1 are read after it, behind the last tile.
//
// Work split: stream-K (kb_per_split 0) over gridDim.x workgroups, a tile shared by several workgroups summed in
// K order by the last to finish it (cnt, reset by it); or split-K (gridDim.y > 1), each split writing its FP32
// partial tile to part[split][M][N] and reduce_kernel summing the splits in their order. Both are deterministic.
typedef float floatx16 __attribute__((ext_vector_type(16)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef float floatx2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint64_t u64x2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));

#ifndef WM
#define WM 1  // waves along M: 4 WM waves, each with MT / WM row tiles of all 32 rows of W it owns
#endif

#define TW (MT / WM)  // row tiles per wave (a macro: the AGPR claim below is chosen by #if)
static_assert(MT % WM == 0, "MT must be a multiple of WM");
constexpr int NT = 256 * WM;
constexpr uint32_t RSRC3 = 0x00020000;
constexpr int U = 4;  // the W ring (three K blocks ahead) and the unroll of the K loop
// fixed AGPRs: W slot s at 16 s; X slot x, chunk i at 64 + 4 TW x + 4 i; xs slot x, tile t at 64 + 8 TW + TW x + t;
// B operands (X from LDS) of tile parity q at 64 + 10 TW + 16 q; the partial P of tile parity q at 96 + 10 TW + 16 q
constexpr int AW(int s) { return 16 * s; }
constexpr int AX(int x, int i) { return 64 + 4 * TW * x + 4 * i; }
constexpr int AB(int q) { return 64 + 10 * TW + 16 * q; }
constexpr int AP(int q) { return 96 + 10 * TW + 16 * q; }
constexpr int AXG = 96 + 10 * TW;  // the X scales of a group of U K blocks, one row per thread (4 AGPRs)
constexpr int AWS = AXG + 4;       // the prologue's weight scale of K block kb0 + tid
constexpr int NAGPR = 128 + 10 * TW;
static_assert(NAGPR <= 188, "the claimed AGPRs");
// a wave's tiles: X store and barrier after tile BT
constexpr int BT = TW - 2;
constexpr int ST = BT;
// loads per K block and thread: on the first K block of a group of U the next group's X scales (1), X (TW), W (4);
// two per slot, two slots per tile
constexpr int NGU(int u) { return TW + 4 + (u == 0 ? 1 : 0); }
constexpr int XBUF = MT * 32 * 8 * 16;  // bytes per LDS buffer of X
static_assert(TW >= 2, "the barrier placement needs two row tiles per wave");

#if defined(__gfx942__)
__device__ __forceinline__ uint32_t bf16x2(float a, float b) {
  uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
  ua += 0x7fffu + ((ua >> 16) & 1u);
  ub += 0x7fffu + ((ub >> 16) & 1u);
  return (ua >> 16) | (ub & 0xffff0000u);
}

__device__ __forceinline__ i32x4 make_rsrc(const void* p, uint32_t num_records) {
  const uint64_t a = (uint64_t)p;
  return i32x4{(int)__builtin_amdgcn_readfirstlane((uint32_t)a), (int)__builtin_amdgcn_readfirstlane((uint32_t)(a >> 32)),
               (int)__builtin_amdgcn_readfirstlane(num_records), (int)RSRC3};
}

template <int A>
__device__ __forceinline__ void ld4(const i32x4& r, int voff) {
  asm volatile("buffer_load_dwordx4 a[%c[lo]:%c[hi]], %0, %1, 0 offen" ::"v"(voff), "s"(r), [lo] "n"(A),
               [hi] "n"(A + 3));
}
template <int A>
__device__ __forceinline__ void ld1(const i32x4& r, int voff) {
  asm volatile("buffer_load_dword a%c[lo], %0, %1, 0 offen" ::"v"(voff), "s"(r), [lo] "n"(A));
}
template <int A>
__device__ __forceinline__ void st4(uint32_t lds, int off) {
  asm volatile("ds_write_b128 %0, a[%c[lo]:%c[hi]] offset:%c[o]" ::"v"(lds), [lo] "n"(A), [hi] "n"(A + 3), [o] "n"(off));
}
template <int A>
__device__ __forceinline__ float rd_a(void) {
  float v;
  asm volatile("v_accvgpr_read_b32 %0, a%c[lo]" : "=v"(v) : [lo] "n"(A));
  return v;
}
template <int N>
__device__ __forceinline__ void vm_wait() {
  asm volatile("s_waitcnt vmcnt(%c[n])" ::[n] "n"(N) : "memory");
}

// B operands of a tile (4 x 16 bytes per lane) from LDS into AB(Q): per-lane chunk addresses, immediate offset
template <int Q, int OFF>
__device__ __forceinline__ void read_b(const uint32_t* ba) {
  asm volatile(
      "ds_read_b128 a[%c[a0]:%c[a0e]], %0 offset:%c[o]\n\t"
      "ds_read_b128 a[%c[a1]:%c[a1e]], %1 offset:%c[o]\n\t"
      "ds_read_b128 a[%c[a2]:%c[a2e]], %2 offset:%c[o]\n\t"
      "ds_read_b128 a[%c[a3]:%c[a3e]], %3 offset:%c[o]" ::"v"(ba[0]),
      "v"(ba[1]), "v"(ba[2]), "v"(ba[3]), [a0] "n"(AB(Q)), [a0e] "n"(AB(Q) + 3), [a1] "n"(AB(Q) + 4),
      [a1e] "n"(AB(Q) + 7), [a2] "n"(AB(Q) + 8), [a2e] "n"(AB(Q) + 11), [a3] "n"(AB(Q) + 12), [a3e] "n"(AB(Q) + 15),
      [o] "n"(OFF));
}

// MFMAs of k-steps S0..S1-1 of a tile: P (+)= W(slot) . B(q), P in VGPRs; the first (S0 = 0) starts from 0
template <int SLOT, int Q, int S0, int S1>
__device__ __forceinline__ void mfmas(floatx16& p) {
#pragma unroll
  for (int s = S0; s < S1; ++s) {
    if (s == 0)
      asm volatile("v_mfma_f32_32x32x16_fp8_fp8 %[p], a[%c[lo]:%c[hi]], a[%c[blo]:%c[bhi]], 0"
                   : [p] "=v"(p)
                   : [lo] "n"(AW(SLOT) + 2 * s), [hi] "n"(AW(SLOT) + 2 * s + 1), [blo] "n"(AB(Q) + 2 * s),
                     [bhi] "n"(AB(Q) + 2 * s + 1));
    else
      asm volatile("v_mfma_f32_32x32x16_fp8_fp8 %[p], a[%c[lo]:%c[hi]], a[%c[blo]:%c[bhi]], %[p]"
                   : [p] "+v"(p)
                   : [lo] "n"(AW(SLOT) + 2 * s), [hi] "n"(AW(SLOT) + 2 * s + 1), [blo] "n"(AB(Q) + 2 * s),
                     [bhi] "n"(AB(Q) + 2 * s + 1));
  }
}

// one quarter of a fold: c[4 PART + i] += P[4 PART + i] * sc, four v_fmac_f32 (P written by an asm MFMA at least
// two MFMAs earlier: past its VALU-read hazard). Not v_pk_fma_f32: on gfx942 each packed FP32 op takes ~5 cycles of
// the MFMA pipe (probes/mfma_valu.py), while v_fmac_f32 between MFMAs is nearly free
template <int PART>
__device__ __forceinline__ void fold_part(floatx2* c, const floatx16& p, floatx2 sc) {
  asm volatile(
      "v_fmac_f32 %[c0], %[p0], %[sc]\n\tv_fmac_f32 %[c1], %[p1], %[sc]\n\t"
      "v_fmac_f32 %[c2], %[p2], %[sc]\n\tv_fmac_f32 %[c3], %[p3], %[sc]"
      : [c0] "+v"(c[2 * PART][0]), [c1] "+v"(c[2 * PART][1]), [c2] "+v"(c[2 * PART + 1][0]),
        [c3] "+v"(c[2 * PART + 1][1])
      : [p0] "v"(p[4 * PART]), [p1] "v"(p[4 * PART + 1]), [p2] "v"(p[4 * PART + 2]), [p3] "v"(p[4 * PART + 3]),
        [sc] "v"(sc[0]));
}
// half of a tile's B reads: chunks 2 PART, 2 PART + 1
template <int Q, int OFF, int PART>
__device__ __forceinline__ void read_b_part(const uint32_t* ba) {
  asm volatile(
      "ds_read_b128 a[%c[a0]:%c[a0e]], %0 offset:%c[o]\n\t"
      "ds_read_b128 a[%c[a1]:%c[a1e]], %1 offset:%c[o]" ::"v"(ba[2 * PART]),
      "v"(ba[2 * PART + 1]), [a0] "n"(AB(Q) + 8 * PART), [a0e] "n"(AB(Q) + 8 * PART + 3),
      [a1] "n"(AB(Q) + 8 * PART + 4), [a1e] "n"(AB(Q) + 8 * PART + 7), [o] "n"(OFF));
}


template <int A>
__device__ __forceinline__ void zero_a(int q, std::integral_constant<int, A>) {
  // q is a compile-time loop index after unrolling; one write per register of the block at A
#define ZA_(i) \
  if (q == i) asm volatile("v_accvgpr_write_b32 a%c[r], 0" ::[r] "n"(A + i));
  ZA_(0) ZA_(1) ZA_(2) ZA_(3) ZA_(4) ZA_(5) ZA_(6) ZA_(7) ZA_(8) ZA_(9) ZA_(10) ZA_(11) ZA_(12) ZA_(13) ZA_(14) ZA_(15)
#undef ZA_
}

// VALU reads of an asm MFMA's result: the hazard recognizer does not see inside inline asm (18 wait states)
__device__ __forceinline__ void mfma_fence() { asm volatile("s_nop 7\n\ts_nop 7\n\ts_nop 3" ::: "memory"); }

#endif  // __gfx942__
__global__ __launch_bounds__(NT, 1) void gemm_kernel(
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ W, const float* __restrict__ xs,
    const float* __restrict__ ws, uint16_t* __restrict__ out, float* __restrict__ part, int M, int N, int K, int ldw,
    int xs_sm, int xs_sk, int xs_bytes, int kb_per_split, int* __restrict__ cnt) {
#if defined(__gfx942__)
  __shared__ u32x4 xl[2][MT * 32 * 8];
  __shared__ float wsl[256];  // this split's weight scales (K blocks kb0..kb1-1)
  __shared__ float xsl[2][4][NT];  // the X scales of a group of U K blocks, [group parity][K block][row]
  __shared__ int arrived;          // stream-K: the tile's contributors that had arrived before this one
  // the fixed AGPRs: claimed here (the clobbers make the kernel allocate exactly NAGPR of them)
#if TW == 2
  static_assert(NAGPR == 148, "AGPR claim");
      asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a147, 0" ::: "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127", "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143", "a144", "a145", "a146", "a147");
#elif TW == 3
  static_assert(NAGPR == 158, "AGPR claim");
      asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a157, 0" ::: "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127", "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143", "a144", "a145", "a146", "a147", "a148", "a149", "a150", "a151", "a152", "a153", "a154", "a155", "a156", "a157");
#elif TW == 4
  static_assert(NAGPR == 168, "AGPR claim");
      asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a167, 0" ::: "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127", "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143", "a144", "a145", "a146", "a147", "a148", "a149", "a150", "a151", "a152", "a153", "a154", "a155", "a156", "a157", "a158", "a159", "a160", "a161", "a162", "a163", "a164", "a165", "a166", "a167");
#elif TW == 5
  static_assert(NAGPR == 178, "AGPR claim");
      asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a177, 0" ::: "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127", "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143", "a144", "a145", "a146", "a147", "a148", "a149", "a150", "a151", "a152", "a153", "a154", "a155", "a156", "a157", "a158", "a159", "a160", "a161", "a162", "a163", "a164", "a165", "a166", "a167", "a168", "a169", "a170", "a171", "a172", "a173", "a174", "a175", "a176", "a177");
#elif TW == 6
  static_assert(NAGPR == 188, "AGPR claim");
      asm volatile("v_accvgpr_write_b32 a0, 0\n\tv_accvgpr_write_b32 a187, 0" ::: "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8", "a9", "a10", "a11", "a12", "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20", "a21", "a22", "a23", "a24", "a25", "a26", "a27", "a28", "a29", "a30", "a31", "a32", "a33", "a34", "a35", "a36", "a37", "a38", "a39", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47", "a48", "a49", "a50", "a51", "a52", "a53", "a54", "a55", "a56", "a57", "a58", "a59", "a60", "a61", "a62", "a63", "a64", "a65", "a66", "a67", "a68", "a69", "a70", "a71", "a72", "a73", "a74", "a75", "a76", "a77", "a78", "a79", "a80", "a81", "a82", "a83", "a84", "a85", "a86", "a87", "a88", "a89", "a90", "a91", "a92", "a93", "a94", "a95", "a96", "a97", "a98", "a99", "a100", "a101", "a102", "a103", "a104", "a105", "a106", "a107", "a108", "a109", "a110", "a111", "a112", "a113", "a114", "a115", "a116", "a117", "a118", "a119", "a120", "a121", "a122", "a123", "a124", "a125", "a126", "a127", "a128", "a129", "a130", "a131", "a132", "a133", "a134", "a135", "a136", "a137", "a138", "a139", "a140", "a141", "a142", "a143", "a144", "a145", "a146", "a147", "a148", "a149", "a150", "a151", "a152", "a153", "a154", "a155", "a156", "a157", "a158", "a159", "a160", "a161", "a162", "a163", "a164", "a165", "a166", "a167", "a168", "a169", "a170", "a171", "a172", "a173", "a174", "a175", "a176", "a177", "a178", "a179", "a180", "a181", "a182", "a183", "a184", "a185", "a186", "a187");
#else
#error "TW out of range"
#endif
  const int KB = K >> 7;
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, h = lane >> 5, l32 = lane & 31;
  const int wn = wave & 3, wm = wave >> 2, m0 = wm * TW * 32;  // this wave's W rows 32 wn.., X rows m0..
  // The workgroup's units, (tile, K block) pairs numbered tile-major. Stream-K (kb_per_split 0): workgroup g of G
  // takes units [g T / G, (g + 1) T / G) of all T, as segments of consecutive K blocks of one tile; a tile shared by
  // several workgroups is summed by the last to finish it (cnt). Otherwise tile blockIdx.x, split blockIdx.y.
  const bool sk = kb_per_split == 0;
  const int total = (N >> 7) * KB;
  const int u_beg = sk ? (int)((long)blockIdx.x * total / gridDim.x) : blockIdx.x * KB + blockIdx.y * kb_per_split;
  const int u_end = sk ? (int)((long)(blockIdx.x + 1) * total / gridDim.x)
                       : blockIdx.x * KB + min(KB, (blockIdx.y + 1) * kb_per_split);
  const int wvo = (wn * 32 + l32) * ldw + h * 64;  // this lane's W bytes in the block, before the K offset
  // X loader: thread tid copies chunk c = tid & 7 of rows tid/8 + (NT/8) i into LDS row r, chunk c ^ (r & 7)
  const int xc = tid & 7, xr0 = tid >> 3;
  const int xvo = xr0 * K + xc * 16;
  // a segment's first loads: ws(kb0 + tid), xs(kb0..kb0+3), W(kb0), X(kb0), W(kb0+1), X(kb0+1), W(kb0+2). Issued by
  // the previous segment before its epilogue, so their latency overlaps it
  auto prologue_loads = [&](int tile_, int kb0_, int kb1_) {
    const i32x4 xr_ = make_rsrc(X, M * K);
    const i32x4 sr_ = make_rsrc(xs, xs_bytes);
    const i32x4 wr_ = make_rsrc(W + (size_t)tile_ * 128 * ldw, 128 * ldw);
    const i32x4 wsr = make_rsrc(ws + (size_t)tile_ * KB + kb0_, (kb1_ - kb0_) * 4);
    asm volatile("buffer_load_dword a%c[a], %0, %1, 0 offen" ::"v"(tid * 4), "s"(wsr), [a] "n"(AWS));
    ld4<AXG>(sr_, (tid * xs_sm + kb0_) * 4);
    auto lw = [&](auto slot_c, int kb) {
      constexpr int S = decltype(slot_c)::value;
      const int o = wvo + kb * 128;
      ld4<AW(S) + 0>(wr_, o);
      ld4<AW(S) + 4>(wr_, o + 16);
      ld4<AW(S) + 8>(wr_, o + 32);
      ld4<AW(S) + 12>(wr_, o + 48);
    };
    auto lx = [&](auto slot_c, int kb) {
      constexpr int XS = decltype(slot_c)::value;
#define LDX_(i) \
  if constexpr (i < TW) ld4<AX(XS, i)>(xr_, xvo + (i) * (NT / 8) * K + kb * 128);
      LDX_(0) LDX_(1) LDX_(2) LDX_(3) LDX_(4) LDX_(5)
#undef LDX_
    };
    lw(std::integral_constant<int, 0>{}, kb0_);
    lx(std::integral_constant<int, 0>{}, kb0_);
    lw(std::integral_constant<int, 1>{}, min(kb0_ + 1, kb1_ - 1));
    lx(std::integral_constant<int, 1>{}, min(kb0_ + 1, kb1_ - 1));
    lw(std::integral_constant<int, 2>{}, min(kb0_ + 2, kb1_ - 1));
  };
  bool prefetched = false;
  for (int useg = u_beg; useg < u_end;) {
  const int tile = useg / KB, split = blockIdx.y;
  const int kb0 = useg - tile * KB;
  const int kb1 = min(KB, kb0 + (u_end - useg));
  useg += kb1 - kb0;
  __syncthreads();  // the previous segment is done with LDS

  const i32x4 xr = make_rsrc(X, M * K);
  const i32x4 sr = make_rsrc(xs, xs_bytes);
  const i32x4 wr = make_rsrc(W + (size_t)tile * 128 * ldw, 128 * ldw);
  const uint32_t xst_lds = (uint32_t)(uintptr_t)&xl[0][xr0 * 8 + (xc ^ (xr0 & 7))];

  // the X scales of K blocks kb..kb+3 of row tid (row-major xs: 16 contiguous bytes); rows past M are never stored
  auto load_xsg = [&](int kb) { ld4<AXG>(sr, (tid * xs_sm + kb) * 4); };
  // load number GI of K block u's group (the next group's X scales on u = 0, X tiles, W chunks) for X slot XS, W slot
  // WS
  auto load_g = [&](auto gi_c, auto u_c, auto xs_c, auto ws_c, int kx, int kw, int kg) {
    constexpr int U0 = decltype(u_c)::value == 0 ? 1 : 0;
    constexpr int GI = decltype(gi_c)::value - U0, XS = decltype(xs_c)::value, WS = decltype(ws_c)::value;
    if constexpr (GI < 0) {
      load_xsg(kg);
    } else if constexpr (GI < TW) {
      ld4<AX(XS, GI)>(xr, xvo + GI * (NT / 8) * K + kx * 128);
    } else if constexpr (GI < TW + 4) {
      ld4<AW(WS) + 4 * (GI - TW)>(wr, wvo + kw * 128 + 16 * (GI - TW));
    }
  };
  // the group's X scales from their AGPRs into LDS buffer gb
  auto store_xsg = [&](int gb) {
    const uint32_t a = (uint32_t)(uintptr_t)&xsl[gb][0][tid];
    asm volatile(
        "ds_write_b32 %0, a%c[a0]\n\tds_write_b32 %0, a%c[a1] offset:%c[o1]\n\t"
        "ds_write_b32 %0, a%c[a2] offset:%c[o2]\n\tds_write_b32 %0, a%c[a3] offset:%c[o3]" ::"v"(a),
        [a0] "n"(AXG), [a1] "n"(AXG + 1), [a2] "n"(AXG + 2), [a3] "n"(AXG + 3), [o1] "n"(NT * 4), [o2] "n"(NT * 8),
        [o3] "n"(NT * 12));
  };
  auto store_x = [&](auto slot_c, auto buf_c) {
    constexpr int XS = decltype(slot_c)::value;
    constexpr int B = decltype(buf_c)::value;
#define STX_(i) \
  if constexpr (i < TW) st4<AX(XS, i)>(xst_lds, (i) * 4096 * WM + B * XBUF);
    STX_(0) STX_(1) STX_(2) STX_(3) STX_(4) STX_(5)
#undef STX_
  };
  // a K block's scales xs * ws per tile from LDS (group buffer gb, K block uu of the group); 0 for the K blocks past
  // kb1 (a select: the X scales read there may be anything)
  auto read_sc = [&](float* sc, int gb, int uu, float wsv, bool valid) {
#pragma unroll
    for (int t = 0; t < TW; ++t) {
      const float v = xsl[gb][uu][m0 + t * 32 + l32] * wsv;
      sc[t] = valid ? v : 0.f;
    }
  };
  // B operands: lane l32 + 32 h reads row m0 + 32 t + l32, logical chunks 4h + j at physical chunk
  // (4h + j) ^ (l32 & 7)
  uint32_t ba[4];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj)
    ba[jj] = (uint32_t)(uintptr_t)&xl[0][(m0 + l32) * 8 + ((4 * h + jj) ^ (l32 & 7))];
  constexpr int VMN = 8 + TW;  // prologue: loads issued after X(j): W(j+1), X(j+1), W(j+2)
  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  using I2 = std::integral_constant<int, 2>;
  using I3 = std::integral_constant<int, 3>;

  floatx2 acc[TW][8];  // value pairs (2 i, 2 i + 1) of the MFMA's 16 accumulator values per tile
#pragma unroll
  for (int t = 0; t < TW; ++t)
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[t][r] = floatx2{0.f, 0.f};
  floatx16 P[2];  // the partials of the running tile and the previous one (tile parity)

  // issue order: the prologue loads; then per K block k: (on the first of a group: the next group's X scales),
  // X(k+2), W(k+3). The weight scales go through an AGPR too: a compiler load would wait on vmcnt(0) and serialize
  // its latency with the first K blocks'
  if (!prefetched) prologue_loads(tile, kb0, kb1);
  vm_wait<VMN>();  // (with a prefetch, the previous epilogue's stores may be counted too: over-waits, never under)
  store_x(I0{}, I0{});
  store_xsg(0);
  if (tid < 256) asm volatile("ds_write_b32 %0, a%c[a]" ::"v"((uint32_t)(uintptr_t)&wsl[tid]), [a] "n"(AWS));
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  float sc[TW], scn[TW];  // this K block's and the next one's scales, xs * ws per tile
  read_sc(sc, 0, 0, wsl[0], true);
  int gp = 0;  // the running group's LDS buffer of X scales

  // tile t's MFMAs run while the previous tile's partial (the other P set) is folded into its accumulator and
  // tile t+1's B operands are read from LDS; the last tile of a K block is folded during the first tile of the
  // next one. A tile's P set and B registers are its parity in the running tile count; K block u of a group of
  // U uses LDS buffer u & 1.
  float scp = 0.f;  // the scale of the partial waiting in P (none yet: zero)
#pragma unroll
  for (int q = 0; q < 16; ++q) P[1][q] = 0.f;
  read_b<0, 0>(ba);
  for (int kb = kb0; kb < kb1; kb += U) {
    auto kblock = [&](auto u_c) {
      constexpr int u = decltype(u_c)::value;
      constexpr int buf = u & 1;
      const int k = kb + u;
      if (k >= kb1) return;  // the segment's tail (uniform)
      const int kx = min(k + 2, kb1 - 1), kw = min(k + 3, kb1 - 1);
      using XSc = std::integral_constant<int, u & 1>;
      using WSc = std::integral_constant<int, (u + 3) % U>;
      auto vmem_slot = [&](auto sidx_c) {  // loads 2 sidx, 2 sidx + 1 of this K block's group
        constexpr int G0 = 2 * decltype(sidx_c)::value;
        load_g(std::integral_constant<int, G0>{}, u_c, XSc{}, WSc{}, kx, kw, kb + U);
        load_g(std::integral_constant<int, G0 + 1>{}, u_c, XSc{}, WSc{}, kx, kw, kb + U);
      };
      // at tile ST of K block k: after X(k+1) came W(k+2) and the loads of K block k so far
      constexpr int VML = 4 + (NGU(u) < 4 * (ST + 1) ? NGU(u) : 4 * (ST + 1));
      auto tile_step = [&](auto t_c) {
        constexpr int t = decltype(t_c)::value;
        constexpr int pc = (u * TW + t) & 1, pp = pc ^ 1;
        constexpr int boff = t + 1 < TW ? (t + 1) * 4096 + buf * XBUF : (buf ^ 1) * XBUF;
        floatx2* fa = t == 0 ? acc[TW - 1] : acc[t - 1];
        const float fs1 = t == 0 ? scp : sc[t > 0 ? t - 1 : 0];
        const floatx2 fs = {fs1, fs1};
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");  // this tile's B operands
        __builtin_amdgcn_sched_barrier(0);
        // one group of other work between consecutive MFMAs keeps the MFMA pipe busy (one wave per SIMD
        // issues in order): the previous partial's fold in four parts, the next tile's B reads, two loads x 2
        mfmas<u, pc, 0, 2>(P[pc]);
        read_b_part<pp, boff, 0>(ba);
        mfmas<u, pc, 2, 3>(P[pc]);
        read_b_part<pp, boff, 1>(ba);
        fold_part<0>(fa, P[pp], fs);
        mfmas<u, pc, 3, 4>(P[pc]);
        fold_part<1>(fa, P[pp], fs);
        mfmas<u, pc, 4, 5>(P[pc]);
        fold_part<2>(fa, P[pp], fs);
        mfmas<u, pc, 5, 6>(P[pc]);
        fold_part<3>(fa, P[pp], fs);
        mfmas<u, pc, 6, 7>(P[pc]);
        vmem_slot(std::integral_constant<int, 2 * t>{});
        vmem_slot(std::integral_constant<int, 2 * t + 1>{});
        mfmas<u, pc, 7, 8>(P[pc]);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (t == ST) {
          vm_wait<VML>();  // X(k+1), and W(k+1) and the group's X scales before them
          store_x(std::integral_constant<int, (u + 1) & 1>{}, std::integral_constant<int, buf ^ 1>{});
          // the next group's X scales (loaded on u = 0), read from the barrier of u = 2 on
          if constexpr (u == 2) store_xsg(gp ^ 1);
          // the next K block's weight scale, from LDS (a compiler global load here would wait on vmcnt(0));
          // 0 past the end: the loop runs whole groups of U K blocks, the ones past kb1 recompute the last K
          // block's data at scale 0 (single exit, no tail paths)
          read_sc(scn, u == U - 1 ? gp ^ 1 : gp, (u + 1) % U, wsl[min(k + 1, kb1 - 1) - kb0], k + 1 < kb1);
          asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
      };
      tile_step(I0{});
      tile_step(I1{});
      if constexpr (TW > 2) tile_step(I2{});
      if constexpr (TW > 3) tile_step(I3{});
      if constexpr (TW > 4) tile_step(std::integral_constant<int, 4>{});
      if constexpr (TW > 5) tile_step(std::integral_constant<int, 5>{});
      scp = sc[TW - 1];
#pragma unroll
      for (int t = 0; t < TW; ++t) sc[t] = scn[t];
    };
    kblock(I0{});
    kblock(I1{});
    kblock(I2{});
    kblock(I3{});
    gp ^= 1;
  }
  vm_wait<0>();
  mfma_fence();
  prefetched = useg < u_end;
  if (prefetched) {
    const int tn = useg / KB, kn0 = useg - tn * KB;
    prologue_loads(tn, kn0, min(KB, kn0 + (u_end - useg)));
  }
  {  // the last tile's partial: parity 1 for an even TW, else that of the last K block
    const floatx2 fs = {scp, scp};
    if (TW % 2 == 0 || ((kb1 - 1 - kb0) & 1)) {
      fold_part<0>(acc[TW - 1], P[1], fs);
      fold_part<1>(acc[TW - 1], P[1], fs);
      fold_part<2>(acc[TW - 1], P[1], fs);
      fold_part<3>(acc[TW - 1], P[1], fs);
    } else {
      fold_part<0>(acc[TW - 1], P[0], fs);
      fold_part<1>(acc[TW - 1], P[0], fs);
      fold_part<2>(acc[TW - 1], P[0], fs);
      fold_part<3>(acc[TW - 1], P[0], fs);
    }
  }

  // epilogue: lane holds row m = m0 + 32 t + l32 and columns n0 + 8 g + (0..3), g = 0..3. Its thread indices are
  // opaque copies made here: hoisted above the K loop, the epilogue's address math would push the VGPRs past 256
  // and the compiler would park values in the AGPRs the loop's asm loads write
  {
  int tid;
  asm volatile("v_mov_b32 %0, %1" : "=v"(tid) : "v"(threadIdx.x));
  const int wave = tid >> 6, lane = tid & 63, h = lane >> 5, l32 = lane & 31;
  const int wn = wave & 3, wm = wave >> 2, m0 = wm * TW * 32;
  const int n0 = tile * 128 + wn * 32 + 4 * h;
  if (sk && !(kb0 == 0 && kb1 == KB)) {
    // a shared tile: this segment's FP32 partial to slot (g, first segment of g or not), coalesced in the MFMA
    // layout; the tile's contributors are workgroups gf..gl in K order
    const int g = blockIdx.x, G = gridDim.x;
    const int slot = tile * KB + kb0 == u_beg ? 0 : 1;
    const int gf = (int)(((long)tile * KB * G + G - 1) / total);
    const int gl = (int)((((long)tile + 1) * KB * G - 1) / total);
    constexpr int SLOT = TW * 16 * NT;  // floats
    // partials cross XCDs: stores and loads with sc1 (coherent at agent scope, past the XCD's L2), so no L2
    // writeback or invalidate (buffer_wbl2 / buffer_inv, which __threadfence emits, cost ~100 us per call here)
    float* pw = part + (size_t)(g * 2 + slot) * SLOT + tid * 4;
#pragma unroll
    for (int t = 0; t < TW; ++t)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const floatx4 v = {acc[t][2 * q][0], acc[t][2 * q][1], acc[t][2 * q + 1][0], acc[t][2 * q + 1][1]};
        asm volatile("global_store_dwordx4 %0, %1, off sc1" ::"v"(pw + (t * 4 + q) * NT * 4), "v"(v) : "memory");
      }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0) arrived = atomicAdd(&cnt[tile], 1);
    __syncthreads();
    if (arrived != gl - gf) continue;  // another contributor is still running: it sums the tile
    if (tid == 0) atomicExch(&cnt[tile], 0);
    // the last: sum the contributors' partials in K order (the same order and values whichever workgroup is last),
    // each contributor's loads all in flight before the adds. Two contributors: its own registers plus the other's
    // (a + b == b + a); more: every partial read back, its own too, into a zeroed accumulator
    const bool two = gl - gf == 1;
    if (!two) {
#pragma unroll
      for (int t = 0; t < TW; ++t)
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[t][q] = floatx2{0.f, 0.f};
    }
    for (int c = gf; c <= gl; ++c) {
      if (two && c == g) continue;
      const int cs = (long)c * total / G >= (long)tile * KB ? 0 : 1;
      const float* pc = part + (size_t)(c * 2 + cs) * SLOT + tid * 4;
      floatx4 v[TW][4];
#pragma unroll
      for (int t = 0; t < TW; ++t)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          asm volatile("global_load_dwordx4 %0, %1, off sc1" : "=v"(v[t][q]) : "v"(pc + (t * 4 + q) * NT * 4));
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#pragma unroll
      for (int t = 0; t < TW; ++t)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc[t][2 * q] += floatx2{v[t][q][0], v[t][q][1]};
          acc[t][2 * q + 1] += floatx2{v[t][q][2], v[t][q][3]};
        }
    }
  }
  if (gridDim.y == 1) {
    // one split: the BF16 tile [32 MT rows][128 columns] through LDS (the X buffers, 256 B per row, 16-byte chunk c
    // of row m at c ^ (m & 15)), then 16-byte stores of whole rows
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");  // every wave is past its last B read
    uint8_t* ol = (uint8_t*)&xl[0][0];
#pragma unroll
    for (int t = 0; t < TW; ++t) {
      const int m = m0 + t * 32 + l32;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        u32x2 v = {bf16x2(acc[t][2 * g][0], acc[t][2 * g][1]), bf16x2(acc[t][2 * g + 1][0], acc[t][2 * g + 1][1])};
        *(u32x2*)(ol + m * 256 + (((wn * 4 + g) ^ (m & 15)) << 4) + 8 * h) = v;
      }
    }
    __syncthreads();
    for (int i = tid; i < M * 16; i += NT) {
      const int m = i >> 4, c = i & 15;
      *(u32x4*)(out + (size_t)m * N + tile * 128 + c * 8) = *(const u32x4*)(ol + m * 256 + ((c ^ (m & 15)) << 4));
    }
  } else {
#pragma unroll
    for (int t = 0; t < TW; ++t) {
      const int m = m0 + t * 32 + l32;
      if (m >= M) continue;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        floatx4 v = {acc[t][2 * g][0], acc[t][2 * g][1], acc[t][2 * g + 1][0], acc[t][2 * g + 1][1]};
        *(floatx4*)(part + ((size_t)split * M + m) * N + n0 + 8 * g) = v;
      }
    }
  }
  }  // epilogue
  }  // segments
#endif  // __gfx942__
}
#if defined(__gfx942__)

// out[m, n] = bf16(sum over s in order of part[s, m, n]); 4 columns per thread
#endif  // __gfx942__
__global__ __launch_bounds__(256) void reduce_kernel(const float* __restrict__ part,
                                                                   uint16_t* __restrict__ out, int MN4, int splits) {
#if defined(__gfx942__)
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= MN4) return;
  floatx4 s = ((const floatx4*)part)[i];
  for (int k = 1; k < splits; ++k) s += ((const floatx4*)part)[(size_t)k * MN4 + i];
  ((u32x2*)out)[i] = u32x2{bf16x2(s[0], s[1]), bf16x2(s[2], s[3])};
#endif  // __gfx942__
}
