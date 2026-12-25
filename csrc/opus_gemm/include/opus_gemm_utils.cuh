// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// HIP runtime split. Three include modes:
//
//   * __HIP_DEVICE_COMPILE__ (device pass, any TU): hip_minimal only.
//   * __HIPCC_RTC__ (RTC mode, both passes of a TU built with
//     -D__HIPCC_RTC__, i.e. the codegen-emitted .device.cu files):
//     hip_minimal only. Their host pass has no kernel body and only
//     needs the bare keyword fallbacks; the full <hip/hip_runtime.h>
//     would be a 100K-line waste and would also pull in
//     <hip/amd_detail/hip_fp16.h>, which depends on the wrapper that
//     RTC short-circuits.
//   * Otherwise (host pass of a non-RTC TU, e.g. all_instances_host.cu
//     or opus_gemm.cu): full runtime, because ATen / ck_tile /
//     pybind11 expect it.
//
// hip_bf16 / hip_fp8 stay in the full-runtime branch only: opus.hpp
// defines bf16_t / fp8_t via compiler built-ins (__bf16, _BitInt(8))
// so the legacy HIP type aliases are dead code on the device side.
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__)
#include <opus/hip_minimal.hpp>
#else
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#endif

#include <opus/opus.hpp>

using fp8_t = opus::fp8_t;
using bf16_t = opus::bf16_t;
using fp16_t = opus::fp16_t;
using fp32_t = opus::fp32_t;
using opus::operator""_I;

// CHECK_HIP / CHECK_HIP_KERNEL_LAUNCH are host-only diagnostics; the
// macros are only expanded at host call sites (no kernel body uses
// them) so we can leave the macros visible to both passes without
// hurting device-side parsing.
#define CHECK_HIP(call)                                                                                   \
    do {                                                                                                  \
        hipError_t status_ = call;                                                                        \
        if (status_ != hipSuccess) {                                                                      \
            fprintf(stderr, "HIP error (%s:%d): %s\n", __FILE__, __LINE__, hipGetErrorString(status_));   \
            exit(1);                                                                                      \
        }                                                                                                 \
    } while(0)

#define CHECK_HIP_KERNEL_LAUNCH() CHECK_HIP(hipGetLastError())

__host__ __device__ inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ constexpr inline int ceil_div_constexpr(int a, int b) {
    return (a + b - 1) / b;
}

#ifdef __HIP_DEVICE_COMPILE__
// ── Device-only utilities (skipped on host pass to reduce parse time) ──

#define MFMA_MASK 0x08
#define VALU_MASK 0x02

#define SCHED_BARRIER(mask, cnt, group) __builtin_amdgcn_sched_group_barrier(mask, cnt, group)

template<int Pairs, int VALU_CNT, int Group>
__device__ __forceinline__ void sched_barrier_pairs() {
    SCHED_BARRIER(MFMA_MASK, 1, Group);
    SCHED_BARRIER(VALU_MASK, VALU_CNT, Group);
    if constexpr (Pairs > 1) sched_barrier_pairs<Pairs - 1, VALU_CNT, Group>();
}

template<int E_M, int E_N, int ELEM_C, typename D_ACC, typename D_SF>
inline __device__ void scale_c_tile(
    const opus::vector_t<D_ACC, E_M * E_N * ELEM_C>& c_mma,
    const opus::vector_t<D_SF, E_M>& scale_a,
    const opus::vector_t<D_SF, 1_I>& scale_b,
    opus::vector_t<D_ACC, E_M * E_N * ELEM_C>& acc) {
    constexpr int row_len = E_N * ELEM_C;
    D_SF sfb = opus::get<0>(scale_b);
    opus::vector_t<D_ACC, E_M> row_scales;
    opus::static_for<E_M>([&](auto row) {
        row_scales[decltype(row)::value] = opus::get<decltype(row)::value>(scale_a) * sfb;
    });

    opus::static_for<E_M>([&](auto row) {
        constexpr int start = decltype(row)::value * row_len;
        D_ACC row_scale = opus::get<decltype(row)::value>(row_scales);
        opus::static_for<row_len>([&](auto j) {
            acc[start + j.value] += c_mma[start + j.value] * row_scale;
        });
    });
}

// Replicate one e8m0 exponent byte into all four bytes of a packed scale word,
// so that a caller passing any scale_op_sel gets that exponent.
//
// Not four block scales: scale_op_sel is a 2-bit selector and one MFMA consumes
// exactly one of the four bytes, applying it to its whole wave_k. Callers that
// have something distinct to put in the other three -- one K group each
// (mxscale_pack::opsel) or one M subtile each (the bpreshuffle wave8 accum) --
// build the word themselves and select with a nonzero op_sel; this is for the
// ones that select byte 0, where the other three are never read.
//
// Shared by the a8w8_mxscale BMM pipeline and the flatmm split-K pipeline (both
// #included in opus_bmm.cu), so it lives here once instead of a per-header copy.
template<typename S>
OPUS_D int pack_e8m0x4(S scale) {
    const int e = static_cast<int>(scale);
    return e * 0x01010101;
}

// The x_scale rows of one M vector when M is not a multiple of the vector. A 1 x 128
// x_scale is column-major with no padding between its K-group columns, so a whole
// vector over a column's last rows runs into the next column and, on the last
// column, past the tensor, where the buffer bound zeroes the dword that crosses it.
//
// Reads only the `rows` rows below M (`rows` < 1: none): whole dwords while one
// fits, then the last one to three rows by byte. Every load is either inside the
// tensor or at `oob`, an offset past the bound of `g_sfa`, which must be bounded;
// rows from `rows` on come back zero. `offset` is the vector's first row.
template<int Vec, typename Gmem>
OPUS_D auto load_x_scale_tail(Gmem& g_sfa, int offset, int rows, int oob) {
    static_assert(Vec % 4 == 0);
    const int tail = rows & ~3;  // first row of the dword the column ends in
    unsigned tail_word = 0;
    opus::static_for<3>([&](auto byte_i) {
        constexpr int byte = decltype(byte_i)::value;
        const bool below_m = static_cast<unsigned>(tail) < Vec && rows > tail + byte;
        tail_word |= static_cast<unsigned>(
            opus::load<1>(g_sfa, below_m ? offset + tail + byte : oob)[0]) << (8 * byte);
    });
    opus::vector_t<unsigned, Vec / 4> words;
    opus::static_for<Vec / 4>([&](auto word_i) {
        constexpr int word = decltype(word_i)::value, first = word * 4;
        const unsigned whole = __builtin_bit_cast(unsigned,
            opus::load<4>(g_sfa, rows >= first + 4 ? offset + first : oob));
        words[word] = tail == first ? tail_word : whole;
    });
    return __builtin_bit_cast(decltype(opus::load<Vec>(g_sfa, offset)), words);
}

// The same tail for a pipeline that keeps its whole-vector x_scale load. The bound
// of `g_sfa`, which must be the tensor's end, zeroes a dword of the vector that
// ends one to three bytes past it; every other dword lies inside the tensor (or
// wholly past it) and loads as is. Only an M that is not a multiple of four has
// such a dword: the last rows of the last column, and at M = 1 the columns before.
//
// load_x_scale_last_bytes reads the tensor's last three bytes one at a time, a
// byte before the buffer reading zero. patch_x_scale_tail rewrites, in `value`
// (the vector loaded at `offset`), each dword that crosses `end` from them.
template<typename Gmem>
OPUS_D unsigned load_x_scale_last_bytes(Gmem& g_sfa, int end) {
    unsigned bytes = 0;
    opus::static_for<3>([&](auto byte_i) {
        constexpr int byte = decltype(byte_i)::value;
        bytes |= static_cast<unsigned>(opus::load<1>(g_sfa, end - 3 + byte)[0]) << (8 * byte);
    });
    return bytes;
}

template<int Vec, typename Bytes>
OPUS_D void patch_x_scale_tail(Bytes& value, int offset, int end, unsigned last_bytes) {
    static_assert(Vec % 4 == 0 && sizeof(Bytes) == Vec);
    auto words = __builtin_bit_cast(opus::vector_t<unsigned, Vec / 4>, value);
    opus::static_for<Vec / 4>([&](auto word_i) {
        constexpr int word = decltype(word_i)::value;
        const unsigned inside = end - offset - word * 4;  // bytes of this dword in the tensor
        words[word] = inside - 1 < 3 ? last_bytes >> ((24 - 8 * inside) & 31) : words[word];
    });
    value = __builtin_bit_cast(Bytes, words);
}

#endif // __HIP_DEVICE_COMPILE__
