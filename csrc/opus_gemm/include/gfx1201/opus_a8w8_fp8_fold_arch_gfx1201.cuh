// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Exact-kid launcher table for gfx1201/gfx1200.
//
// Same shape as include/gfx1250/opus_gemm_arch_gfx1250.cuh: a `std::array` of
// {kid, function pointer} entries, sorted on the kid, searched with std::lower_bound by a
// `find_kid` template, and one entry per compiled configuration.  The table rows come from
// gen_fold_instances.py (see OPUS_FOLD_KID_TABLE_ENTRIES), the same way the gfx1250 tables come
// from gen_instances.py.
//
// One deliberate difference: the key here is the kid alone, not the (cu_num, kid) pair that
// gfx1250 uses.  gfx950/gfx942/gfx1250 each need their own table because they are separate
// architectures with separate kernel sets, whereas this module is compiled for gfx1201 and
// gfx1200 together - those two share one gfx12 wmma-128b ISA and one kernel binary, so
// qualifying on the CU count would only split the table in two for no benefit.
//
// IF A SECOND ARCHITECTURE IS EVER ADDED to this module (e.g. a gfx1250 scaled-MMA path, which
// would need a different kernel, not just a different tile), the change is exactly the shape
// OPUS uses and nothing here obstructs it:
//   1. put the new tile list behind `#if defined(__gfx1250__)` in the kernels header, so each
//      arch instantiates only its own configurations;
//   2. give the new arch its own `opus_a8w8_fp8_fold_arch_gfx1250.cuh` with its own
//      `kOpusA8W8FoldKids` (gen_fold_instances.py already takes the header path as an argument,
//      so it can emit one table per arch);
//   3. change the key to `std::pair<int,int>{cu_num, kid}` and add the `switch (info.arch)`
//      router that opus_gemm.cu uses, like `opus_a8w8_kid_dispatch`.
// Why no runtime arch guard here: `BS_GEMM_GFX12` is defined from `__HIP_DEVICE_COMPILE__`, so
// it is 0 in the host pass and a `if (!BS_GEMM_GFX12)` check in a launcher would always fire -
// that is the same two-pass trap the fold launcher hit.  The wrong-arch case is caught one
// layer up instead: `aiter/ops/opus/_arch.py::_check_arch` refuses to run on anything but
// gfx1201 before any of this code is reached, exactly like the rest of the opus subpackages.
// Note the C++ guards `__gfx1200__` alongside `__gfx1201__` (they share the wmma-128b ISA) but
// the Python gate admits only gfx1201, the only one that has been measured on hardware.
#pragma once

#include "opus_a8w8_fp8_fold_kernels_gfx1201.cuh"

#include <algorithm>
#include <array>
#include <cstddef>

namespace opus_a8w8_fp8_fold_detail
{
// The tile aliases (c0..c295), the kernel template and the fp8/bf16 types all live in
// namespace bs_gemm, same as the gfx1250 arch header pulls in its own traits namespace.
using namespace bs_gemm;

struct OpusA8W8FoldArgs
{
    const void* X;
    const void* W;
    const void* XS;
    const void* WS;
    void* Y;
    void* Yfinal;
    int M, N, K, out_dtype, group_m, split_k;
    hipStream_t s;
};

using OpusA8W8FoldKernel = int (*)(const OpusA8W8FoldArgs&);

struct OpusA8W8FoldKidEntry
{
    int kid;
    OpusA8W8FoldKernel func;
};

#define OPUS_FOLD_LAUNCH_T(NAME, T, FLAG)                                                  \
    hipLaunchKernelGGL((gemm_kernel<T, NAME::BM, NAME::BN, NAME::BK,                       \
                                    NAME::THREADS, NAME::WM, NAME::WN, NAME::PF,           \
                                    NAME::NSTAGE, NAME::PAD, FLAG, NAME::ADIRECT,          \
                                    NAME::APACK, NAME::EPI_V, NAME::BPACK>),               \
                       dim3(grid, split_k), dim3(NAME::THREADS), NAME::LDS, s,             \
                       (const fp8_t*)X, (const fp8_t*)W, (const fp32_t*)XS,                \
                       (const fp32_t*)WS, (T*)Y, M, N, K, npm, npn, group_m,               \
                       kb_per, out_dtype, yfinal)

// Same as OPUS_FOLD_LAUNCH_T but for the FIX_=1 instantiation (in-kernel split-K reduction).
#define OPUS_FOLD_LAUNCH_FIX(NAME, T, FLAG)                                                \
    hipLaunchKernelGGL((gemm_kernel<T, NAME::BM, NAME::BN, NAME::BK,                       \
                                    NAME::THREADS, NAME::WM, NAME::WN, NAME::PF,           \
                                    NAME::NSTAGE, NAME::PAD, FLAG, NAME::ADIRECT,          \
                                    NAME::APACK, NAME::EPI_V, NAME::BPACK, 1>),            \
                       dim3(grid, split_k), dim3(NAME::THREADS), NAME::LDS, s,             \
                       (const fp8_t*)X, (const fp8_t*)W, (const fp32_t*)XS,                \
                       (const fp32_t*)WS, (T*)Y, M, N, K, npm, npn, group_m,               \
                       kb_per, out_dtype, yfinal)

// NS=3 tiles misbehave with split-K > 1 (a memory fault was seen on c389/s2 with rotating
// weight buffers); no tuned row combines them, so the launcher refuses the combination.
#define OPUS_FOLD_DEFINE_KID(NAME)                                                         \
static int opus_fold_launch_##NAME(const OpusA8W8FoldArgs& a) {                            \
    const int M = a.M, N = a.N, K = a.K, out_dtype = a.out_dtype;                          \
    if ((NAME::NSTAGE > 2) && (a.split_k > 1)) return -7;                                   \
    const int group_m = a.group_m, split_k = a.split_k;                                    \
    const void* X = a.X; const void* W = a.W; const void* XS = a.XS;                       \
    const void* WS = a.WS; void* Y = a.Y; void* yfinal = a.Yfinal; hipStream_t s = a.s;                             \
    const int npm = (M + NAME::BM - 1) / NAME::BM;                                          \
    const int npn = (N + NAME::BN - 1) / NAME::BN;                                          \
    const int grid = npm * npn;                                                             \
    const int kb_per = (split_k > 1) ? ((K / NAME::BK + split_k - 1) / split_k) : 0;        \
    const bool tail = ((K % NAME::BK) != 0) || ((N % NAME::BN) != 0);                       \
    if (out_dtype == 1) { if (tail) { OPUS_FOLD_LAUNCH_T(NAME, bf16_t, 1); } else { OPUS_FOLD_LAUNCH_T(NAME, bf16_t, 0); } } \
    else if (out_dtype == 2) { if (tail) { OPUS_FOLD_LAUNCH_T(NAME, fp16_t, 1); } else { OPUS_FOLD_LAUNCH_T(NAME, fp16_t, 0); } } \
    else if (out_dtype == 3) { OPUS_FOLD_LAUNCH_T(NAME, float, 0); }                        \
    else if (out_dtype == 5) { OPUS_FOLD_LAUNCH_FIX(NAME, float, 0); }                     \
    else if (out_dtype == 4) { if (tail) { OPUS_FOLD_LAUNCH_T(NAME, bf16_t, 1); } else { OPUS_FOLD_LAUNCH_T(NAME, bf16_t, 0); } } \
    else { if (tail) { OPUS_FOLD_LAUNCH_T(NAME, fp32_t, 1); } else { OPUS_FOLD_LAUNCH_T(NAME, fp32_t, 0); } } \
    return (int)hipGetLastError();                                                          \
}

OPUS_FOLD_KID_LAUNCHERS

// Sorted by kid: find_kid() below binary-searches it, so the row order is load bearing.
// gen_fold_instances.py emits it in ascending kid order.
inline constexpr std::array<OpusA8W8FoldKidEntry, OPUS_FOLD_KID_COUNT> kOpusA8W8FoldKids = {{
    OPUS_FOLD_KID_TABLE_ENTRIES
}};

template <typename Entry, size_t Size>
inline const Entry* find_kid(const std::array<Entry, Size>& entries, int kid)
{
    const auto it = std::lower_bound(
        entries.begin(), entries.end(), kid,
        [](const Entry& entry, int value) { return entry.kid < value; });
    return it != entries.end() && it->kid == kid ? &*it : nullptr;
}

inline const OpusA8W8FoldKidEntry* fold_entry(int kid)
{
    return find_kid(kOpusA8W8FoldKids, kid);
}
} // namespace opus_a8w8_fp8_fold_detail
