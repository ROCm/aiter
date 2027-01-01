// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Exact-kid launcher tables for gfx950.
#pragma once

#include "../opus_gemm_arch.cuh"
#include "../opus_gemm_common.cuh"
#include "../opus_gemm_utils.cuh"
#include "opus_gemm_a16w16_kid_dispatch.h"
#include "opus_gemm_a8w8_kid_dispatch.h"
#include "opus_gemm_a4w4_kid_dispatch.h"
#include "opus_gemm_manifest.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>

// Multi-arch builds include this ABI from several headers; define it once.
#ifndef OPUS_A16W16_DISPATCH_KERNEL_TYPES_DEFINED
#define OPUS_A16W16_DISPATCH_KERNEL_TYPES_DEFINED
using OpusA16W16Kernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    std::optional<aiter_tensor_t>, int);
using OpusA16W16WorkspaceKernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, std::optional<aiter_tensor_t>, int);
#endif

#ifndef OPUS_A8W8_DISPATCH_KERNEL_TYPES_DEFINED
#define OPUS_A8W8_DISPATCH_KERNEL_TYPES_DEFINED
using OpusA8W8Kernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&);
using OpusA8W8BlockscaleKernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, aiter_tensor_t&);
using OpusA8W8BlockscaleBpreshuffleKernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, aiter_tensor_t&);
#endif

using OpusA8W8BlockscaleBpreshuffleWorkspaceKernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&);

// XQ, WQ, Y, x_scale, w_scale, workspace, splitK.
using OpusA4W4Kernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, aiter_tensor_t&, std::optional<aiter_tensor_t>, int);

namespace opus_gfx950_detail
{
struct OpusA16W16KidEntry
{
    std::pair<int, int> kid;
    OpusA16W16Kernel func;
};

struct OpusA16W16WorkspaceKidEntry
{
    std::pair<int, int> kid;
    OpusA16W16WorkspaceKernel func;
};

template <typename Kernel>
struct OpusA8W8KidEntry
{
    std::pair<int, int> kid;
    Kernel func;
};

template <typename Entry, size_t Size>
inline const Entry* find_kid(const std::array<Entry, Size>& entries, int kid)
{
    static constexpr int kTableCus[] = {OPUS_TABLE_CUS_GFX950};
    const auto key = std::make_pair(opus_table_cu(opus_get_arch_info().cu_num, kTableCus), kid);
    const auto it = std::lower_bound(
        entries.begin(), entries.end(), key,
        [](const Entry& entry, std::pair<int, int> value) { return entry.kid < value; });
    return it != entries.end() && it->kid == key ? &*it : nullptr;
}

inline const OpusA16W16WorkspaceKidEntry* workspace_entry(int kid)
{
    static constexpr std::array<
        OpusA16W16WorkspaceKidEntry,
        GENERATE_A16W16_WORKSPACE_KID_DISPATCH_GFX950_SIZE>
        kWorkspace = {{GENERATE_A16W16_WORKSPACE_KID_DISPATCH_GFX950}};
    return find_kid(kWorkspace, kid);
}

template <typename CDataType>
inline const OpusA16W16KidEntry* non_workspace_entry(int kid);

template <>
inline const OpusA16W16KidEntry* non_workspace_entry<bf16_t>(int kid)
{
    static constexpr std::array<
        OpusA16W16KidEntry,
        GENERATE_A16W16_NONWORKSPACE_KID_DISPATCH_GFX950_BF16_SIZE>
        kKids = {{GENERATE_A16W16_NONWORKSPACE_KID_DISPATCH_GFX950_BF16(bf16_t)}};
    return find_kid(kKids, kid);
}

template <>
inline const OpusA16W16KidEntry* non_workspace_entry<fp32_t>(int kid)
{
    static constexpr std::array<
        OpusA16W16KidEntry,
        GENERATE_A16W16_NONWORKSPACE_KID_DISPATCH_GFX950_FP32_SIZE>
        kKids = {{GENERATE_A16W16_NONWORKSPACE_KID_DISPATCH_GFX950_FP32(fp32_t)}};
    return find_kid(kKids, kid);
}
using OpusA8W8BlockscaleBpreshuffleWorkspaceKidEntry =
    OpusA8W8KidEntry<OpusA8W8BlockscaleBpreshuffleWorkspaceKernel>;

inline const OpusA8W8BlockscaleBpreshuffleWorkspaceKidEntry*
bpreshuffle_workspace_entry(int kid)
{
    static constexpr std::array<
        OpusA8W8BlockscaleBpreshuffleWorkspaceKidEntry,
        GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_WORKSPACE_KID_DISPATCH_GFX950_BF16_SIZE>
        kWorkspace = {{GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_WORKSPACE_KID_DISPATCH_GFX950_BF16}};
    return find_kid(kWorkspace, kid);
}
} // namespace opus_gfx950_detail

inline OpusA8W8Kernel opus_a8w8_kid_dispatch_gfx950(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<OpusA8W8Kernel>;
    static constexpr std::array<
        Entry, GENERATE_A8W8_NOSCALE_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A8W8_NOSCALE_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(),
                "no registered kernel for OPUS a8w8 on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id, " for OPUS a8w8 on gfx950");
    return entry->func;
}

inline OpusA8W8BlockscaleKernel
opus_a8w8_blockscale_kid_dispatch_gfx950(int id)
{
    using Entry =
        opus_gfx950_detail::OpusA8W8KidEntry<OpusA8W8BlockscaleKernel>;
    static constexpr std::array<
        Entry, GENERATE_A8W8_BLOCKSCALE_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A8W8_BLOCKSCALE_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(),
                "no registered kernel for OPUS a8w8_blockscale on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id,
                " for OPUS a8w8_blockscale on gfx950");
    return entry->func;
}

template <typename CDataType>
inline OpusA8W8BlockscaleBpreshuffleKernel
opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx950(int id);

template <>
inline OpusA8W8BlockscaleBpreshuffleKernel
opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx950<bf16_t>(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<
        OpusA8W8BlockscaleBpreshuffleKernel>;
    static constexpr std::array<
        Entry,
        GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_KID_DISPATCH_GFX950_BF16_SIZE>
        kKids = {{GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_KID_DISPATCH_GFX950_BF16}};
    AITER_CHECK(!kKids.empty(),
                "no registered kernel for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with bf16 Y");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id, " for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with bf16 Y");
    return entry->func;
}

template <>
inline OpusA8W8BlockscaleBpreshuffleKernel
opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx950<fp32_t>(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<
        OpusA8W8BlockscaleBpreshuffleKernel>;
    static constexpr std::array<
        Entry,
        GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_KID_DISPATCH_GFX950_FP32_SIZE>
        kKids = {{GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_KID_DISPATCH_GFX950_FP32}};
    AITER_CHECK(!kKids.empty(),
                "no registered kernel for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with fp32 Y");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id, " for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with fp32 Y");
    return entry->func;
}

// MXFP8 1x128 blockscale with plain (not shuffled) A and B: NT / NN / TT / TN COs.
inline OpusA8W8BlockscaleBpreshuffleKernel
opus_a8w8_blockscale_mxfp8_kid_dispatch_gfx950(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<
        OpusA8W8BlockscaleBpreshuffleKernel>;
    static constexpr std::array<
        Entry, GENERATE_A8W8_BLOCKSCALE_MXFP8_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A8W8_BLOCKSCALE_MXFP8_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(),
                "no registered kernel for OPUS a8w8_blockscale_mxfp8 on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id, " for OPUS a8w8_blockscale_mxfp8 on gfx950");
    return entry->func;
}

inline bool opus_a8w8_blockscale_bpreshuffle_has_workspace_kernel_gfx950(int id)
{
    return opus_gfx950_detail::bpreshuffle_workspace_entry(id) != nullptr;
}

inline OpusA8W8BlockscaleBpreshuffleWorkspaceKernel
opus_a8w8_blockscale_bpreshuffle_workspace_kid_dispatch_gfx950(int id)
{
    AITER_CHECK(GENERATE_A8W8_BLOCKSCALE_BPRESHUFFLE_WORKSPACE_KID_DISPATCH_GFX950_BF16_SIZE > 0,
                "no registered workspace kernel for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with bf16 Y");
    const auto* entry = opus_gfx950_detail::bpreshuffle_workspace_entry(id);
    AITER_CHECK(entry != nullptr,
                "unknown workspace kid ", id, " for OPUS "
                "a8w8_blockscale_bpreshuffle on gfx950 with bf16 Y");
    return entry->func;
}

// XQ, WQ, Y, x_scale, w_scale, workspace, splitK.
using OpusA8W8Mxfp8Kernel = void (*)(
    aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&,
    aiter_tensor_t&, aiter_tensor_t&, std::optional<aiter_tensor_t>, int);

inline OpusA8W8Mxfp8Kernel opus_a8w8_mxfp8_kid_dispatch_gfx950(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<OpusA8W8Mxfp8Kernel>;
    static constexpr std::array<Entry, GENERATE_A8W8_MXFP8_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A8W8_MXFP8_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(), "no registered kernel for OPUS a8w8_mxfp8 on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr, "unknown kid ", id, " for OPUS a8w8_mxfp8 on gfx950");
    return entry->func;
}

inline OpusA8W8Mxfp8Kernel opus_a8w8_mxfp8_bpreshuffle_kid_dispatch_gfx950(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<OpusA8W8Mxfp8Kernel>;
    static constexpr std::array<Entry, GENERATE_A8W8_MXFP8_BPRESHUFFLE_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A8W8_MXFP8_BPRESHUFFLE_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(), "no registered kernel for OPUS a8w8_mxfp8_bpreshuffle on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr, "unknown kid ", id, " for OPUS a8w8_mxfp8_bpreshuffle on gfx950");
    return entry->func;
}

// layout="plain" (row-major) kids only: a bpreshuffle kid is not in this table.
inline OpusA4W4Kernel opus_a4w4_kid_dispatch_gfx950(int id)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<OpusA4W4Kernel>;
    static constexpr std::array<Entry, GENERATE_A4W4_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A4W4_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(), "no registered kernel for OPUS a4w4 on gfx950");
    const auto* entry = opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr, "unknown kid ", id, " for OPUS a4w4 on gfx950");
    return entry->func;
}

// layout="bpreshuffle" kids only; fp16: the kids that write fp16 Y, else bf16 Y.
inline OpusA4W4Kernel opus_a4w4_bpreshuffle_kid_dispatch_gfx950(int id, bool fp16 = false)
{
    using Entry = opus_gfx950_detail::OpusA8W8KidEntry<OpusA4W4Kernel>;
    static constexpr std::array<Entry, GENERATE_A4W4_BPRESHUFFLE_KID_DISPATCH_GFX950_SIZE>
        kKids = {{GENERATE_A4W4_BPRESHUFFLE_KID_DISPATCH_GFX950}};
    static constexpr std::array<Entry, GENERATE_A4W4_BPRESHUFFLE_FP16_KID_DISPATCH_GFX950_SIZE>
        kFp16Kids = {{GENERATE_A4W4_BPRESHUFFLE_FP16_KID_DISPATCH_GFX950}};
    AITER_CHECK(!kKids.empty(), "no registered kernel for OPUS a4w4 bpreshuffle on gfx950");
    const auto* entry = fp16 ? opus_gfx950_detail::find_kid(kFp16Kids, id)
                             : opus_gfx950_detail::find_kid(kKids, id);
    AITER_CHECK(entry != nullptr, "unknown kid ", id, " for OPUS a4w4 bpreshuffle on gfx950");
    return entry->func;
}

// Workspace kids are absent from the direct-output table.
template <typename CDataType>
inline OpusA16W16Kernel opus_a16w16_kid_dispatch_gfx950(int kid);

template <>
inline OpusA16W16Kernel opus_a16w16_kid_dispatch_gfx950<bf16_t>(int kid)
{
    const auto* entry = opus_gfx950_detail::non_workspace_entry<bf16_t>(kid);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", kid,
                " for OPUS a16w16 on gfx950 with bf16 Y in the "
                "non-workspace launch table");
    return entry->func;
}

template <>
inline OpusA16W16Kernel opus_a16w16_kid_dispatch_gfx950<fp32_t>(int kid)
{
    const auto* entry = opus_gfx950_detail::non_workspace_entry<fp32_t>(kid);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", kid,
                " for OPUS a16w16 on gfx950 with fp32 Y in the "
                "non-workspace launch table");
    return entry->func;
}

inline bool opus_a16w16_has_non_workspace_kernel_gfx950(int id)
{
    return opus_gfx950_detail::non_workspace_entry<bf16_t>(id) != nullptr
           || opus_gfx950_detail::non_workspace_entry<fp32_t>(id) != nullptr;
}

inline bool opus_a16w16_has_workspace_kernel_gfx950(int id)
{
    return opus_gfx950_detail::workspace_entry(id) != nullptr;
}

inline OpusA16W16WorkspaceKernel
opus_a16w16_workspace_dispatch_gfx950(int id)
{
    const auto* entry = opus_gfx950_detail::workspace_entry(id);
    AITER_CHECK(entry != nullptr,
                "unknown kid ", id,
                " for OPUS a16w16 on gfx950 in the workspace launch table");
    return entry->func;
}
