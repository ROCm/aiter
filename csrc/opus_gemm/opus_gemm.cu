// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

// Host-side family routers and strict exact-kid dispatch.
#ifndef __HIP_DEVICE_COMPILE__

#include "opus_gemm_arch.cuh"                      // OpusGfxArch + opus_get_arch_info / opus_get_gfx_arch
#include "opus_build_archs.h"                      // OPUS_BUILD_HAS_GFX942 / OPUS_BUILD_HAS_GFX950
#include "opus_gemm.h"                             // the entry points defined here, OpusA8W8BsGroupedStatus
#ifdef OPUS_BUILD_HAS_GFX950
#include "gfx950/opus_gemm_arch_gfx950.cuh"        // generated gfx950 a16w16 kid dispatch
#endif
#ifdef OPUS_BUILD_HAS_GFX942
#include "gfx942/opus_gemm_arch_gfx942.cuh"        // generated gfx942 a16w16 kid dispatch
#endif
#ifdef OPUS_BUILD_HAS_GFX1250
#include "gfx1250/opus_gemm_arch_gfx1250.cuh"      // generated gfx1250 exact-kid dispatch
#endif
#include "opus_gemm_common.cuh"
#include "opus_gemm_manifest.h"                    // a8w8 launcher symbols
#include "opus_gemm_utils.cuh"                     // bf16_t / fp32_t
#ifdef OPUS_BUILD_HAS_GFX950
#include "gfx950/opus_co_launch_gfx950.cuh"
#include "gfx950/opus_gemm_traits_a8w8_blockscale_grouped_gfx950.cuh"
#include "opus_gemm_a8w8_blockscale_grouped_kid_table.h"   // generated gfx950 FP8 grouped kid table
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <string>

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

static OpusA8W8Kernel opus_a8w8_kid_dispatch(int kid)
{
  const auto &info = opus_get_arch_info();
  switch (info.arch)
  {
    case OpusGfxArch::Gfx950:
#ifdef OPUS_BUILD_HAS_GFX950
      return opus_a8w8_kid_dispatch_gfx950(kid);
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_launch: module was not built with gfx950 ",
                  "support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx942:
#ifdef OPUS_BUILD_HAS_GFX942
      AITER_CHECK(false,
                  "no registered kernel for OPUS a8w8 on gfx942");
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_launch: module was not built with gfx942 ",
                  "support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx1250:
#ifdef OPUS_BUILD_HAS_GFX1250
      AITER_CHECK(false,
                  "no registered kernel for OPUS a8w8 on gfx1250");
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_launch: module was not built with gfx1250 ",
                  "support for current device ", info.dev);
#endif
      return nullptr;
    default:
      AITER_CHECK(false,
                  "opus_gemm_a8w8_launch: unsupported current device ",
                  info.dev, " with gcnArchName='", info.name, "'");
  }
  return nullptr;
}

static OpusA8W8BlockscaleKernel
opus_a8w8_blockscale_kid_dispatch(int kid)
{
  const auto &info = opus_get_arch_info();
  switch (info.arch)
  {
    case OpusGfxArch::Gfx950:
#ifdef OPUS_BUILD_HAS_GFX950
      return opus_a8w8_blockscale_kid_dispatch_gfx950(kid);
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_launch: module was not built ",
                  "with gfx950 support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx942:
#ifdef OPUS_BUILD_HAS_GFX942
      AITER_CHECK(false,
                  "no registered kernel for OPUS a8w8_blockscale on gfx942");
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_launch: module was not built ",
                  "with gfx942 support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx1250:
#ifdef OPUS_BUILD_HAS_GFX1250
      AITER_CHECK(false,
                  "no registered kernel for OPUS a8w8_blockscale on gfx1250");
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_launch: module was not built ",
                  "with gfx1250 support for current device ", info.dev);
#endif
      return nullptr;
    default:
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_launch: unsupported current device ",
                  info.dev, " with gcnArchName='", info.name, "'");
  }
  return nullptr;
}

template <typename CDataType>
static OpusA8W8BlockscaleBpreshuffleKernel
opus_a8w8_blockscale_bpreshuffle_kid_dispatch(int kid)
{
  const auto &info = opus_get_arch_info();
  switch (info.arch)
  {
    case OpusGfxArch::Gfx950:
#ifdef OPUS_BUILD_HAS_GFX950
      return opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx950<CDataType>(kid);
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_bpreshuffle_launch: module was ",
                  "not built with gfx950 support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx942:
#ifdef OPUS_BUILD_HAS_GFX942
      return opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx942<CDataType>(kid);
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_bpreshuffle_launch: module was ",
                  "not built with gfx942 support for current device ", info.dev);
#endif
      return nullptr;
    case OpusGfxArch::Gfx1250:
#ifdef OPUS_BUILD_HAS_GFX1250
      return opus_a8w8_blockscale_bpreshuffle_kid_dispatch_gfx1250<CDataType>(kid);
#else
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_bpreshuffle_launch: module was ",
                  "not built with gfx1250 support for current device ", info.dev);
#endif
      return nullptr;
    default:
      AITER_CHECK(false,
                  "opus_gemm_a8w8_blockscale_bpreshuffle_launch: unsupported ",
                  "current device ", info.dev, " with gcnArchName='",
                  info.name, "'");
  }
  return nullptr;
}

template <typename CDataType>
static OpusA16W16Kernel
opus_a16w16_kid_dispatch(int kid)
{
  switch (opus_get_gfx_arch())
  {
#ifdef OPUS_BUILD_HAS_GFX950
    case OpusGfxArch::Gfx950:
      return opus_a16w16_kid_dispatch_gfx950<CDataType>(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX942
    case OpusGfxArch::Gfx942:
      return opus_a16w16_kid_dispatch_gfx942<CDataType>(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX1250
    case OpusGfxArch::Gfx1250:
      return opus_a16w16_kid_dispatch_gfx1250<CDataType>(kid);
#endif
    default:
    {
      const auto &info = opus_get_arch_info();
      AITER_CHECK(false,
                  "opus_gemm_a16w16_launch: no non-workspace dispatch table for "
                  "current device ", info.dev,
                  " with gcnArchName='", info.name, "'");
      return nullptr;
    }
  }
}

// Query the direct table separately so an unavailable workspace kid is not
// misclassified as direct.
static bool opus_a16w16_has_non_workspace_kernel(int kid)
{
  switch (opus_get_gfx_arch())
  {
#ifdef OPUS_BUILD_HAS_GFX950
    case OpusGfxArch::Gfx950:
      return opus_a16w16_has_non_workspace_kernel_gfx950(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX942
    case OpusGfxArch::Gfx942:
      return opus_a16w16_has_non_workspace_kernel_gfx942(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX1250
    case OpusGfxArch::Gfx1250:
      return opus_a16w16_has_non_workspace_kernel_gfx1250(kid);
#endif
    default:
    {
      const auto &info = opus_get_arch_info();
      AITER_CHECK(false,
                  "opus_gemm_a16w16_launch: no non-workspace dispatch table for "
                  "current device ", info.dev,
                  " with gcnArchName='", info.name, "'");
      return false;
    }
  }
}

// Query the current architecture's generated workspace table.
static bool opus_a16w16_has_workspace_kernel(int kid)
{
  switch (opus_get_gfx_arch())
  {
#ifdef OPUS_BUILD_HAS_GFX950
    case OpusGfxArch::Gfx950:
      return opus_a16w16_has_workspace_kernel_gfx950(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX942
    case OpusGfxArch::Gfx942:
      return opus_a16w16_has_workspace_kernel_gfx942(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX1250
    case OpusGfxArch::Gfx1250:
      return opus_a16w16_has_workspace_kernel_gfx1250(kid);
#endif
    default:
    {
      const auto &info = opus_get_arch_info();
      AITER_CHECK(false,
                  "opus_gemm_a16w16_launch: no workspace dispatch table for device ",
                  info.dev, " with gcnArchName='", info.name, "'");
      return false;
    }
  }
}
static OpusA16W16WorkspaceKernel
opus_a16w16_workspace_dispatch(int kid)
{
  switch (opus_get_gfx_arch())
  {
#ifdef OPUS_BUILD_HAS_GFX950
    case OpusGfxArch::Gfx950:
      return opus_a16w16_workspace_dispatch_gfx950(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX942
    case OpusGfxArch::Gfx942:
      return opus_a16w16_workspace_dispatch_gfx942(kid);
#endif
#ifdef OPUS_BUILD_HAS_GFX1250
    case OpusGfxArch::Gfx1250:
      return opus_a16w16_workspace_dispatch_gfx1250(kid);
#endif
    default:
    {
      const auto &info = opus_get_arch_info();
      AITER_CHECK(false,
                  "opus_gemm_a16w16_launch: no workspace dispatch table for device ",
                  info.dev, " with gcnArchName='", info.name, "'");
      return nullptr;
    }
  }
}

// Validate A16W16 inputs, then call the matching generated launcher table.
static void opus_gemm_a16w16_launch_impl(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  aiter_detail::g_aiter_can_throw = true;

  AITER_CHECK(XQ.is_gpu() && WQ.is_gpu() && Y.is_gpu(),
              "opus_gemm_a16w16_launch: XQ, WQ, and Y must be GPU tensors");
  AITER_CHECK(XQ.device_id == WQ.device_id && XQ.device_id == Y.device_id,
              "opus_gemm_a16w16_launch: XQ/WQ/Y device ids must match (got ",
              XQ.device_id, "/", WQ.device_id, "/", Y.device_id, ")");
  if (bias.has_value())
  {
    AITER_CHECK(bias->is_gpu() && bias->device_id == XQ.device_id,
                "opus_gemm_a16w16_launch: bias device ", bias->device_id,
                " must match XQ device ", XQ.device_id);
  }
  if (workspace.has_value())
  {
    AITER_CHECK(workspace->is_gpu() && workspace->device_id == XQ.device_id,
                "opus_gemm_a16w16_launch: workspace device ",
                workspace->device_id, " must match input device ", XQ.device_id);
  }
  AITER_CHECK(XQ.dim() == 3,
              "opus_gemm_a16w16_launch: XQ must be 3D [batch, M, K]");
  AITER_CHECK(WQ.dim() == 3,
              "opus_gemm_a16w16_launch: WQ must be 3D [batch, N, K]");
  AITER_CHECK(Y.dim() == 3,
              "opus_gemm_a16w16_launch: Y must be 3D [batch, M, N]");
  AITER_CHECK(XQ.dtype() == WQ.dtype(),
              "opus_gemm_a16w16_launch: XQ and WQ dtype must match");

  if (XQ.dtype() == AITER_DTYPE_bf16)
  {
    const bool uses_workspace = opus_a16w16_has_workspace_kernel(kid);
    const bool has_non_workspace = opus_a16w16_has_non_workspace_kernel(kid);
    AITER_CHECK(!(uses_workspace && has_non_workspace),
                "opus_gemm_a16w16_launch: kid ", kid,
                " appears in both workspace and non-workspace launch tables");
    if (!uses_workspace && !has_non_workspace)
    {
      const auto &info = opus_get_arch_info();
      AITER_CHECK(false,
                  "opus_gemm_a16w16_launch: kid ", kid,
                  " is not compiled in the current OPUS module for device ",
                  info.dev, " with gcnArchName='", info.name, "'");
    }
    if (uses_workspace)
    {
      AITER_CHECK(workspace.has_value(),
                  "opus_gemm_a16w16_launch: workspace kid ", kid,
                  " requires a workspace tensor");
      AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16
                  || Y.dtype() == AITER_DTYPE_fp32,
                  "opus_gemm_a16w16_launch: workspace kid requires bf16 or fp32 Y "
                  "(reduce kernel writes the correct dtype)");
      opus_a16w16_workspace_dispatch(kid)(
          XQ, WQ, Y, workspace.value(), bias, split_k);
    }
    else
    {
      AITER_CHECK(!workspace.has_value(),
                  "opus_gemm_a16w16_launch: non-workspace kid ", kid,
                  " requires workspace=None");
      if (Y.dtype() == AITER_DTYPE_bf16)
      {
        opus_a16w16_kid_dispatch<bf16_t>(kid)(XQ, WQ, Y, bias, split_k);
      }
      else if (Y.dtype() == AITER_DTYPE_fp32)
      {
        opus_a16w16_kid_dispatch<fp32_t>(kid)(XQ, WQ, Y, bias, split_k);
      }
      else
      {
        AITER_CHECK(false,
                    "opus_gemm_a16w16_launch: unsupported output dtype, expected bf16 or fp32");
      }
    }
  }
  else
  {
    AITER_CHECK(false,
                "opus_gemm_a16w16_launch: unsupported input dtype ",
                AiterDtype_to_str(XQ.dtype()),
                ", expected bf16");
  }
}

void opus_gemm_a16w16_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    std::optional<aiter_tensor_t> bias,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  opus_gemm_a16w16_launch_impl(
      XQ, WQ, Y, bias, workspace, kid, split_k);
}

static void opus_check_a8_family_tensors(
    const char* entry,
    const aiter_tensor_t &XQ,
    const aiter_tensor_t &WQ,
    const aiter_tensor_t &Y,
    AiterDtype ab_dtype = AITER_DTYPE_fp8)
{
  AITER_CHECK(XQ.is_gpu() && WQ.is_gpu() && Y.is_gpu(),
              entry, ": XQ, WQ, and Y must be GPU tensors");
  AITER_CHECK(XQ.device_id == WQ.device_id && XQ.device_id == Y.device_id,
              entry, ": XQ/WQ/Y device ids must match (got ",
              XQ.device_id, "/", WQ.device_id, "/", Y.device_id, ")");
  int current_device = -1;
  HIP_CALL(hipGetDevice(&current_device));
  AITER_CHECK(current_device == XQ.device_id,
              entry, ": current HIP device ", current_device,
              " does not match tensor device ", XQ.device_id);
  AITER_CHECK(XQ.dtype() == ab_dtype && WQ.dtype() == ab_dtype,
              entry, ": expected ", AiterDtype_to_str(ab_dtype), " XQ/WQ, got ",
              AiterDtype_to_str(XQ.dtype()), "/",
              AiterDtype_to_str(WQ.dtype()));
}

// A8W8 entry points perform common checks before exact-kid table lookup.
static void opus_check_a8_scale_devices(
    const char* entry,
    const aiter_tensor_t &XQ,
    const aiter_tensor_t &x_scale,
    const aiter_tensor_t &w_scale)
{
  AITER_CHECK(x_scale.is_gpu() && w_scale.is_gpu(),
              entry, ": x_scale and w_scale must be GPU tensors");
  AITER_CHECK(x_scale.device_id == XQ.device_id &&
                  w_scale.device_id == XQ.device_id,
              entry, ": scale tensor device ids must match XQ.device_id=",
              XQ.device_id, " (got ", x_scale.device_id, "/",
              w_scale.device_id, ")");
}

void opus_gemm_a8w8_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    int kid)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry = "opus_gemm_a8w8_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_fp32,
              entry, ": expected fp32 Y, got ",
              AiterDtype_to_str(Y.dtype()));
  opus_a8w8_kid_dispatch(kid)(XQ, WQ, Y);
}

void opus_gemm_a8w8_blockscale_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    int kid)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry = "opus_gemm_a8w8_blockscale_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_fp32,
              entry, ": expected fp32 Y, got ",
              AiterDtype_to_str(Y.dtype()));
  opus_a8w8_blockscale_kid_dispatch(kid)(
      XQ, WQ, Y, x_scale, w_scale);
}

void opus_gemm_a8w8_blockscale_bpreshuffle_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &Y,
    int kid,
    std::optional<aiter_tensor_t> workspace)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry =
      "opus_gemm_a8w8_blockscale_bpreshuffle_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);

#ifdef OPUS_BUILD_HAS_GFX950
  if (opus_get_gfx_arch() == OpusGfxArch::Gfx950 &&
      opus_a8w8_blockscale_bpreshuffle_has_workspace_kernel_gfx950(kid))
  {
    AITER_CHECK(workspace.has_value(),
                entry, ": workspace kid ", kid, " requires a workspace tensor");
    AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16,
                entry, ": workspace kid requires bf16 Y, got ",
                AiterDtype_to_str(Y.dtype()));
    AITER_CHECK(workspace->is_gpu() && workspace->device_id == XQ.device_id,
                entry, ": workspace device must match XQ.device_id=", XQ.device_id);
    opus_a8w8_blockscale_bpreshuffle_workspace_kid_dispatch_gfx950(kid)(
        XQ, WQ, x_scale, w_scale, Y, workspace.value());
    return;
  }
#endif
  AITER_CHECK(!workspace.has_value(),
              entry, ": non-workspace kid ", kid, " requires workspace=None");

  if (Y.dtype() == AITER_DTYPE_bf16)
  {
    opus_a8w8_blockscale_bpreshuffle_kid_dispatch<bf16_t>(kid)(
        XQ, WQ, x_scale, w_scale, Y);
  }
  else if (Y.dtype() == AITER_DTYPE_fp32)
  {
    opus_a8w8_blockscale_bpreshuffle_kid_dispatch<fp32_t>(kid)(
        XQ, WQ, x_scale, w_scale, Y);
  }
  else
  {
    AITER_CHECK(false,
                entry, ": unsupported Y dtype ",
                AiterDtype_to_str(Y.dtype()), "; expected bf16 or fp32");
  }
}

void opus_gemm_a8w8_blockscale_mxfp8_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &Y,
    int kid)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry = "opus_gemm_a8w8_blockscale_mxfp8_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16,
              entry, ": expected bf16 Y, got ", AiterDtype_to_str(Y.dtype()));
  const auto &info = opus_get_arch_info();
#ifdef OPUS_BUILD_HAS_GFX950
  if (info.arch == OpusGfxArch::Gfx950)
  {
    opus_a8w8_blockscale_mxfp8_kid_dispatch_gfx950(kid)(XQ, WQ, x_scale, w_scale, Y);
    return;
  }
#endif
  AITER_CHECK(false,
              entry, ": no registered kernel for current device ", info.dev,
              " with gcnArchName='", info.name, "' (gfx950 only)");
}

// MXFP8 x MXFP8 (gfx950), 1x32 e8m0 scales.
// Shapes: XQ [batch, M, K], WQ [batch, N, K] fp8 (logical views of the stored
// operands), Y [batch, M, N] bf16; scales e8m0 row-major, 2D [batch * rows, K/32]
// or 3D [batch, rows, K/32]. a8w8_mxfp8: plain NT / NN / TT / TN from the strides;
// a8w8_mxfp8_bpreshuffle: NT, WQ = shuffle_weight(w, (16, 16)) of B [N, K].
// The kid launchers check the strides of their layout and the tile alignment.
static void opus_gemm_a8w8_mxfp8_run(
    const char* entry,
    bool bpreshuffle,
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  aiter_detail::g_aiter_can_throw = true;
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16,
              entry, ": expected bf16 Y, got ", AiterDtype_to_str(Y.dtype()));
  AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
              entry, ": XQ/WQ/Y must be 3D [batch, M, K], [batch, N, K], [batch, M, N]");
  AITER_CHECK(Y.is_contiguous() && x_scale.is_contiguous() && w_scale.is_contiguous(),
              entry, ": Y and the scales must be contiguous");
  const int64_t batch = XQ.size(0), M = XQ.size(1), K = XQ.size(2), N = WQ.size(1);
  AITER_CHECK(batch >= 1 && M >= 1 && WQ.size(0) == batch && WQ.size(2) == K,
              entry, ": WQ must be [batch, N, K] matching XQ");
  // The kid launchers and the kernels hold these in int.
  AITER_CHECK(batch <= INT32_MAX && M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
              entry, ": batch, M, N and K must fit in int32 (got batch=", batch, " M=", M, " N=", N, " K=", K, ")");
  AITER_CHECK(Y.size(0) == batch && Y.size(1) == M && Y.size(2) == N,
              entry, ": Y must be [batch, M, N]");
  // Scales have ceil(K / 32) columns (the last 1x32 group over the K % 32 elements left), or more: a K that is not
  // a multiple of 256 carries the zeroed groups of its last K tiles (the kid launcher checks how many, and which K
  // it runs).
  AITER_CHECK(N > 0 && K > 0, entry, ": N and K must be positive (got N=", N, " K=", K, ")");
  const int64_t groups_k = (K + 31) / 32;
  auto check_scale = [&](const aiter_tensor_t& s, int64_t rows, const char* name) {
    AITER_CHECK(s.dtype() == AITER_DTYPE_fp8_e8m0 || s.dtype() == AITER_DTYPE_u8,
                entry, ": ", name, " must be e8m0 or uint8, got ", AiterDtype_to_str(s.dtype()));
    AITER_CHECK((s.dim() == 2 && s.size(0) == batch * rows) ||
                    (s.dim() == 3 && s.size(0) == batch && s.size(1) == rows),
                entry, ": ", name, " must be [batch * ", rows, ", K/32] or [batch, ",
                rows, ", K/32]");
    AITER_CHECK(s.size(-1) >= groups_k, entry, ": ", name, " must have at least ceil(K/32) = ", groups_k,
                " columns (got ", s.size(-1), ")");
  };
  check_scale(x_scale, M, "x_scale");
  check_scale(w_scale, N, "w_scale");
  if (workspace.has_value())
  {
    AITER_CHECK(workspace->is_gpu() && workspace->device_id == XQ.device_id,
                entry, ": workspace device ", workspace->device_id,
                " must match input device ", XQ.device_id);
  }

  const auto &info = opus_get_arch_info();
  if (info.arch == OpusGfxArch::Gfx950)
  {
#ifdef OPUS_BUILD_HAS_GFX950
    (bpreshuffle ? opus_a8w8_mxfp8_bpreshuffle_kid_dispatch_gfx950 : opus_a8w8_mxfp8_kid_dispatch_gfx950)(kid)(
        XQ, WQ, Y, x_scale, w_scale, workspace, split_k);
    return;
#else
    AITER_CHECK(false, entry, ": module was not built with gfx950 support for current device ",
                info.dev);
#endif
  }
  AITER_CHECK(false, entry, ": no registered kernel on device ", info.dev,
              " with gcnArchName='", info.name, "'");
}

void opus_gemm_a8w8_mxfp8_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  opus_gemm_a8w8_mxfp8_run("opus_gemm_a8w8_mxfp8_launch", false,
                           XQ, WQ, Y, x_scale, w_scale, workspace, kid, split_k);
}

void opus_gemm_a8w8_mxfp8_bpreshuffle_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  opus_gemm_a8w8_mxfp8_run("opus_gemm_a8w8_mxfp8_bpreshuffle_launch", true,
                           XQ, WQ, Y, x_scale, w_scale, workspace, kid, split_k);
}

// MXFP4 x MXFP4 NT (gfx950) with plain row-major inputs (Triton gemm_afp4wfp4).
// Shapes: XQ [batch, M, K/2], WQ [batch, N, K/2] (fp4x2, both row-major),
// Y [batch, M, N] bf16; N % 8, K % 256. Scales: row-major e8m0, 2D
// [batch * rows, K/32] or 3D [batch, rows, K/32] with rows >= M / N.
void opus_gemm_a4w4_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry = "opus_gemm_a4w4_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y, AITER_DTYPE_fp4x2);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16,
              entry, ": expected bf16 Y, got ", AiterDtype_to_str(Y.dtype()));
  AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
              entry, ": XQ/WQ/Y must be 3D [batch, M, K/2], [batch, N, K/2], [batch, M, N]");
  AITER_CHECK(XQ.is_contiguous() && WQ.is_contiguous() && Y.is_contiguous() &&
                  x_scale.is_contiguous() && w_scale.is_contiguous(),
              entry, ": tensors must be contiguous");
  const int64_t batch = XQ.size(0), M = XQ.size(1), K = XQ.size(2) * 2, N = WQ.size(1);
  AITER_CHECK(batch >= 1 && M >= 1 && WQ.size(0) == batch && WQ.size(2) * 2 == K,
              entry, ": WQ must be [batch, N, K/2] matching XQ");
  AITER_CHECK(Y.size(0) == batch && Y.size(1) == M && Y.size(2) == N,
              entry, ": Y must be [batch, M, N]");
  AITER_CHECK(K % 256 == 0 && K > 0,
              entry, ": K must be a multiple of 256 (got K=", K, ")");
  AITER_CHECK(N % 8 == 0 && N > 0,
              entry, ": N must be a multiple of 8 (got N=", N, ")");
  // The launchers and kernels hold M / N / K (and M / N rounded up to a tile of at
  // most 256) and batch in int.
  constexpr int64_t dim_max = INT32_MAX - 255;
  AITER_CHECK(M <= dim_max && N <= dim_max && K <= dim_max && batch <= INT32_MAX,
              entry, ": M, N, K must be <= ", dim_max, " and batch <= ", INT32_MAX,
              " (got M=", M, " N=", N, " K=", K, " batch=", batch, ")");
  auto check_scale = [&](const aiter_tensor_t& s, int64_t rows, const char* name) {
    AITER_CHECK(s.dtype() == AITER_DTYPE_fp8_e8m0 || s.dtype() == AITER_DTYPE_u8,
                entry, ": ", name, " must be e8m0 or uint8, got ", AiterDtype_to_str(s.dtype()));
    AITER_CHECK(s.dim() == 2 || (s.dim() == 3 && s.size(0) == batch),
                entry, ": ", name, " must be 2D or [batch, rows, K/32]");
    AITER_CHECK(s.dim() == 3 || s.size(0) % batch == 0,
                entry, ": ", name, " rows are not divisible by batch");
    const int64_t r = s.dim() == 3 ? s.size(1) : s.size(0) / batch;
    AITER_CHECK(s.size(-1) == K / 32, entry, ": ", name, " must be row-major with K/32 = ",
                K / 32, " columns (got ", s.size(-1), ")");
    AITER_CHECK(r >= rows, entry, ": ", name, " needs >= ", rows,
                " rows per batch (got ", r, ")");
  };
  check_scale(x_scale, M, "x_scale");
  check_scale(w_scale, N, "w_scale");
  if (workspace.has_value())
  {
    AITER_CHECK(workspace->is_gpu() && workspace->device_id == XQ.device_id,
                entry, ": workspace device ", workspace->device_id,
                " must match input device ", XQ.device_id);
  }

  const auto &info = opus_get_arch_info();
  if (info.arch == OpusGfxArch::Gfx950)
  {
#ifdef OPUS_BUILD_HAS_GFX950
    opus_a4w4_kid_dispatch_gfx950(kid)(XQ, WQ, Y, x_scale, w_scale, workspace, split_k);
    return;
#else
    AITER_CHECK(false, entry, ": module was not built with gfx950 support for current device ",
                info.dev);
#endif
  }
  AITER_CHECK(false, "no registered kernel for OPUS a4w4 on device ", info.dev,
              " with gcnArchName='", info.name, "'");
}

// MXFP4 x MXFP4 NT (gfx950), layout="bpreshuffle": inputs as aiter gemm_a4w4(bpreshuffle=True).
// Shapes: XQ [batch, M, K/2], WQ [batch, N, K/2] (fp4x2, WQ in the
// shuffle_weight(16, 16) layout), Y [batch, M, N] bf16 or fp16; N % 16, K % 256.
// Scales: e8m0_shuffle layout, 2D [batch * rows, cols] or 3D [batch, rows, cols]
// with rows >= M / N padded to 32 (a multiple of 32) and cols = K/32 padded to 8.
void opus_gemm_a4w4_bpreshuffle_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    std::optional<aiter_tensor_t> workspace,
    int kid,
    int split_k)
{
  aiter_detail::g_aiter_can_throw = true;
  constexpr const char* entry = "opus_gemm_a4w4_bpreshuffle_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y, AITER_DTYPE_fp4x2);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  AITER_CHECK(Y.dtype() == AITER_DTYPE_bf16 || Y.dtype() == AITER_DTYPE_fp16,
              entry, ": expected bf16 or fp16 Y, got ", AiterDtype_to_str(Y.dtype()));
  AITER_CHECK(XQ.dim() == 3 && WQ.dim() == 3 && Y.dim() == 3,
              entry, ": XQ/WQ/Y must be 3D [batch, M, K/2], [batch, N, K/2], [batch, M, N]");
  AITER_CHECK(XQ.is_contiguous() && WQ.is_contiguous() && Y.is_contiguous() &&
                  x_scale.is_contiguous() && w_scale.is_contiguous(),
              entry, ": tensors must be contiguous");
  const int64_t batch = XQ.size(0), M = XQ.size(1), K = XQ.size(2) * 2, N = WQ.size(1);
  AITER_CHECK(batch >= 1 && M >= 1 && WQ.size(0) == batch && WQ.size(2) * 2 == K,
              entry, ": WQ must be [batch, N, K/2] matching XQ");
  AITER_CHECK(Y.size(0) == batch && Y.size(1) == M && Y.size(2) == N,
              entry, ": Y must be [batch, M, N]");
  AITER_CHECK(K % 256 == 0 && K > 0,
              entry, ": K must be a multiple of 256 (got K=", K, ")");
  AITER_CHECK(N % 16 == 0 && N > 0,
              entry, ": N must be a multiple of 16 (got N=", N, ")");
  // The launchers and kernels hold M / N / K (and M / N rounded up to a tile of at
  // most 256) and batch in int; K <= dim_max also keeps the scale block stride
  // (32 * cols) in int.
  constexpr int64_t dim_max = INT32_MAX - 255;
  AITER_CHECK(M <= dim_max && N <= dim_max && K <= dim_max && batch <= INT32_MAX,
              entry, ": M, N, K must be <= ", dim_max, " and batch <= ", INT32_MAX,
              " (got M=", M, " N=", N, " K=", K, " batch=", batch, ")");
  const int64_t cols = (K / 32 + 7) / 8 * 8;
  auto check_scale = [&](const aiter_tensor_t& s, int64_t rows, const char* name) {
    AITER_CHECK(s.dtype() == AITER_DTYPE_fp8_e8m0 || s.dtype() == AITER_DTYPE_u8,
                entry, ": ", name, " must be e8m0 or uint8, got ", AiterDtype_to_str(s.dtype()));
    AITER_CHECK(s.dim() == 2 || (s.dim() == 3 && s.size(0) == batch),
                entry, ": ", name, " must be 2D or [batch, rows, cols]");
    AITER_CHECK(s.dim() == 3 || s.size(0) % batch == 0,
                entry, ": ", name, " rows are not divisible by batch");
    const int64_t r = s.dim() == 3 ? s.size(1) : s.size(0) / batch;
    AITER_CHECK(s.size(-1) == cols, entry, ": ", name, " must have K/32 padded to 8 = ",
                cols, " columns (got ", s.size(-1), ")");
    AITER_CHECK(r >= (rows + 31) / 32 * 32 && r % 32 == 0, entry, ": ", name, " needs >= ",
                (rows + 31) / 32 * 32, " rows per batch, a multiple of 32 (got ", r, ")");
    AITER_CHECK(r <= INT32_MAX, entry, ": ", name, " must have <= ", INT32_MAX,
                " rows per batch (got ", r, ")");
  };
  check_scale(x_scale, M, "x_scale");
  check_scale(w_scale, N, "w_scale");
  if (workspace.has_value())
  {
    AITER_CHECK(workspace->is_gpu() && workspace->device_id == XQ.device_id,
                entry, ": workspace device ", workspace->device_id,
                " must match input device ", XQ.device_id);
  }

  const auto &info = opus_get_arch_info();
  if (info.arch == OpusGfxArch::Gfx950)
  {
#ifdef OPUS_BUILD_HAS_GFX950
    opus_a4w4_bpreshuffle_kid_dispatch_gfx950(kid, Y.dtype() == AITER_DTYPE_fp16)(
        XQ, WQ, Y, x_scale, w_scale, workspace, split_k);
    return;
#else
    AITER_CHECK(false, entry, ": module was not built with gfx950 support for current device ",
                info.dev);
#endif
  }
  AITER_CHECK(false, "no registered kernel for OPUS a4w4 bpreshuffle on device ", info.dev,
              " with gcnArchName='", info.name, "'");
}

// ---- FP8 blockscale grouped GEMMs (gfx950, pre-built .co images of gen_co/gfx950/a8w8_blockscale_grouped) ----
static void opus_check_same_device(const char* entry, const aiter_tensor_t &XQ,
                                   std::initializer_list<const aiter_tensor_t*> tensors)
{
  for (const auto* t : tensors)
    AITER_CHECK(t->is_gpu() && t->device_id == XQ.device_id, entry,
                ": all tensors must be on the device of XQ (", XQ.device_id, ")");
}

// A request the grouped kernels take meets cond. One that does not is still valid: nothing is launched and the
// status tells the caller to run its backup; strict (a caller with no backup) throws the reason instead.
#define OPUS_A8W8_BS_GROUPED_TAKES(cond, status, ...) \
  do                                                  \
  {                                                   \
    if (!(cond)) [[unlikely]]                         \
    {                                                 \
      AITER_CHECK(!strict, entry, __VA_ARGS__);       \
      return status;                                  \
    }                                                 \
  } while (0)

#ifdef OPUS_BUILD_HAS_GFX950
struct OpusA8W8BsGroupedKid
{
  int kid, b_m, b_n;
  const char* name;
};

static constexpr OpusA8W8BsGroupedKid opus_a8w8_bs_m_grouped_kids[] = {
    OPUS_A8W8_BLOCKSCALE_M_GROUPED_KID_TABLE{-1, 0, 0, nullptr}};
static constexpr OpusA8W8BsGroupedKid opus_a8w8_bs_k_grouped_kids[] = {
    OPUS_A8W8_BLOCKSCALE_K_GROUPED_KID_TABLE{-1, 0, 0, nullptr}};

static const OpusA8W8BsGroupedKid&
opus_a8w8_bs_grouped_find_kid(const char* entry, const OpusA8W8BsGroupedKid* kids, int kid)
{
  const OpusA8W8BsGroupedKid* k = kids;
  while (k->name != nullptr && k->kid != kid)
    ++k;
  AITER_CHECK(k->name != nullptr, entry, ": unknown kid ", kid, " (or its images are not built)");
  return *k;
}

static bool opus_is_e8m0(const aiter_tensor_t& t)
{
  return t.dtype() == AITER_DTYPE_fp8_e8m0 || t.dtype() == AITER_DTYPE_u8;
}

// Two elements of an output at one address (an expanded tensor, rows closer than their width): every element is
// written on its own. Taken from the smallest stride up, every dimension must step past the extent of the ones
// before it, as it does in any slice, transpose or permutation of a dense tensor.
static bool opus_self_overlapping(const aiter_tensor_t& t)
{
  if (t.numel() == 0)
    return false;
  int64_t stride[8], size[8];   // the dimensions of more than one element, by stride
  int n = 0;
  for (int i = 0; i < t.dim(); ++i)
  {
    if (t.size(i) <= 1)
      continue;
    int j = n++;
    for (; j > 0 && stride[j - 1] > t.stride(i); --j)
    {
      stride[j] = stride[j - 1];
      size[j] = size[j - 1];
    }
    stride[j] = t.stride(i);
    size[j] = t.size(i);
  }
  int64_t extent = 0;
  for (int i = 0; i < n; ++i)
  {
    if (stride[i] <= extent)
      return true;
    extent += (size[i] - 1) * stride[i];
  }
  return false;
}

// The pitch between the rows of a scale the kernels read as rows of cols contiguous blocks, or -1 when it is
// not stored that way. A dimension of one block has no storage order, so its stride is not looked at: one row
// has the pitch of its length, as x_scale [M, 1] (K = 128) has however it is strided.
static int64_t opus_scale_row_pitch(int64_t rows, int64_t cols, int64_t row_stride, int64_t col_stride)
{
  if (cols > 1 && col_stride != 1)
    return -1;
  if (rows <= 1)
    return cols;
  return row_stride >= cols ? row_stride : -1;
}
#endif

// FP8 blockscale M-grouped GEMM (DeepGEMM m_grouped, fwd NT / dgrad NN): E8M0 x_scale 1x128 (storage
// [ceil(K/128), M]), w_scale 128x128; 256-row tiles, any K >= 1.
int opus_gemm_a8w8_blockscale_grouped_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &group,
    aiter_tensor_t &workspace,
    int kid,
    bool masked,
    bool strict)
{
  aiter_detail::g_aiter_can_throw = true;
  const char* entry = "opus_gemm_a8w8_blockscale_grouped_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  opus_check_same_device(entry, XQ, {&group, &workspace});
#ifdef OPUS_BUILD_HAS_GFX950
  OPUS_A8W8_BS_GROUPED_TAKES(opus_get_gfx_arch() == OpusGfxArch::Gfx950, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_DEVICE,
                             ": gfx950 only");
  const OpusA8W8BsGroupedKid& k = opus_a8w8_bs_grouped_find_kid(entry, opus_a8w8_bs_m_grouped_kids, kid);

  // An invalid request throws.
  AITER_CHECK(XQ.dtype() == AITER_DTYPE_fp8 && WQ.dtype() == AITER_DTYPE_fp8 &&
                  Y.dtype() == AITER_DTYPE_bf16 && opus_is_e8m0(x_scale) && opus_is_e8m0(w_scale),
              entry, ": XQ and WQ must be fp8, Y bf16, the scales E8M0 (one byte)");
  AITER_CHECK(group.dtype() == AITER_DTYPE_i32 && group.dim() == 1, entry,
              ": the group tensor must be a 1-D int32 tensor");
  const int rank = masked ? 3 : 2;
  AITER_CHECK(XQ.dim() == rank && Y.dim() == rank && x_scale.dim() == rank && WQ.dim() == 3 &&
                  w_scale.dim() == 3,
              entry,
              masked ? ": masked needs XQ [G, max_m, K], WQ [G, N, K], Y [G, max_m, N] and their scales"
                     : ": contiguous needs XQ [M, K], WQ [G, N, K], Y [M, N] and their scales");
  const int64_t G = WQ.size(0), N = WQ.size(1), K = WQ.size(2);
  const int64_t M = XQ.size(-2);
  // one scale per 128 columns of K and of N; the last block of either can be partial
  const int64_t n128 = N / 128 + (N % 128 != 0), k128 = K / 128 + (K % 128 != 0);
  AITER_CHECK(XQ.size(-1) == K && Y.size(-2) == M && Y.size(-1) == N &&
                  (!masked || (XQ.size(0) == G && Y.size(0) == G && x_scale.size(0) == G)),
              entry, ": shapes of XQ / WQ / Y do not match");
  AITER_CHECK(x_scale.size(-2) == M && x_scale.size(-1) == k128 && w_scale.size(0) == G &&
                  w_scale.size(1) == n128 && w_scale.size(2) == k128,
              entry, ": x_scale must be [", masked ? "G, max_m" : "M",
              ", ceil(K/128)], w_scale [G, ceil(N/128), ceil(K/128)]");
  AITER_CHECK(group.size(0) == (masked ? G : M), entry, ": the group tensor must have ",
              masked ? "G" : "M", " entries");
  const int64_t lda = XQ.stride(-2), ldc = Y.stride(-2);
  const int64_t a_batch = masked ? XQ.stride(0) : 0, c_batch = masked ? Y.stride(0) : 0;
  const int64_t sfa_batch = masked ? x_scale.stride(0) : 0;
  AITER_CHECK(!opus_self_overlapping(Y), entry, ": elements of Y overlap (e.g. an expanded Y)");
  if (M == 0 || N == 0 || G == 0)
    return OPUS_A8W8_BS_GROUPED_LAUNCHED;

  // The request is valid. What the kernels do not take launches nothing (strict: throws).
  // Shape: any K of at least one column (the last K tile is cut at K); K = 0 has no K tile to launch.
  OPUS_A8W8_BS_GROUPED_TAKES(K > 0, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_SHAPE, ": K=", K, " has no column");
  // Contiguous: the plan kernel keeps OPUS_A8W8_BS_M_GROUPED_PLAN_MAX_GROUPS groups and scans grouped_layout
  // with 32-bit row indices up to M + UNROLL * THREADS.
  OPUS_A8W8_BS_GROUPED_TAKES(
      masked || (G <= OPUS_A8W8_BS_M_GROUPED_PLAN_MAX_GROUPS &&
                 M <= INT_MAX - OPUS_A8W8_BS_M_GROUPED_PLAN_UNROLL * OPUS_A8W8_BS_M_GROUPED_PLAN_THREADS),
      OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS, ": contiguous G=", G, " M=", M, " exceed the plan kernel's ",
      OPUS_A8W8_BS_M_GROUPED_PLAN_MAX_GROUPS, " groups or its 32-bit row indices");
  AITER_CHECK(masked || (workspace.dtype() == AITER_DTYPE_i32 && workspace.dim() == 1 &&
                         workspace.stride(0) == 1 && workspace.size(0) >= 2 * G),
              entry, ": contiguous needs an int32 workspace of 2 G entries");

  // Layout. The group tensor contiguous; B K-contiguous [G, N, K] (NT) or N-contiguous [G, K, N] (NN) and its
  // scale likewise; the rows of XQ / Y contiguous; x_scale M-contiguous.
  OPUS_A8W8_BS_GROUPED_TAKES(group.stride(0) == 1, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
                             ": the group tensor must be contiguous");
  const bool b_t = !(WQ.stride(2) == 1 && WQ.stride(1) >= K);
  OPUS_A8W8_BS_GROUPED_TAKES(!b_t || (WQ.stride(1) == 1 && WQ.stride(2) >= N),
                             OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
                             ": WQ must be K-contiguous [G, N, K] or N-contiguous [G, K, N]");
  const int64_t ldb = b_t ? WQ.stride(2) : WQ.stride(1);
  const int64_t ldsfb = b_t ? opus_scale_row_pitch(k128, n128, w_scale.stride(2), w_scale.stride(1))
                            : opus_scale_row_pitch(n128, k128, w_scale.stride(1), w_scale.stride(2));
  OPUS_A8W8_BS_GROUPED_TAKES(
      ldsfb > 0, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
      ": w_scale must have the layout of WQ ([G, ceil(N/128), ceil(K/128)] or [G, ceil(K/128), ceil(N/128)])");
  OPUS_A8W8_BS_GROUPED_TAKES(XQ.stride(-1) == 1 && lda >= K && Y.stride(-1) == 1 && ldc >= N,
                             OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT, ": XQ and Y rows must be contiguous");
  const int64_t ldsfa = opus_scale_row_pitch(k128, M, x_scale.stride(-1), x_scale.stride(-2));
  OPUS_A8W8_BS_GROUPED_TAKES(
      ldsfa > 0, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
      ": x_scale must be M-contiguous (storage [ceil(K/128), M], e.g. per_1x128 quant with transpose_scale)");
  // Bounds. The kernel keeps a group of B, its scales, a batch of x_scale and the pitches in 32-bit ints. The
  // groups of w_scale may overlap (stride(0) 0: one broadcast scale); a group's range is its shape's.
  OPUS_A8W8_BS_GROUPED_TAKES(
      (b_t ? K : N) <= INT_MAX / ldb && (b_t ? k128 : n128) <= INT_MAX / ldsfb &&
          w_scale.stride(0) <= INT_MAX && k128 <= INT_MAX / ldsfa && sfa_batch <= INT_MAX &&
          lda <= INT_MAX / 256 && ldc <= INT_MAX / (256 * 2) && M <= INT_MAX,
      OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS,
      ": a group of XQ / WQ / Y / scales exceeds the kernel's 32-bit offsets");
  // Each nonempty group takes one tile plus (rows - 1) / 256 more. At most min(G, M) are nonempty.
  const int64_t tiles_n = (N + k.b_n - 1) / k.b_n;
  const int64_t nonempty = std::min(G, M);
  const int64_t slots = masked ? G * ((M + 255) / 256) : nonempty + (M - nonempty) / 256;
  OPUS_A8W8_BS_GROUPED_TAKES(slots <= INT_MAX / tiles_n, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS,
                             ": grid too large");

  opus_gemm_a8w8_blockscale_grouped_kargs_gfx950 kargs{};
  kargs.ptr_a = XQ.data_ptr();
  kargs.ptr_b = WQ.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  int* const ws = static_cast<int*>(workspace.data_ptr());
  kargs.ptr_rows = masked ? static_cast<const int*>(group.data_ptr()) : ws;
  kargs.ptr_first = masked ? nullptr : ws + G;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_b_group = WQ.stride(0);
  kargs.stride_a_batch = a_batch;
  kargs.stride_c_batch = c_batch;
  kargs.m = static_cast<int>(M);
  kargs.n = static_cast<int>(N);
  kargs.k = static_cast<int>(K);
  kargs.stride_a = static_cast<int>(lda);
  kargs.stride_b = static_cast<int>(ldb);
  kargs.stride_c = static_cast<int>(ldc);
  kargs.stride_sfa = static_cast<int>(ldsfa);
  kargs.stride_sfa_batch = static_cast<int>(sfa_batch);
  kargs.stride_sfb = static_cast<int>(ldsfb);
  kargs.stride_sfb_group = static_cast<int>(w_scale.stride(0));
  kargs.groups = static_cast<int>(G);

  const std::string symbol = std::string(k.name) + (b_t ? "_nn" : "_nt");
  const std::string image = symbol + ".co";
  const hipStream_t stream = aiter::getCurrentHIPStream();
  if (!masked) {   // the rows / first row of every group of grouped_layout
    opus_gemm_a8w8_blockscale_m_grouped_plan_kargs_gfx950 plan{};
    plan.layout = static_cast<const int*>(group.data_ptr());
    plan.rows = ws;
    plan.first = ws + G;
    plan.m = static_cast<int>(M);
    plan.groups = static_cast<int>(G);
    opus_co_launch_gfx950<sizeof(plan)>(
        opus_gfx950_co::co_kernel(symbol + "_plan", image, OPUS_A8W8_BLOCKSCALE_GROUPED_CO_DIR), dim3(1),
        dim3(OPUS_A8W8_BS_M_GROUPED_PLAN_THREADS), plan, stream);
  }
  opus_co_launch_gfx950<sizeof(kargs)>(
      opus_gfx950_co::co_kernel(symbol, image, OPUS_A8W8_BLOCKSCALE_GROUPED_CO_DIR),
      dim3(static_cast<unsigned>(slots * tiles_n), 1, 1), dim3(256), kargs, stream);
  return OPUS_A8W8_BS_GROUPED_LAUNCHED;
#else
  AITER_CHECK(!strict, entry, ": the module was built without gfx950");
  return OPUS_A8W8_BS_GROUPED_UNSUPPORTED_DEVICE;
#endif
}

// FP8 blockscale K-grouped GEMM (DeepGEMM k_grouped, wgrad TN): E8M0 scales 128x1 along the rows.
int opus_gemm_a8w8_blockscale_k_grouped_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &grouped_layout,
    std::optional<aiter_tensor_t> C,
    aiter_tensor_t &workspace,
    int kid,
    int seg_len,
    bool pad,
    bool strict)
{
  aiter_detail::g_aiter_can_throw = true;
  const char* entry = "opus_gemm_a8w8_blockscale_k_grouped_launch";
  opus_check_a8_family_tensors(entry, XQ, WQ, Y);
  opus_check_a8_scale_devices(entry, XQ, x_scale, w_scale);
  opus_check_same_device(entry, XQ, {&grouped_layout, &workspace});
  if (C)
    opus_check_same_device(entry, XQ, {&*C});
#ifdef OPUS_BUILD_HAS_GFX950
  OPUS_A8W8_BS_GROUPED_TAKES(opus_get_gfx_arch() == OpusGfxArch::Gfx950, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_DEVICE,
                             ": gfx950 only");
  const OpusA8W8BsGroupedKid& k = opus_a8w8_bs_grouped_find_kid(entry, opus_a8w8_bs_k_grouped_kids, kid);

  // An invalid request throws.
  const bool f32 = Y.dtype() == AITER_DTYPE_fp32;
  AITER_CHECK(XQ.dtype() == AITER_DTYPE_fp8 && WQ.dtype() == AITER_DTYPE_fp8 &&
                  (f32 || Y.dtype() == AITER_DTYPE_bf16) && opus_is_e8m0(x_scale) && opus_is_e8m0(w_scale),
              entry, ": XQ and WQ must be fp8, Y fp32 or bf16, the scales E8M0 (one byte)");
  AITER_CHECK(f32 || (!C && seg_len <= 0), entry,
              ": bf16 Y supports neither C nor a split (seg_len <= 0)");
  AITER_CHECK(grouped_layout.dtype() == AITER_DTYPE_i32 && grouped_layout.dim() == 1, entry,
              ": grouped_layout must be a 1-D int32 tensor");
  AITER_CHECK(workspace.dtype() == AITER_DTYPE_i32 && workspace.dim() == 1 &&
                  workspace.stride(0) == 1,
              entry, ": workspace must be a contiguous 1-D int32 tensor");
  AITER_CHECK(XQ.dim() == 2 && WQ.dim() == 2 && Y.dim() == 3 && x_scale.dim() == 2 && w_scale.dim() == 2,
              entry, ": needs XQ [R, M], WQ [R, N], Y [G, M, N], x_scale [S, M], w_scale [S, N]");
  const int64_t R = XQ.size(0), M = XQ.size(1), N = WQ.size(1), G = Y.size(0);
  const int64_t S = x_scale.size(0);
  AITER_CHECK(WQ.size(0) == R && Y.size(1) == M && Y.size(2) == N && grouped_layout.size(0) == G, entry,
              ": shapes of XQ / WQ / Y / grouped_layout do not match");
  AITER_CHECK(x_scale.size(1) == M && w_scale.size(0) == S && w_scale.size(1) == N,
              entry, ": scales must have shapes [S, M] and [S, N] with the same S");
  AITER_CHECK(!pad || (R % OPUS_A8W8_BS_GROUP_ALIGN == 0 && S == R / OPUS_A8W8_BS_GROUP_ALIGN),
              entry, ": pad=True requires R to be a multiple of 128 and S = R / 128");
  if (C)
    AITER_CHECK(C->dtype() == Y.dtype() && C->dim() == 3 && C->size(0) == G &&
                    C->size(1) == M && C->size(2) == N,
                entry, ": C must have the dtype and shape of Y");
  AITER_CHECK(seg_len <= 0 || seg_len % OPUS_A8W8_BS_GROUP_ALIGN == 0, entry, ": seg_len=", seg_len,
              " must be a multiple of ", OPUS_A8W8_BS_GROUP_ALIGN);
  const int64_t lda = XQ.stride(0), ldb = WQ.stride(0), ldc = Y.stride(1);
  const int64_t ldsfa = x_scale.stride(0), ldsfb = w_scale.stride(0);
  AITER_CHECK(!opus_self_overlapping(Y), entry, ": elements of Y overlap (e.g. an expanded Y)");
  if (M == 0 || N == 0 || G == 0)
    return OPUS_A8W8_BS_GROUPED_LAUNCHED;

  // The request is valid. What the kernels do not take launches nothing (strict: throws).
  // Layout: grouped_layout contiguous; XQ, WQ, the scales and the matrices of Y row-major; C as Y.
  OPUS_A8W8_BS_GROUPED_TAKES(grouped_layout.stride(0) == 1, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
                             ": grouped_layout must be contiguous");
  OPUS_A8W8_BS_GROUPED_TAKES(
      XQ.stride(1) == 1 && lda >= M && WQ.stride(1) == 1 && ldb >= N && x_scale.stride(1) == 1 &&
          ldsfa >= M && w_scale.stride(1) == 1 && ldsfb >= N && Y.stride(2) == 1 && ldc >= N,
      OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT,
      ": XQ, WQ, the scales and the matrices of Y must be row-major");
  OPUS_A8W8_BS_GROUPED_TAKES(!C || ((G == 1 || C->stride(0) == Y.stride(0)) && C->stride(1) == Y.stride(1) &&
                                    C->stride(2) == Y.stride(2)),
                             OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT, ": C must have the strides of Y");
  // Bounds. A segment is addressed with 32-bit byte offsets: at most max_rows rows (the plan kernel traps past it).
  const int64_t max_rows = INT_MAX / std::max(lda, ldb) - 128;
  OPUS_A8W8_BS_GROUPED_TAKES(
      R <= INT_MAX && max_rows >= OPUS_A8W8_BS_GROUP_ALIGN && ldc <= INT_MAX / (256 * 4) &&
          std::max<int64_t>(S, 1) <= INT_MAX / std::max(ldsfa, ldsfb) && (seg_len <= 0 || seg_len <= max_rows),
      OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS, ": seg_len=", seg_len,
      " exceeds the kernel's 32-bit offsets (at most ", max_rows, " rows)");

  const int64_t tiles_m = (M + k.b_m - 1) / k.b_m, tiles_n = (N + k.b_n - 1) / k.b_n;
  const int64_t tiles = tiles_m * tiles_n;
  const int64_t full_items = seg_len > 0 ? R / seg_len : 0;
  const int64_t items = full_items + G;
  OPUS_A8W8_BS_GROUPED_TAKES(items <= INT_MAX / tiles && items <= INT_MAX / OPUS_A8W8_BS_K_GROUPED_ITEM_INTS,
                             OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS, ": grid too large");
  // The plan table packs a segment's index and its group's segment count (<= full_items + 1) in 16 bits each.
  OPUS_A8W8_BS_GROUPED_TAKES(full_items < 65535, OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS, ": seg_len=", seg_len,
                             " splits R=", R, " into ", full_items, " segments, at most 65534");
  const int64_t table_size = OPUS_A8W8_BS_K_GROUPED_ITEM_INTS * items;
  const int64_t turn_count = full_items > 0 ? G * tiles : 0;
  AITER_CHECK(workspace.size(0) >= table_size + turn_count, entry, ": workspace needs ",
              table_size + turn_count, " int32 entries, got ", workspace.size(0));

  int* const ws = static_cast<int*>(workspace.data_ptr());
  opus_gemm_a8w8_blockscale_k_grouped_plan_kargs_gfx950 plan{};
  plan.grouped_layout = static_cast<const int*>(grouped_layout.data_ptr());
  plan.table = ws;
  plan.turn = ws + table_size;
  plan.groups = static_cast<int>(G);
  plan.seg_len = std::max(seg_len, 0);
  plan.rows = static_cast<int>(R);
  plan.full_items = static_cast<int>(full_items);
  plan.turn_count = static_cast<int>(turn_count);
  plan.max_rows = static_cast<int>(std::min<int64_t>(max_rows, INT_MAX));
  plan.scale_rows = static_cast<int>(S);
  plan.pad = pad;

  opus_gemm_a8w8_blockscale_k_grouped_kargs_gfx950 kargs{};
  kargs.ptr_a = XQ.data_ptr();
  kargs.ptr_b = WQ.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  kargs.ptr_src = C ? C->data_ptr() : nullptr;
  kargs.table = ws;
  kargs.turn = plan.turn;
  kargs.ptr_sfa = x_scale.data_ptr();
  kargs.ptr_sfb = w_scale.data_ptr();
  kargs.stride_c_group = Y.stride(0);
  kargs.m = static_cast<int>(M);
  kargs.n = static_cast<int>(N);
  kargs.stride_a = static_cast<int>(lda);
  kargs.stride_b = static_cast<int>(ldb);
  kargs.stride_c = static_cast<int>(ldc);
  kargs.stride_sfa = static_cast<int>(ldsfa);
  kargs.stride_sfb = static_cast<int>(ldsfb);
  kargs.write_empty = !(C && C->data_ptr() == Y.data_ptr());

  const std::string symbol = std::string(k.name) + (f32 ? "_tn_f32" : "_tn");
  const std::string image = symbol + ".co";
  const hipStream_t stream = aiter::getCurrentHIPStream();
  opus_co_launch_gfx950<sizeof(plan)>(
      opus_gfx950_co::co_kernel(symbol + "_plan", image, OPUS_A8W8_BLOCKSCALE_GROUPED_CO_DIR), dim3(1),
      dim3(OPUS_A8W8_BS_K_GROUPED_PLAN_THREADS), plan, stream);
  opus_co_launch_gfx950<sizeof(kargs)>(
      opus_gfx950_co::co_kernel(symbol, image, OPUS_A8W8_BLOCKSCALE_GROUPED_CO_DIR),
      dim3(static_cast<unsigned>(items * tiles)), dim3(256), kargs, stream);
  return OPUS_A8W8_BS_GROUPED_LAUNCHED;
#else
  AITER_CHECK(!strict, entry, ": the module was built without gfx950");
  return OPUS_A8W8_BS_GROUPED_UNSUPPORTED_DEVICE;
#endif
}

#undef OPUS_A8W8_BS_GROUPED_TAKES

#endif // !__HIP_DEVICE_COMPILE__
