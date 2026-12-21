// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

// Host entries of the gfx950 grouped GEMMs (pre-built .co images); all shape / stride checks live here.
#ifndef __HIP_DEVICE_COMPILE__

#include "opus_gemm_arch.cuh"                      // opus_get_gfx_arch
#include "opus_build_archs.h"                      // OPUS_BUILD_HAS_GFX950
#include "opus_gemm_grouped.h"

#include <algorithm>
#include <climits>
#include <string>
#ifdef OPUS_BUILD_HAS_GFX950
#include "gfx950/opus_co_launch_gfx950.cuh"
#include "gfx950/opus_gemm_traits_a16w16_grouped_gfx950.cuh"
#include "opus_gemm_a16w16_grouped_kid_table.h"    // generated gfx950 grouped kid tables
#include "gfx950/opus_gemm_traits_a4w4_mxfp4_tn_k_grouped_gfx950.cuh"
#include "opus_gemm_a4w4_grouped_kid_table.h"      // generated gfx950 MXFP4 grouped kid table
#endif

namespace {

// Device, current device and gfx950 checks shared by both entries.
void check_devices(const char* entry, std::initializer_list<const aiter_tensor_t*> tensors)
{
  const aiter_tensor_t& first = **tensors.begin();
  for (const auto* t : tensors)
  {
    AITER_CHECK(t->is_gpu(), entry, ": all tensors must be GPU tensors");
    AITER_CHECK(t->device_id == first.device_id, entry, ": all tensors must be on device ",
                first.device_id);
  }
  int current_device = -1;
  HIP_CALL(hipGetDevice(&current_device));
  AITER_CHECK(current_device == first.device_id, entry, ": current HIP device ", current_device,
              " does not match tensor device ", first.device_id);
}

#ifdef OPUS_BUILD_HAS_GFX950
struct GroupedKid
{
  int kid, b_m, b_n;
  const char* name;
};

const GroupedKid& find_kid(const char* entry, const GroupedKid* kids, int kid)
{
  const GroupedKid* k = kids;
  while (k->name != nullptr && k->kid != kid)
    ++k;
  AITER_CHECK(k->name != nullptr, entry, ": unknown kid ", kid, " (or its images are not built)");
  return *k;
}

constexpr GroupedKid m_grouped_kids[] = {OPUS_A16W16_M_GROUPED_KID_TABLE{-1, 0, 0, nullptr}};
constexpr GroupedKid k_grouped_kids[] = {OPUS_A16W16_K_GROUPED_KID_TABLE{-1, 0, 0, nullptr}};

// The kernels copy 4 bytes at a time: with an odd number of contiguous elements per row, the copy holding
// an operand's last element takes the 2 bytes after it too (never used). They are in the page of the last
// element unless the operand ends on a page boundary; then the device allocation has to go on past it.
// elements: from the base of t to the end of its last row; contiguous: the elements of a row.
bool ends_at_allocation(const aiter_tensor_t& t, int64_t elements, int64_t contiguous)
{
  const uintptr_t end = reinterpret_cast<uintptr_t>(t.data_ptr()) + static_cast<uintptr_t>(elements * 2);
  if (contiguous % 2 == 0 || end % 4096 != 0)
    return false;
  hipDeviceptr_t base = nullptr;
  size_t bytes = 0;
  return !(hipMemGetAddressRange(&base, &bytes, t.data_ptr()) == hipSuccess &&
           end < reinterpret_cast<uintptr_t>(base) + bytes);
}
#endif

#ifdef OPUS_BUILD_HAS_GFX950
struct OpusA4W4KGroupedKid
{
  int kid, b_m, b_n;
  const char* name;
};

constexpr OpusA4W4KGroupedKid opus_a4w4_k_grouped_kids[] = {
    OPUS_A4W4_K_GROUPED_KID_TABLE{-1, 0, 0, nullptr}};

const OpusA4W4KGroupedKid& opus_a4w4_k_grouped_find_kid(const char* entry, int kid)
{
  AITER_CHECK(opus_get_gfx_arch() == OpusGfxArch::Gfx950, entry, ": gfx950 only");
  const OpusA4W4KGroupedKid* k = opus_a4w4_k_grouped_kids;
  while (k->name != nullptr && k->kid != kid)
    ++k;
  AITER_CHECK(k->name != nullptr, entry, ": unknown kid ", kid, " (or its images are not built)");
  return *k;
}
#endif

// A valid request outside the native contract: nothing is launched, the caller runs its backup.
#define OPUS_GROUPED_UNSUPPORTED_IF(cond, status) \
  do                                              \
  {                                               \
    if (cond)                                     \
      return status;                              \
  } while (0)

} // namespace

// M-grouped GEMM (DeepGEMM m_grouped): group = grouped_layout [M] (contiguous, plan kernel -> workspace [2 G])
// or masked_m [G] (masked).
int opus_gemm_a16w16_grouped_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &group,
    aiter_tensor_t &workspace,
    int kid,
    bool masked)
{
  aiter_detail::g_aiter_can_throw = true;
  const char* entry = "opus_gemm_a16w16_grouped_launch";
  check_devices(entry, {&XQ, &WQ, &Y, &group, &workspace});
#ifdef OPUS_BUILD_HAS_GFX950
  OPUS_GROUPED_UNSUPPORTED_IF(opus_get_gfx_arch() != OpusGfxArch::Gfx950, OPUS_GROUPED_UNSUPPORTED_DEVICE);
  const GroupedKid& k = find_kid(entry, m_grouped_kids, kid);

  AITER_CHECK(XQ.dtype() == AITER_DTYPE_bf16 && WQ.dtype() == AITER_DTYPE_bf16 &&
                  Y.dtype() == AITER_DTYPE_bf16,
              entry, ": XQ, WQ and Y must be bf16");
  AITER_CHECK(group.dtype() == AITER_DTYPE_i32 && group.dim() == 1 && group.stride(0) == 1,
              entry, ": the group tensor must be a contiguous 1-D int32 tensor");
  const int rank = masked ? 3 : 2;
  AITER_CHECK(XQ.dim() == rank && Y.dim() == rank && WQ.dim() == 3, entry,
              masked ? ": masked needs XQ [G, max_m, K], WQ [G, N, K], Y [G, max_m, N]"
                     : ": contiguous needs XQ [M, K], WQ [G, N, K], Y [M, N]");
  const int64_t G = WQ.size(0), N = WQ.size(1), K = WQ.size(2);
  const int64_t M = XQ.size(-2);
  AITER_CHECK(XQ.size(-1) == K && Y.size(-2) == M && Y.size(-1) == N &&
                  (!masked || (XQ.size(0) == G && Y.size(0) == G)),
              entry, ": shapes of XQ / WQ / Y do not match");
  AITER_CHECK(group.size(0) == (masked ? G : M), entry, ": the group tensor must have ",
              masked ? "G" : "M", " entries");
  if (M == 0 || N == 0 || G == 0)
    return OPUS_GROUPED_LAUNCHED;
  // contiguous: the plan kernel scans the rows a step of OPUS_M_GROUPED_PLAN_UNROLL *
  // OPUS_M_GROUPED_PLAN_THREADS at a time with an int row index, and keeps OPUS_M_GROUPED_PLAN_MAX_GROUPS groups.
  constexpr int M_PLAN_MAX = INT_MAX - OPUS_M_GROUPED_PLAN_UNROLL * OPUS_M_GROUPED_PLAN_THREADS;
  OPUS_GROUPED_UNSUPPORTED_IF(!masked && (M > M_PLAN_MAX || G > OPUS_M_GROUPED_PLAN_MAX_GROUPS),
                              OPUS_GROUPED_UNSUPPORTED_BOUNDS);
  const int64_t lda = XQ.stride(-2), ldc = Y.stride(-2);
  const int64_t a_batch = masked ? XQ.stride(0) : 0, c_batch = masked ? Y.stride(0) : 0;
  // Invalid: rows or groups of Y that overlap (e.g. an expanded Y), every row is written on its own.
  AITER_CHECK(M == 1 || Y.stride(-1) != 1 || ldc >= N, entry, ": the rows of Y overlap (Y row pitch < N)");
  AITER_CHECK(!masked || G == 1 || Y.stride(-1) != 1 || c_batch >= M * ldc, entry,
              ": the groups of a masked Y overlap (Y.stride(0) < max_m * Y.stride(1))");

  // The request is valid; what the kernels do not take returns a status, nothing launched.
  // Shape: any K >= 1. The kernel walks ceil(K / 64) K tiles, at least two, and cuts the last one at K.
  OPUS_GROUPED_UNSUPPORTED_IF(K < 1, OPUS_GROUPED_UNSUPPORTED_SHAPE);
  const int64_t k_tiles = std::max<int64_t>(2, (K + 63) / 64);
  AITER_CHECK(masked || (workspace.dtype() == AITER_DTYPE_i32 && workspace.dim() == 1 &&
                         workspace.stride(0) == 1 && workspace.size(0) >= 2 * G),
              entry, ": contiguous needs an int32 workspace of 2 G entries");

  // Layout. B: K-contiguous [G, N, K] (NT) or N-contiguous [G, K, N] (NN); rows of XQ / Y contiguous. XQ and
  // WQ are read as stored (any row pitch, any element-aligned base); Y: 16-byte aligned base.
  const bool b_t = !(WQ.stride(2) == 1 && WQ.stride(1) >= K);
  OPUS_GROUPED_UNSUPPORTED_IF(b_t && !(WQ.stride(1) == 1 && WQ.stride(2) >= N), OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  const int64_t ldb = b_t ? WQ.stride(2) : WQ.stride(1);
  OPUS_GROUPED_UNSUPPORTED_IF(!(XQ.stride(-1) == 1 && lda >= K && Y.stride(-1) == 1 && ldc >= N),
                              OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  OPUS_GROUPED_UNSUPPORTED_IF(reinterpret_cast<uintptr_t>(Y.data_ptr()) % 16 != 0 ||
                                  reinterpret_cast<uintptr_t>(XQ.data_ptr()) % 2 != 0 ||
                                  reinterpret_cast<uintptr_t>(WQ.data_ptr()) % 2 != 0,
                              OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  // An operand with an odd number of contiguous elements per row that ends its device allocation on a page
  // boundary (see ends_at_allocation).
  OPUS_GROUPED_UNSUPPORTED_IF(
      ends_at_allocation(XQ, (masked ? (G - 1) * a_batch : 0) + (M - 1) * lda + K, K) ||
          ends_at_allocation(WQ, (G - 1) * WQ.stride(0) + (b_t ? (K - 1) * ldb + N : (N - 1) * ldb + K),
                             b_t ? N : K),
      OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  // The kernel addresses a tile of A / C (<= 256 rows) and a group of B with 32-bit byte offsets (bf16: 2
  // bytes), and keeps the shape and the batch strides of A / C in 32-bit ints. A C tile under 2^31 bytes
  // also keeps the kernel's out-of-range store offset (2^31 bytes) outside the tile. Offsets of A / B reach
  // the end of the last K tile: one K tile past the last row stored [rows, K], k_tiles rows stored [K, N].
  constexpr int64_t ELEM = 2;
  OPUS_GROUPED_UNSUPPORTED_IF(
      !(M <= INT_MAX && N <= INT_MAX && K <= INT_MAX && a_batch <= INT_MAX && c_batch <= INT_MAX &&
        lda <= (INT_MAX / ELEM - 64) / 256 && ldc <= INT_MAX / (256 * ELEM) &&
        ldb <= (b_t ? INT_MAX / (k_tiles * 64 * ELEM) : (INT_MAX / ELEM - 64) / N)),
      OPUS_GROUPED_UNSUPPORTED_BOUNDS);

  opus_gemm_a16w16_grouped_kargs_gfx950 kargs{};
  kargs.ptr_a = XQ.data_ptr();
  kargs.ptr_b = WQ.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  int* const ws = static_cast<int*>(workspace.data_ptr());
  kargs.ptr_rows = masked ? static_cast<const int*>(group.data_ptr()) : ws;
  kargs.ptr_first = masked ? nullptr : ws + G;
  kargs.groups = static_cast<int>(G);
  kargs.stride_b_group = WQ.stride(0);
  kargs.m = static_cast<int>(M);
  kargs.n = static_cast<int>(N);
  kargs.k = static_cast<int>(K);
  kargs.stride_a = static_cast<int>(lda);
  kargs.stride_b = static_cast<int>(ldb);
  kargs.stride_c = static_cast<int>(ldc);
  kargs.stride_a_batch = static_cast<int>(a_batch);
  kargs.stride_c_batch = static_cast<int>(c_batch);

  // Grid: an upper bound of the tiles (ceil(rows / 256) per group) x N tiles; extra blocks exit.
  // contiguous: a nonempty group takes one tile plus (rows - 1) / 256 more, at most min(G, M) are nonempty.
  const int64_t tiles_n = (N + k.b_n - 1) / k.b_n;
  const int64_t nonempty = std::min(G, M);
  const int64_t slots = masked ? G * ((M + 255) / 256) : nonempty + (M - nonempty) / 256;
  OPUS_GROUPED_UNSUPPORTED_IF(slots * tiles_n > INT_MAX, OPUS_GROUPED_UNSUPPORTED_BOUNDS);
  const std::string symbol = std::string(k.name) + (b_t ? "_nn" : "_nt");
  const std::string image = symbol + ".co";
  const hipStream_t stream = aiter::getCurrentHIPStream();
  if (!masked) {
    opus_gemm_a16w16_m_grouped_plan_kargs_gfx950 plan{};
    plan.layout = static_cast<const int*>(group.data_ptr());
    plan.rows = ws;
    plan.first = ws + G;
    plan.m = static_cast<int>(M);
    plan.groups = static_cast<int>(G);
    opus_co_launch_gfx950<sizeof(plan)>(
        opus_gfx950_co::co_kernel(symbol + "_plan", image, OPUS_A16W16_GROUPED_CO_DIR), dim3(1),
        dim3(OPUS_M_GROUPED_PLAN_THREADS), plan, stream);
  }
  opus_co_launch_gfx950<sizeof(kargs)>(
      opus_gfx950_co::co_kernel(symbol, image, OPUS_A16W16_GROUPED_CO_DIR),
      dim3(static_cast<unsigned>(slots * tiles_n), 1, 1), dim3(256), kargs, stream);
  return OPUS_GROUPED_LAUNCHED;
#else
  return OPUS_GROUPED_UNSUPPORTED_DEVICE;   // the module was built without gfx950
#endif
}

// K-grouped GEMM (DeepGEMM k_grouped): Y[g] = (C[g] +) XQ[rows of g]^T WQ[rows of g], grouped_layout [G] rows
// per group (pad: each rounded up to OPUS_A16W16_GROUP_ALIGN rows before the next group starts, else packed); groups over seg_len rows split (fp32 Y), workspace = plan table + turn counters.
int opus_gemm_a16w16_k_grouped_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &grouped_layout,
    std::optional<aiter_tensor_t> C,
    aiter_tensor_t &workspace,
    int kid,
    int seg_len,
    bool pad)
{
  aiter_detail::g_aiter_can_throw = true;
  const char* entry = "opus_gemm_a16w16_k_grouped_launch";
  if (C)
    check_devices(entry, {&XQ, &WQ, &Y, &grouped_layout, &workspace, &*C});
  else
    check_devices(entry, {&XQ, &WQ, &Y, &grouped_layout, &workspace});
#ifdef OPUS_BUILD_HAS_GFX950
  OPUS_GROUPED_UNSUPPORTED_IF(opus_get_gfx_arch() != OpusGfxArch::Gfx950, OPUS_GROUPED_UNSUPPORTED_DEVICE);
  const GroupedKid& k = find_kid(entry, k_grouped_kids, kid);

  const bool f32 = Y.dtype() == AITER_DTYPE_fp32;
  AITER_CHECK(XQ.dtype() == AITER_DTYPE_bf16 && WQ.dtype() == AITER_DTYPE_bf16 &&
                  (f32 || Y.dtype() == AITER_DTYPE_bf16),
              entry, ": XQ and WQ must be bf16, Y fp32 or bf16");
  AITER_CHECK(f32 || (!C && seg_len <= 0), entry,
              ": bf16 Y supports neither C nor a split (seg_len <= 0)");
  AITER_CHECK(grouped_layout.dtype() == AITER_DTYPE_i32 && grouped_layout.dim() == 1 &&
                  grouped_layout.stride(0) == 1,
              entry, ": grouped_layout must be a contiguous 1-D int32 tensor [G]");
  AITER_CHECK(workspace.dtype() == AITER_DTYPE_i32 && workspace.dim() == 1 &&
                  workspace.stride(0) == 1,
              entry, ": workspace must be a contiguous 1-D int32 tensor");
  AITER_CHECK(XQ.dim() == 2 && WQ.dim() == 2 && Y.dim() == 3, entry,
              ": needs XQ [R, M], WQ [R, N], Y [G, M, N]");
  const int64_t R = XQ.size(0), M = XQ.size(1), N = WQ.size(1), G = Y.size(0);
  AITER_CHECK(WQ.size(0) == R && Y.size(1) == M && Y.size(2) == N && grouped_layout.size(0) == G, entry,
              ": shapes of XQ / WQ / Y / grouped_layout do not match");
  constexpr int NO_SPLIT = INT_MAX / OPUS_A16W16_GROUP_ALIGN * OPUS_A16W16_GROUP_ALIGN;
  if (C)
    AITER_CHECK(C->dtype() == Y.dtype() && C->dim() == 3 && C->size(0) == G &&
                    C->size(1) == M && C->size(2) == N && C->stride(0) == Y.stride(0) &&
                    C->stride(1) == Y.stride(1) && C->stride(2) == Y.stride(2),
                entry, ": C must have the dtype, shape and strides of Y");
  AITER_CHECK(seg_len <= 0 || seg_len % OPUS_A16W16_GROUP_ALIGN == 0, entry, ": seg_len=", seg_len,
              " must be a multiple of ", OPUS_A16W16_GROUP_ALIGN);
  if (M == 0 || N == 0 || G == 0)
    return OPUS_GROUPED_LAUNCHED;

  const int64_t lda = XQ.stride(0), ldb = WQ.stride(0), ldc = Y.stride(1);
  // Invalid: rows or matrices of Y that overlap, every element is written on its own.
  AITER_CHECK(Y.stride(2) != 1 ||
                  (ldc >= N && (G == 1 || (Y.stride(0) >= N && (Y.stride(0) - N) / ldc >= M - 1))),
              entry, ": the rows or the matrices of Y overlap");

  // The request is valid; what the kernels do not take returns a status, nothing launched.
  // R < NO_SPLIT: an unsplit launch has no full segment (full_items 0, the workspace of 4 G entries), and
  // the plan kernel rounds a group's rows (<= R) up to OPUS_A16W16_GROUP_ALIGN in an int.
  OPUS_GROUPED_UNSUPPORTED_IF(R >= NO_SPLIT, OPUS_GROUPED_UNSUPPORTED_BOUNDS);
  // Layout: XQ, WQ and the matrices of Y row-major.
  OPUS_GROUPED_UNSUPPORTED_IF(!(XQ.stride(1) == 1 && lda >= M && WQ.stride(1) == 1 && ldb >= N && Y.stride(2) == 1),
                              OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  // An odd-width XQ / WQ that ends its device allocation on a page boundary (see ends_at_allocation).
  OPUS_GROUPED_UNSUPPORTED_IF(R > 0 && (ends_at_allocation(XQ, (R - 1) * lda + M, M) ||
                                        ends_at_allocation(WQ, (R - 1) * ldb + N, N)),
                              OPUS_GROUPED_UNSUPPORTED_LAYOUT);
  const int seg = seg_len > 0 ? seg_len : NO_SPLIT;
  // A segment is addressed with 32-bit byte offsets: at most max_rows rows (the plan kernel traps past it).
  const int64_t max_rows = (INT_MAX / 2) / std::max(lda, ldb) - 64;
  OPUS_GROUPED_UNSUPPORTED_IF(!(max_rows >= OPUS_A16W16_GROUP_ALIGN && ldc <= INT_MAX / (256 * 4) &&
                                (seg_len <= 0 || seg_len <= max_rows)),
                              OPUS_GROUPED_UNSUPPORTED_BOUNDS);

  const int64_t tiles_m = (M + k.b_m - 1) / k.b_m, tiles_n = (N + k.b_n - 1) / k.b_n;
  const int64_t tiles = tiles_m * tiles_n;
  const int64_t full_items = R / seg;
  const int64_t turn_count = full_items > 0 ? G * tiles : 0;
  const int64_t items = full_items + G;
  // full_items < 32767: a group's segment count (<= full_items + 1) is packed as nseg << 16 in an int.
  // items <= INT_MAX / 4: the kernels index the table (4 entries per item) with an int.
  OPUS_GROUPED_UNSUPPORTED_IF(!(items * tiles <= INT_MAX && G * tiles <= INT_MAX && full_items < 32767 &&
                                items <= INT_MAX / 4),
                              OPUS_GROUPED_UNSUPPORTED_BOUNDS);
  AITER_CHECK(workspace.size(0) >= 4 * items + turn_count, entry, ": workspace needs ",
              4 * items + turn_count, " int32 entries, got ", workspace.size(0));

  int* const ws = static_cast<int*>(workspace.data_ptr());
  opus_gemm_a16w16_k_grouped_plan_kargs_gfx950 plan{};
  plan.grouped_layout = static_cast<const int*>(grouped_layout.data_ptr());
  plan.table = ws;
  plan.turn = ws + 4 * items;
  plan.groups = static_cast<int>(G);
  plan.seg_len = seg;
  plan.rows = static_cast<int>(R);
  plan.full_items = static_cast<int>(full_items);
  plan.turn_count = static_cast<int>(turn_count);
  plan.max_rows = static_cast<int>(std::min<int64_t>(max_rows, INT_MAX));
  plan.align = pad ? OPUS_A16W16_GROUP_ALIGN : 1;

  opus_gemm_a16w16_k_grouped_kargs_gfx950 kargs{};
  kargs.ptr_a = XQ.data_ptr();
  kargs.ptr_b = WQ.data_ptr();
  kargs.ptr_c = Y.data_ptr();
  kargs.ptr_src = C ? C->data_ptr() : nullptr;
  kargs.table = ws;
  kargs.turn = plan.turn;
  kargs.stride_c_group = Y.stride(0);
  kargs.m = static_cast<int>(M);
  kargs.n = static_cast<int>(N);
  kargs.stride_a = static_cast<int>(lda);
  kargs.stride_b = static_cast<int>(ldb);
  kargs.stride_c = static_cast<int>(ldc);
  // Streaming stores write a Y whose rows start anywhere in a cache line (they share lines between tiles)
  // far slower than ordinary ones, unless Y is far larger than the caches (as the 4-wave GEMM: 256 MiB).
  const int64_t c_elem = f32 ? 4 : 2;
  const bool c_unaligned = (ldc * c_elem) % 64 != 0 || (Y.stride(0) * c_elem) % 64 != 0 ||
                           reinterpret_cast<uintptr_t>(Y.data_ptr()) % 16 != 0;
  const bool c_plain = c_unaligned && G * M <= (int64_t{1} << 28) / (N * c_elem);
  kargs.flags = (C && C->data_ptr() == Y.data_ptr() ? 0 : OPUS_K_GROUPED_WRITE_EMPTY) |
                (c_plain ? OPUS_K_GROUPED_PLAIN_STORES : 0);

  const std::string symbol = std::string(k.name) + (f32 ? "_tn_f32" : "_tn");
  const std::string image = symbol + ".co";
  const hipStream_t stream = aiter::getCurrentHIPStream();
  opus_co_launch_gfx950<sizeof(plan)>(
      opus_gfx950_co::co_kernel(symbol + "_plan", image, OPUS_A16W16_GROUPED_CO_DIR), dim3(1),
      dim3(OPUS_K_GROUPED_PLAN_THREADS), plan, stream);
  opus_co_launch_gfx950<sizeof(kargs)>(
      opus_gfx950_co::co_kernel(symbol, image, OPUS_A16W16_GROUPED_CO_DIR),
      dim3(static_cast<unsigned>(items * tiles)), dim3(256), kargs, stream);
  return OPUS_GROUPED_LAUNCHED;
#else
  return OPUS_GROUPED_UNSUPPORTED_DEVICE;   // the module was built without gfx950
#endif
}

// MXFP4 K-grouped GEMM (wgrad TN): fp4x2 XQ [R, ceil(M/2)] / WQ [R, ceil(N/2)] by rows, E8M0 scales 32x1 along the rows
// (x_scale [R/32, M], w_scale [R/32, N]), fp32 Y [G, M, N]. A plan kernel writes the work-item table from
// grouped_layout on the device; the pitches of XQ / WQ are bytes.
void opus_gemm_a4w4_k_grouped_launch(
    aiter_tensor_t &XQ,
    aiter_tensor_t &WQ,
    aiter_tensor_t &Y,
    aiter_tensor_t &x_scale,
    aiter_tensor_t &w_scale,
    aiter_tensor_t &grouped_layout,
    std::optional<aiter_tensor_t> C,
    aiter_tensor_t &workspace,
    int kid,
    int seg_len)
{
  aiter_detail::g_aiter_can_throw = true;
  const char* entry = "opus_gemm_a4w4_k_grouped_launch";
  AITER_CHECK(XQ.is_gpu() && WQ.is_gpu() && Y.is_gpu(), entry, ": XQ, WQ, and Y must be GPU tensors");
  int current_device = -1;
  HIP_CALL(hipGetDevice(&current_device));
  AITER_CHECK(current_device == XQ.device_id, entry, ": current HIP device ", current_device,
              " does not match tensor device ", XQ.device_id);
  for (const aiter_tensor_t* t : {&WQ, &Y, &x_scale, &w_scale, &grouped_layout, &workspace})
    AITER_CHECK(t->is_gpu() && t->device_id == XQ.device_id, entry,
                ": all tensors must be on the device of XQ (", XQ.device_id, ")");
  if (C)
    AITER_CHECK(C->is_gpu() && C->device_id == XQ.device_id, entry,
                ": all tensors must be on the device of XQ (", XQ.device_id, ")");
#ifdef OPUS_BUILD_HAS_GFX950
  const OpusA4W4KGroupedKid& k = opus_a4w4_k_grouped_find_kid(entry, kid);
  constexpr int ALIGN = OPUS_A4W4_K_GROUPED_ALIGN, SCALE_ROWS = OPUS_A4W4_K_GROUPED_SCALE_ROWS;

  auto is_fp4x2 = [](const aiter_tensor_t& t) { return t.dtype() == AITER_DTYPE_fp4x2 || t.dtype() == AITER_DTYPE_u8; };
  auto is_e8m0 = [](const aiter_tensor_t& t) { return t.dtype() == AITER_DTYPE_fp8_e8m0 || t.dtype() == AITER_DTYPE_u8; };
  AITER_CHECK(is_fp4x2(XQ) && is_fp4x2(WQ) && Y.dtype() == AITER_DTYPE_fp32 && is_e8m0(x_scale) && is_e8m0(w_scale),
              entry, ": XQ and WQ must be fp4x2 (one byte per two elements), Y fp32, the scales E8M0 (one byte)");
  AITER_CHECK(grouped_layout.dtype() == AITER_DTYPE_i32 && grouped_layout.dim() == 1 && grouped_layout.stride(0) == 1, entry,
              ": grouped_layout must be a contiguous 1-D int32 tensor");
  AITER_CHECK(workspace.dtype() == AITER_DTYPE_i32 && workspace.dim() == 1 && workspace.stride(0) == 1,
              entry, ": workspace must be a contiguous 1-D int32 tensor");
  AITER_CHECK(XQ.dim() == 2 && WQ.dim() == 2 && Y.dim() == 3 && x_scale.dim() == 2 && w_scale.dim() == 2,
              entry, ": needs XQ [R, ceil(M/2)], WQ [R, ceil(N/2)], Y [G, M, N], x_scale [R/32, M], w_scale [R/32, N]");
  const int64_t R = XQ.size(0), M = Y.size(1), N = Y.size(2), G = Y.size(0);
  const int64_t packed_m = M / 2 + M % 2, packed_n = N / 2 + N % 2;
  AITER_CHECK(WQ.size(0) == R && XQ.size(1) == packed_m && WQ.size(1) == packed_n && grouped_layout.size(0) == G, entry,
              ": shapes of XQ / WQ / Y / grouped_layout do not match");
  AITER_CHECK(R % ALIGN == 0 && x_scale.size(0) == R / SCALE_ROWS && x_scale.size(1) == M &&
                  w_scale.size(0) == R / SCALE_ROWS && w_scale.size(1) == N,
              entry, ": R must be a multiple of 128, x_scale [R/32, M], w_scale [R/32, N]");
  if (C)
    AITER_CHECK(C->dtype() == Y.dtype() && C->dim() == 3 && C->size(0) == G &&
                    C->size(1) == M && C->size(2) == N && C->stride(0) == Y.stride(0) &&
                    C->stride(1) == Y.stride(1) && C->stride(2) == Y.stride(2),
                entry, ": C must have the dtype, shape and strides of Y");
  if (M == 0 || N == 0 || G == 0)
    return;

  const int64_t lda = XQ.stride(0), ldb = WQ.stride(0), ldc = Y.stride(1);
  const int64_t ldsfa = x_scale.stride(0), ldsfb = w_scale.stride(0);
  AITER_CHECK(XQ.stride(1) == 1 && lda >= packed_m && WQ.stride(1) == 1 && ldb >= packed_n &&
                  x_scale.stride(1) == 1 && ldsfa >= M && w_scale.stride(1) == 1 && ldsfb >= N &&
                  Y.stride(2) == 1 && ldc >= N && Y.stride(0) / ldc >= M,
              entry, ": XQ, WQ, the scales and the matrices of Y must be row-major");
  AITER_CHECK(seg_len <= 0 || seg_len % ALIGN == 0, entry, ": seg_len=", seg_len, " must be a multiple of ", ALIGN);
  constexpr int NO_SPLIT = INT_MAX / ALIGN * ALIGN;
  const int seg = seg_len > 0 ? seg_len : NO_SPLIT;
  // R < NO_SPLIT: an unsplit launch has no full segment (full_items 0, the workspace of 4 G entries).
  AITER_CHECK(R < NO_SPLIT, entry, ": R=", R, " must be under ", NO_SPLIT, " rows");
  AITER_CHECK(std::max({lda, ldb, ldsfa, ldsfb}) <= INT_MAX, entry, ": operand pitches exceed 32-bit offsets");
  // A segment is addressed with 32-bit byte offsets: at most max_rows rows (the plan kernel traps past it).
  const int64_t max_rows = INT_MAX / std::max(lda, ldb) - 128;
  const int64_t max_scale_pitch = std::max(ldsfa, ldsfb);
  AITER_CHECK(max_rows >= ALIGN && ldc <= INT_MAX / (k.b_m * static_cast<int>(sizeof(float))) &&
                  R / SCALE_ROWS <= INT_MAX / max_scale_pitch && (seg_len <= 0 || seg_len <= max_rows),
              entry, ": seg_len=", seg_len, " exceeds the kernel's 32-bit offsets (at most ", max_rows, " rows)");

  const int64_t tiles = ((M + k.b_m - 1) / k.b_m) * ((N + k.b_n - 1) / k.b_n);
  const int64_t full_items = R / seg;
  const int64_t items = full_items + G;
  // items <= INT_MAX / 4: the table has 4 ints per item. full_items < 65535: an entry packs a segment's index and
  // its group's segment count (<= full_items + 1) in 16 bits each.
  AITER_CHECK(items <= INT_MAX / 4 && tiles <= INT_MAX / items, entry, ": grid too large");
  AITER_CHECK(full_items < 65535, entry, ": seg_len=", seg_len, " splits R=", R, " into ", full_items,
              " segments, at most 65534");
  const int64_t turn_count = full_items > 0 ? G * tiles : 0;
  AITER_CHECK(workspace.size(0) >= 4 * items + turn_count, entry, ": workspace needs ",
              4 * items + turn_count, " int32 entries, got ", workspace.size(0));

  int* const ws = static_cast<int*>(workspace.data_ptr());
  opus_gemm_a4w4_k_grouped_plan_kargs_gfx950 plan{};
  plan.grouped_layout = static_cast<const int*>(grouped_layout.data_ptr());
  plan.table = ws;
  plan.turn = ws + 4 * items;
  plan.groups = static_cast<int>(G);
  plan.seg_len = seg;
  plan.rows = static_cast<int>(R);
  plan.full_items = static_cast<int>(full_items);
  plan.turn_count = static_cast<int>(turn_count);
  plan.max_rows = static_cast<int>(std::min<int64_t>(max_rows, INT_MAX));

  opus_gemm_a4w4_k_grouped_kargs_gfx950 kargs{};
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

  const std::string symbol = std::string(k.name) + "_tn_f32";
  const std::string image = symbol + ".co";
  const hipStream_t stream = aiter::getCurrentHIPStream();
  opus_co_launch_gfx950<sizeof(plan)>(
      opus_gfx950_co::co_kernel(symbol + "_plan", image, OPUS_A4W4_GROUPED_CO_DIR), dim3(1),
      dim3(OPUS_A4W4_K_GROUPED_PLAN_THREADS), plan, stream);
  opus_co_launch_gfx950<sizeof(kargs)>(
      opus_gfx950_co::co_kernel(symbol, image, OPUS_A4W4_GROUPED_CO_DIR),
      dim3(static_cast<unsigned>(items * tiles)), dim3(256), kargs, stream);
#else
  AITER_CHECK(false, entry, ": the module was built without gfx950");
#endif
}

#endif // !__HIP_DEVICE_COMPILE__
