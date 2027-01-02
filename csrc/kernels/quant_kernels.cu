// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// This translation unit is torch-free: define AITER_NO_TORCH_TYPES before any
// aiter header so aiter_opus_plus.h does not pull in the c10 half/bfloat16
// headers. The kernels use aiter::hip2opus + the _rmTorch dispatch macros, never
// the t2opus<c10::*> specializations, so nothing here needs torch/ATen/c10.
#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_dispatch.h"
#include "aiter_opus_plus.h"
#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "quant.h"
#include "mx_quant_utils.h"
#include "quant_amax_floor.h"
#include "rocprim/rocprim.hpp"
#include <cstdlib>
#include <string_view>


const int32_t BlockSize           = 256;
const int32_t groupQuantBlockSize = 64;

namespace aiter {

// Host-side twin of the kernel's kTunedForThisArch, plus the CU count, both read per device
// (get_device_gfx / get_device_cu_num cache them): a gfx1250-only launch on another arch
// would leave most of the output unwritten.
struct DynGqDevice
{
    bool tuned;
    int num_cu;
};

// The current device: callers hold a HipDeviceGuard for the input's device.
static DynGqDevice dyn_gq_device()
{
    const std::string_view gfx = get_device_gfx();
    return DynGqDevice{gfx == "gfx1250" || gfx == "gfx1250-strict", get_device_cu_num()};
}

// Callers cache the result in a function-local static: only gfx1250 devices take the
// tiled paths, and they share each kernel's resource footprint.
template <typename Kernel>
static int dyn_gq_resident_per_cu(Kernel kernel, int block_size)
{
    int n = 0;
    HIP_CALL(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, block_size, 0));
    return n;
}

// dynamic_per_token_scaled_quant_multirow_kernel is used only where it was measured (gfx942);
// AITER_PER_TOKEN_QUANT_DISABLE_MULTIROW=1 keeps every shape on the one-row-per-block kernel
// (op_tests/test_quant.py compares the two through it). The arch is read per device: the
// caller holds a HipDeviceGuard for the input's device.
static inline bool per_token_multirow_enabled()
{
    static const bool disabled = [] {
        const char* e = std::getenv("AITER_PER_TOKEN_QUANT_DISABLE_MULTIROW");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return !disabled && get_device_gfx() == "gfx942";
}

// gfx1250: use 256-thread blocks once there are at least a quarter as many as SIMDs.
constexpr int kDynGqWideBlkPerSimdDenom = 4;
constexpr int kDynGqTdmKPT            = 2;  // staged steps per block (TDM kernels)
constexpr int64_t kDynGqMaxGridY      = 65535; // HIP grid y limit; larger M takes the 1D kernel
// MX scale tiles walked along the row by one mx32_tile block; two pay off for fp4 only.
template <typename DTYPE_O>
constexpr int kMx32TilesX = std::is_same_v<DTYPE_O, opus::fp8_t> ? 1 : 2;
template <int N>
using DynGqInt = std::integral_constant<int, N>;
#if defined(__gfx942__)
constexpr float kMxFp8Max = 240.0f;
#else
constexpr float kMxFp8Max = 448.0f;
#endif

// |f| as an MX amax operand, f widened from a DTYPE_I value. A bf16 sNaN widens to an fp32 sNaN,
// and gfx9's v_max_f32 returns it quieted instead of the other operand, which restarts the amax;
// quieted first, it is skipped.
template <typename DTYPE_I>
__device__ __forceinline__ float mx_amax_abs(float f)
{
#if !defined(__gfx1250__) && !defined(__gfx1250_strict__)
    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
        f = __builtin_canonicalizef(f);
#endif
    return abs(f);
}

// emit_e8m0_scale = false (default): legacy behaviour — fp4 outputs an e8m0
// byte scale, fp8 / i8 output a continuous fp32 per-group scale.
//
// emit_e8m0_scale = true (opt-in for fp8): compute a power-of-2 per-group
// scale via f32_to_e8m0_scale and write a single E8M0 byte per group,
// matching the fp4 byte layout. Used by the MXFP8 "split" path
// `per_1x32_mx_quant_hip(quant_dtype=fp8, scale_type=fp8_e8m0)` so the
// produced byte scale is directly consumable by `mxfp4_moe_sort_hip` /
// MXFP8 GEMM kernels without a post-hoc fp32 -> e8m0 conversion.
// Every TUNING choice below is gated on gfx1250: each was swept there and leans on
// something arch-specific (wave32, b128 as the widest per-lane access). Nothing was
// measured on gfx950, so that target keeps the shape it had before.
// Normalized 32-point Sylvester Hadamard transform of one thread-owned group, in fp32,
// rounded back to the input type. Equal to `x @ (scipy.linalg.hadamard(32) / sqrt(32))`.
template <typename DTYPE_I, int thread_data_size>
__device__ __forceinline__ void hadamard32_rotate(opus::vector_t<DTYPE_I, thread_data_size>& data)
{
    static_assert(thread_data_size == 32);
    float v[32];
#pragma unroll
    for(int j = 0; j < 32; ++j)
        v[j] = opus::cast<opus::fp32_t>(data[j]);
#pragma unroll
    for(int h = 1; h < 32; h <<= 1)
    {
#pragma unroll
        for(int i = 0; i < 32; i += 2 * h)
        {
#pragma unroll
            for(int j = i; j < i + h; ++j)
            {
                const float a = v[j];
                const float b = v[j + h];
                v[j]          = a + b;
                v[j + h]      = a - b;
            }
        }
    }
    constexpr float kInvSqrt32 = 0.17677669529663687f;
#pragma unroll
    for(int j = 0; j < 32; ++j)
#if __clang_major__ < 20
        if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
            data[j] = opus::cast<DTYPE_I>(v[j] * kInvSqrt32, opus::number<0>{});
        else
#endif
            data[j] = static_cast<DTYPE_I>(v[j] * kInvSqrt32);
}

// hadamard32: rotate each 32-element group with hadamard32_rotate before computing its
// scale. fp4 output with group_size == 32 only, where one thread owns a whole group.
template <typename DTYPE_I, typename DTYPE_O, int thread_data_size = 32, int32_t group_size = 128, bool shuffle_scale = true, int32_t block_size = 64, bool emit_e8m0_scale = false, bool enable_tdm = false, int tdm_tile_rows = 0, bool full_group_stores = false, bool wide_group_stores = false, bool grid_2d = false, bool mx32_tile = false, int tdm_steps = kDynGqTdmKPT, int mx32_tiles_x = kMx32TilesX<DTYPE_O>, bool hadamard32 = false>
__global__ void __launch_bounds__(block_size)
dynamic_per_group_scaled_quant_kernel(DTYPE_O* __restrict__ out,
                                      float* __restrict__ scale,
                                      DTYPE_I const* __restrict__ input,
                                      float const* __restrict__ scale_ub,
                                      int64_t ori_rows,
                                      int32_t ori_cols,
                                      int32_t ori_row_stride,
                                      int64_t oob_size,
                                      int32_t const* __restrict__ num_rows = nullptr,
                                      const int32_t num_cols_factor        = 1,
                                      // Row-strided outputs (row-major, unshuffled scale
                                      // only): output row pitch in stored elements and
                                      // scale row pitch in scale elements. -1: dense.
                                      const int64_t out_row_stride         = -1,
                                      const int64_t scale_row_stride       = -1)
{
    // The 2D path is selected only without dynamic row counts, and its output is dense.
    int tile_col  = blockIdx.x;
    int tile_band = blockIdx.y;
    // Tile width: the block's groups over all steps, spread over tdm_tile_rows rows.
    constexpr int kGridTileElems =
        tdm_tile_rows > 0 ? block_size / (group_size / thread_data_size) * group_size *
                                tdm_steps / tdm_tile_rows
                          : 1;
    constexpr int kGridTileRows = tdm_tile_rows;
    if constexpr(grid_2d)
    {
        num_rows = nullptr;
        oob_size = ori_rows * static_cast<int64_t>(ori_cols);
        // Blocks dispatch round-robin over 8 XCDs; each XCD should own whole 256B spans
        // of the scale output. A group-32 tile's MX-shuffled scale bytes already are.
        [[maybe_unused]] const int tiles = ori_cols / kGridTileElems;
        if constexpr(shuffle_scale && group_size == 128)
        {
            // Transposed scale: a span is one tile column over 256 rows. With a band padded
            // to a multiple of 8 tiles, slot % 8 picks the XCD; rotating between 256-row
            // chunks spreads the empty padding slots over the XCDs.
            const int padded = gridDim.x;
            const int shift  = (tile_band / (256 / kGridTileRows)) * (padded - tiles) % padded;
            tile_col = (static_cast<int>(blockIdx.x) + padded - shift) % padded;
            if(tile_col >= tiles)
                return;
        }
        else if constexpr(!shuffle_scale)
        {
            // Row-major scale: a span covers whole rows, so a band stays on one XCD. The
            // host pads the bands to a multiple of 8.
            const int linear = blockIdx.y * gridDim.x + blockIdx.x;
            const int k      = linear / 8;
            tile_band        = (k / tiles) * 8 + linear % 8;
            tile_col         = k % tiles;
            if(tile_band * kGridTileRows >= ori_rows)
                return;
        }
    }
    static_assert(!emit_e8m0_scale
                      || std::is_same_v<DTYPE_O, opus::fp4_t>
                      || std::is_same_v<DTYPE_O, opus::fp8_t>,
                  "emit_e8m0_scale is only valid for fp4 / fp8 outputs");

    // fp4 always emits e8m0 byte scale (no fp32-scale variant exists today);
    // fp8 emits e8m0 byte scale iff caller opted in via emit_e8m0_scale.
    static constexpr bool use_e8m0_scale =
        std::is_same_v<DTYPE_O, opus::fp4_t> || emit_e8m0_scale;

    if(num_rows != nullptr)
    {
        ori_rows = static_cast<int64_t>(*num_rows) * num_cols_factor;
    }
    static constexpr int num_thread_per_group = group_size / thread_data_size;
    const int lane_in_group  = threadIdx.x % num_thread_per_group;
    // Reused at the end as the scale-store index, which the shuffled layouts rewrite.
    int64_t groupId          = static_cast<int64_t>(blockIdx.x) * block_size / num_thread_per_group
                               + threadIdx.x / num_thread_per_group;
    int32_t scaleN           = ori_cols / group_size;
    // Shuffle tiles e8m0 bytes 8-wide along scaleN for the MX hardware
    // scale-load layout (group_size == 32 only); group_size == 128 shuffle
    // is a plain transpose and needs no padding.
    int32_t scaleN_pad       = (use_e8m0_scale && shuffle_scale && group_size == 32)
                                   ? (((scaleN + 7) / 8) * 8)
                                   : scaleN;
    // Group ordering follows whichever stream is the scattered one. The transposed layout
    // writes `y * ori_rows + x`, so under row-major order consecutive lanes land ori_rows
    // apart -- one byte per cache line, measured at 4.8 us (15% of the kernel) to move
    // 0.9 MB. Column-major makes that store contiguous and strides the data reads instead,
    // but each group still reads one contiguous 256B run. Net: 36.3 -> 32.0 us.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    static constexpr bool kTunedForThisArch = true;
#else
    static constexpr bool kTunedForThisArch = false;
#endif
    static constexpr bool kColumnMajorGroups =
        kTunedForThisArch && use_e8m0_scale && shuffle_scale && group_size == 128;

    // TDM staging parameters. Only the column-major path qualifies: it is the one whose
    // wave-sized run of groups forms a 2D tile (consecutive rows at one y). Row-major
    // groups walk y, which would make a wave's slice a strided set of partial rows.
    static constexpr int kGroupsPerWave     = WARP_SIZE / num_thread_per_group;
    static constexpr int kTdmWaves          = block_size / WARP_SIZE;
    // Tiles a wave stages before consuming any. Swept at [16384, 7168] e8m0+transposed:
    //     KPT   1(off)    2      3      4      8
    //     us     27.0   25.96  29.3   32.1   54.8
    // The body is unrolled once per tile, so deeper only grows the instruction count
    // (344 -> 1795 at 4) once two loads are already in flight.
    static constexpr int kTdmKPT            = tdm_steps;
    // 3 is the hardware's in-flight tensor-op limit per wave (opus.hpp), but kTdmKPT steps
    // never leave more than that outstanding, so a slot beyond kTdmKPT is LDS nobody
    // writes. Dropping it at KPT 2 freed 4 KiB/block for -3.6% (24.40 -> 23.53 us) with
    // the body byte-identical -- the LDS request is the only thing that changes.
    static constexpr int kTdmRing           = kTdmKPT < 3 ? kTdmKPT : 3;
    static constexpr int kTdmGroupsPerStep  = kTdmWaves * kGroupsPerWave;
    static constexpr int kTdmGroupsPerBlock = kTdmGroupsPerStep * kTdmKPT;
    static constexpr int kTdmSlotElems      = kTdmGroupsPerStep * group_size;
    static constexpr int kTdmLdsWaves       = 1;   // one shared staging area per block
    // The host owns this decision: the two paths need different grids, and deciding it
    // here would let the host size for staging while the kernel fell back, leaving half
    // the groups unvisited.
    static constexpr bool kUseTdmShape =
        enable_tdm && (kColumnMajorGroups || grid_2d) && (kTdmKPT > 1 || tdm_tile_rows > 0) &&
        kTdmWaves >= 1 &&
        (block_size % WARP_SIZE) == 0;

#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    // One descriptor per BLOCK: the tile is every wave's rows at once. tensorcnt retires
    // per wave, so only the issuer can wait and the rest need a barrier -- half the
    // descriptors and a 2x wider tile against two barriers per stage.
    static constexpr bool kTiledTdm = kUseTdmShape && tdm_tile_rows > 0;
    static constexpr int kTileRows = kTiledTdm ? tdm_tile_rows : kTdmGroupsPerStep;
    static_assert(kTdmGroupsPerStep % kTileRows == 0);
    // An fp4 tile row is one 256B output line. Stepping down the rows (full-width half
    // tiles) writes whole lines; stepping across splits each line into 128B halves,
    // which L2 fills from DRAM before merging. Group-32 fp8 rows (512B) use the same
    // walk, one group per lane.
    static constexpr bool kRowLines =
        kTiledTdm && wide_group_stores &&
        (std::is_same_v<DTYPE_O, opus::fp4_t> || group_size == 32);
    static constexpr int kStepRows = kRowLines ? kTileRows / kTdmKPT : kTileRows;
    static constexpr int kStepGroupsPerRow = kTdmGroupsPerStep / kStepRows;
    static_assert(!kRowLines ||
                  (kTdmGroupsPerStep == kStepRows * (kGridTileElems / group_size) &&
                   kTdmKPT <= 2));
    using TdmWindow = opus::tdm<DTYPE_I, opus::seq<group_size * kStepGroupsPerRow, kStepRows>>;
    // Window advance between steps, as (cols, rows).
    static constexpr int kStepMoveCols =
        kTiledTdm && !kRowLines ? group_size * kStepGroupsPerRow : 0;
    static constexpr int kStepMoveRows =
        kRowLines ? kStepRows : (kTiledTdm ? 0 : kTdmGroupsPerStep);
#endif

    // All four lanes of a group share a group id, hence the same (x, y), so the DPP reduce
    // below never reads across an active/inactive lane boundary.
    auto resolve = [&](int64_t gid, int64_t& gx, int32_t& gy) -> bool {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        if constexpr(grid_2d)
        {
            static_assert(use_e8m0_scale && wide_group_stores &&
                          (group_size == 128 || (group_size == 32 && kRowLines)));
            constexpr int kTileCols=kTdmGroupsPerBlock/kTileRows;
            const int local=static_cast<int>(gid%kTdmGroupsPerBlock);
            if constexpr(kRowLines)
            {
                gx=static_cast<int64_t>(tile_band)*kTileRows+(local/kTdmGroupsPerStep)*kStepRows
                   +(local%kTdmGroupsPerStep)/kTileCols;
                gy=tile_col*kTileCols+local%kTileCols;
            }
            else
            {
                gx=static_cast<int64_t>(tile_band)*kTileRows+(local%kTdmGroupsPerStep)/2;
                gy=tile_col*kTileCols+(local/kTdmGroupsPerStep)*2+local%2;
            }
        }
        else
#endif
        if constexpr(kColumnMajorGroups)
        {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
            if constexpr(kTiledTdm)
            {
                constexpr int kTileCols = kTdmGroupsPerBlock / kTileRows;
                const int64_t tile_id = gid / kTdmGroupsPerBlock;
                const int local = static_cast<int>(gid % kTdmGroupsPerBlock);
                const int tiles_per_row = scaleN / kTileCols;
                if constexpr(kRowLines)
                {
                    gx=(tile_id/tiles_per_row)*kTileRows+(local/kTdmGroupsPerStep)*kStepRows
                       +(local%kTdmGroupsPerStep)/kTileCols;
                    gy=(tile_id%tiles_per_row)*kTileCols+local%kTileCols;
                }
                else if constexpr(wide_group_stores)
                {
                    static_assert(kTdmGroupsPerStep == 2*kTileRows && kTdmKPT == 2);
                    // Neighboring lanes' groups cover neighboring columns of
                    // the same row, allowing 256B contiguous regular stores.
                    gx=(tile_id/tiles_per_row)*kTileRows+(local%kTdmGroupsPerStep)/2;
                    gy=(tile_id%tiles_per_row)*kTileCols+(local/kTdmGroupsPerStep)*2+local%2;
                }
                else
                {
                    gx = (tile_id / tiles_per_row) * kTileRows + local % kTileRows;
                    gy = static_cast<int32_t>(tile_id % tiles_per_row) * kTileCols + local / kTileRows;
                }
            }
            else
#endif
            {
                gx = gid % ori_rows;
                gy = static_cast<int32_t>(gid / ori_rows);
            }
        }
        else
        {
            gx = gid / scaleN_pad;
            gy = static_cast<int32_t>(gid % scaleN_pad);
        }
        if constexpr(use_e8m0_scale)
            return gx < ori_rows && gy < scaleN;
        else
            return gx < ori_rows;
    };
    int64_t x;
    int32_t y;

    using vec_i = opus::vector_t<DTYPE_I, thread_data_size>;
    static constexpr int32_t vec_size_o =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? thread_data_size / 2 : thread_data_size;
    // The non-e8m0 (continuous fp32-scale) path uses the exact 1/DTYPE_MAX
    // divisor. The e8m0 path instead derives a power-of-2 scale via
    // fp_f32_to_e8m0_scale<> below (which folds in / max_pos), so it does not
    // use this divisor.
    const float inverted_DTYPE_MAX =
        (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    // Split a group's elements into two 32B chunks per thread (t and t+ntpg) rather than
    // one 64B run: it halves the load stride and makes the store contiguous across the
    // group; store_vector's interleave mode writes the output back in this order. fp4
    // stores only 8B per lane, so it pays off only for column-major groups read from
    // global memory, not for the LDS tiles.
    static constexpr int kChunkElems = 32 / static_cast<int>(sizeof(DTYPE_I));
    static constexpr int kChunks     = kChunkElems ? thread_data_size / kChunkElems : 0;
    static constexpr bool kInterleavedChunks =
        kTunedForThisArch &&
        (!std::is_same_v<DTYPE_O, opus::fp4_t> ||
         (kColumnMajorGroups && !grid_2d && tdm_tile_rows == 0)) &&
        sizeof(DTYPE_I) == 2 &&
        kChunkElems > 0 && thread_data_size % kChunkElems == 0 && kChunks > 1;

    using chunk_t = opus::vector_t<DTYPE_I, kChunkElems>;

    // Gather this thread's slice of one group out of a contiguous base pointer, which is
    // either the group's address in global memory or its staging area in LDS.
    auto gather = [&](DTYPE_I const* gbase) -> vec_i {
        vec_i td;
        if constexpr(kInterleavedChunks)
        {
            auto const* chunks = reinterpret_cast<chunk_t const*>(gbase);
            opus::static_for<kChunks>([&](auto i) {
                chunk_t c = chunks[lane_in_group + i.value * num_thread_per_group];
                opus::static_for<kChunkElems>(
                    [&](auto j) { td[i.value * kChunkElems + j.value] = c[j.value]; });
            });
        }
        else
        {
            td = reinterpret_cast<vec_i const*>(gbase)[lane_in_group];
        }
        return td;
    };

    // A column-major block's scale bytes are adjacent: gather them in LDS and store them
    // as words, rather than having every wave write single bytes into one scale line.
    // The barrier only pays off once the kernel is bandwidth bound.
    static constexpr bool kScaleRunInLds =
        kColumnMajorGroups && !kUseTdmShape && !grid_2d && use_e8m0_scale;
    static constexpr int kScaleRun = block_size / num_thread_per_group;
    static constexpr int64_t kScaleRunMinGroups = 32768;
    const bool scale_run_in_lds =
        kScaleRunInLds && static_cast<int64_t>(gridDim.x) * kScaleRun >= kScaleRunMinGroups;
    __shared__ uint32_t s_scale_run[kScaleRunInLds ? (kScaleRun + 3) / 4 : 1];
    // One MX scale tile is 32 rows x 8 groups = 256 bytes, already the hardware
    // layout. Threads keep the bytes here and one wave stores the tile whole.
    alignas(16) __shared__ uint8_t s_mx32[mx32_tile ? 256 : 1];
    // The group-32 TDM tile is 32 rows x 16 groups: two such scale tiles, adjacent in
    // the shuffled layout, staged the same way.
    static constexpr bool kTdmScaleTiles = grid_2d && group_size == 32 && shuffle_scale;
    static_assert(!kTdmScaleTiles || (tdm_tile_rows == 32 && kGridTileElems == 512));
    alignas(16) __shared__ uint8_t s_tdm_scale[kTdmScaleTiles ? 512 : 1];
    // Byte of group (row_in, col_in) inside a 32x8 MX scale tile; see mx_scale_shuffle_idx.
    auto mx32_swizzle = [](int row_in, int col_in) {
        return (col_in % 4) * 64 + (row_in % 16) * 4 + (col_in / 4) * 2 + row_in / 16;
    };

    // full_group_stores pairs groups gid and gid ^ 1: neighbouring rows at one column
    // under column-major order, neighbouring columns of one row otherwise.
    const int32_t pair_stride = kColumnMajorGroups ? ori_cols : group_size;

    auto process = [&](vec_i thread_data, int64_t x, int32_t y, int64_t groupId) {
        if constexpr(hadamard32)
        {
            static_assert(std::is_same_v<DTYPE_O, opus::fp4_t> && group_size == 32 &&
                          thread_data_size == 32 && !kInterleavedChunks);
            hadamard32_rotate<DTYPE_I, thread_data_size>(thread_data);
        }
        static constexpr bool kMxFp8 = use_e8m0_scale && std::is_same_v<DTYPE_O, opus::fp8_t>;
        static constexpr bool kStoreTakesDivisor =
            kMxFp8 && opus::is_any_of_v<DTYPE_I, opus::bf16_t, opus::fp16_t> &&
            (thread_data_size % 8 == 0);
        static constexpr bool kHwConvertDiv = kTunedForThisArch && kStoreTakesDivisor;
        static constexpr bool kScaleMayClip =
            aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::RoundDown ||
            aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::Even;
        float absMax = aiter::kAmaxFloor;
        if constexpr(kTunedForThisArch && std::is_same_v<DTYPE_I, opus::bf16_t> &&
                     thread_data_size % 2 == 0)
        {
            // bf16 bits order like the values as int16 among positives and like the
            // magnitudes as uint16 among negatives, so a signed and an unsigned packed
            // max over the raw bits hold the largest magnitude of each sign.
            using s16x2 = short __attribute__((ext_vector_type(2)));
            using u16x2 = unsigned short __attribute__((ext_vector_type(2)));
            const auto packed_data = __builtin_bit_cast(
                opus::vector_t<uint32_t, thread_data_size / 2>, thread_data);
            // bit_cast of a vector subscript reads element 0 (clang codegen bug), so each
            // element goes through a scalar first.
            const uint32_t first = packed_data[0];
            s16x2 pos = __builtin_bit_cast(s16x2, first);
            u16x2 neg = __builtin_bit_cast(u16x2, first);
#pragma unroll
            for(int j = 1; j < thread_data_size / 2; ++j)
            {
                const uint32_t pair = packed_data[j];
                pos = __builtin_elementwise_max(pos, __builtin_bit_cast(s16x2, pair));
                neg = __builtin_elementwise_max(neg, __builtin_bit_cast(u16x2, pair));
            }
            const auto m2 = __builtin_elementwise_max(
                __builtin_bit_cast(u16x2, __builtin_bit_cast(uint32_t, pos) & 0x7fff7fffU),
                __builtin_bit_cast(u16x2, __builtin_bit_cast(uint32_t, neg) & 0x7fff7fffU));
            const uint32_t magnitude = opus::max<uint32_t>(m2[0], m2[1]);
            if(magnitude > 0x7f80U)
            {
                // NaN bits sort above infinity; keep the NaN-skipping reduction.
                for(size_t j = 0; j < thread_data_size; ++j)
                    absMax = max(absMax, abs(opus::cast<opus::fp32_t>(thread_data[j])));
            }
            else
                absMax = max(absMax, __builtin_bit_cast(float, magnitude << 16));
        }
        else
        {
            for(size_t j = 0; j < thread_data_size; ++j)
                absMax =
                    max(absMax, mx_amax_abs<DTYPE_I>(opus::cast<opus::fp32_t>(thread_data[j])));
        }
        absMax = multithread_reduce(absMax, aiter::Max(), num_thread_per_group);

        // MX e8m0 path: use the project-wide default round mode
        // (``kDefaultMxScaleRoundMode``, currently RoundUp = NV / DSv4 RCEIL).
        // The helper returns the dequant scale (e.g. ceil_pow2(amax/max_pos))
        // directly, so the (>>23)&0xFF extraction yields the e8m0 byte. fp4
        // always e8m0; fp8 only when emit_e8m0_scale (use_e8m0_scale gates this).
        // rmode is shared across fp4/fp8; only the dtype constant differs.
        float inverted_scale;
        if constexpr (use_e8m0_scale)
        {
            constexpr aiter::MxDtype kMxDtype =
                std::is_same_v<DTYPE_O, opus::fp4_t> ? aiter::MxDtype::FP4_E2M1 : aiter::kHwFp8MxDtype;
            inverted_scale =
                aiter::fp_f32_to_e8m0_scale<aiter::kDefaultMxScaleRoundMode, kMxDtype>(absMax);
            if constexpr(kMxFp8)
                inverted_scale = mxfp8_cap_scale(inverted_scale);
        }
        else
        {
            inverted_scale = absMax * inverted_DTYPE_MAX;
        }
        // Interleaved layout: this thread's first chunk sits at lane * kChunkElems, and
        // store_vector's interleave mode strides the rest by num_thread_per_group chunks.
        static constexpr int kLaneStride =
            kInterleavedChunks ? kChunkElems * vec_size_o / thread_data_size : vec_size_o;
        // The output is row-major regardless of the order in which groups are visited.
        // Keep row and in-row offsets separate so tensors beyond a global descriptor's
        // 32-bit byte reach can use one row as the descriptor range.
        const int64_t out_row_offset =
            out_row_stride >= 0
                ? x * out_row_stride
                : (std::is_same_v<DTYPE_O, opus::fp4_t> ? x * ori_cols / 2 : x * ori_cols);
        const int32_t out_thread_offset =
            (std::is_same_v<DTYPE_O, opus::fp4_t> ? y * group_size / 2
                                                  : y * group_size) +
            lane_in_group * kLaneStride;
        const int64_t row_offset = out_row_offset + out_thread_offset;
        // The scale write happens at the end of the kernel, but its address and value are
        // resolved HERE. Left in the tail, that arithmetic reused the data stores' VGPRs and
        // forced an `s_wait_xcnt 0x0` guarding every outstanding VMEM -- an ATT capture
        // charged 18% of kernel latency to that one wait. Costs three VGPRs held live.
        // A null `scale_dst` doubles as the "not the group's first lane" predicate.
        const float row_scale = inverted_scale;
        using scale_elem_t    = std::conditional_t<use_e8m0_scale, uint8_t, float>;
        scale_elem_t* scale_dst = nullptr;
        scale_elem_t  scale_val{};
        if(lane_in_group == 0)
        {
            // The tile path's group ids follow the tile, not the scale layout.
            int64_t scale_idx = scale_row_stride >= 0 ? x * scale_row_stride + y
                                : grid_2d             ? x * scaleN + y
                                                      : groupId;
            if constexpr(shuffle_scale)
            {
                if constexpr(use_e8m0_scale && group_size == 32)
                    scale_idx = aiter::mx_scale_shuffle_idx(scaleN_pad, static_cast<int>(x), y);
                else
                    scale_idx = y * ori_rows + x;
            }
            if constexpr(use_e8m0_scale)
            {
                scale_dst = reinterpret_cast<uint8_t*>(scale) + scale_idx;
                scale_val = static_cast<uint8_t>(
                    (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0b11111111);
                if constexpr(mx32_tile)
                {
                    // Within-tile part of mx_scale_shuffle_idx. The block owns
                    // rows [32*by, +32) and groups [8*bx, +8).
                    static_assert(group_size == 32 && shuffle_scale);
                    scale_dst = s_mx32 + mx32_swizzle(threadIdx.x / 8, threadIdx.x % 8);
                }
                else if constexpr(kTdmScaleTiles)
                {
                    // The block owns rows [32*tile_band, +32) and groups [16*tile_col, +16).
                    scale_dst = s_tdm_scale + (y / 8 % 2) * 256 +
                                mx32_swizzle(static_cast<int>(x % 32), y % 8);
                }
            }
            else
            {
                scale_dst = scale + scale_idx;
                scale_val = row_scale;
            }
        }
        // Which form of the scale the store path consumes: fp4 and kStoreTakesDivisor take
        // `row_scale` directly (the latter lets gfx1250 use `v_cvt_scalef32_pk8_fp8_bf16`,
        // 80 instructions -> 4 per 32 elements); everything else needs the reciprocal.
        //
        // use_e8m0_scale is a correctness precondition, not a tuning gate: that convert reads
        // its scale as an MX E8M0 factor, keeping the exponent and discarding the mantissa, so
        // it is exact only for a power-of-two scale. The continuous one measured 1.79x off.
        // Conversely the reciprocal must gate on the store form, not on use_e8m0_scale --
        // gating it that way once skipped it on the software path (`split_elem_err ~ 100%`).
        if constexpr(!std::is_same_v<DTYPE_O, opus::fp4_t> && !kStoreTakesDivisor)
        {
            inverted_scale = 1.0f / inverted_scale;
        }

        // Only RoundDown / Even can floor the scale enough for finite data to overflow.
        if constexpr(kMxFp8 && kScaleMayClip)
        {
            const float hi = kMxFp8Max * row_scale;
            for(size_t j = 0; j < thread_data_size; j++)
            {
                const float v = opus::cast<opus::fp32_t>(thread_data[j]);
                if(v > hi)
#if __clang_major__ < 20
                    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                        thread_data[j] = opus::cast<DTYPE_I>(hi, opus::number<0>{});
                    else
#endif
                        thread_data[j] = static_cast<DTYPE_I>(hi);
                if(v < -hi)
#if __clang_major__ < 20
                    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                        thread_data[j] = opus::cast<DTYPE_I>(-hi, opus::number<0>{});
                    else
#endif
                        thread_data[j] = static_cast<DTYPE_I>(-hi);
            }
        }

        // The fp8 tile and paired-store forms shuffle bytes across lanes into whole lines;
        // fp4 on the tile keeps the plain store.
        if constexpr(wide_group_stores && kTunedForThisArch && !std::is_same_v<DTYPE_O, opus::fp4_t>)
        {
            // Regular stores only. Keep cache-policy experiments out of this path.
            // Each half-wave of 16 lanes holds 512 contiguous output bytes, 32B per lane:
            // group 128 as two rows of two groups, group 32 as one row of 16 groups. The
            // halves are swapped so each store writes a whole 256B line, lane j its bytes
            // [16j, +16).
            static_assert(thread_data_size == 32 && kHwConvertDiv &&
                          (group_size == 128 || kGridTileElems == 512));
            constexpr bool kOneRow = group_size == 32;
            const auto converted = scaled_cast_div<opus::fp8_t>(thread_data, inverted_scale);
            const auto words = __builtin_bit_cast(opus::vector_t<uint32_t, 8>, converted);
            opus::vector_t<uint32_t, 4> first, second;
            const int lane = threadIdx.x % 32;
            const int j = lane % 16;
            const int src = (lane & 16) + (kOneRow ? j / 2 : (j / 8) * 4 + (j % 4));
            const bool upper = kOneRow ? (j & 1) : (j & 4);
            opus::static_for<4>([&](auto i) {
                const uint32_t a = __shfl(words[i.value], src, 32);
                const uint32_t b = __shfl(words[i.value + 4], src, 32);
                const uint32_t c = __shfl(words[i.value], src + 8, 32);
                const uint32_t d = __shfl(words[i.value + 4], src + 8, 32);
                first[i.value] = upper ? b : a;
                second[i.value] = upper ? d : c;
            });
            const int offset =
                kOneRow ? static_cast<int>(x * ori_cols) + (y - j) * 32 + j * 16
                        : static_cast<int>(x - ((lane >> 3) & 1)) * ori_cols +
                              (y - ((lane >> 2) & 1)) * 128 + j * 16;
            auto buffer_o = opus::make_gmem<uint8_t>(reinterpret_cast<uint8_t*>(out), oob_size);
            opus::store<16>(buffer_o, __builtin_bit_cast(opus::vector_t<uint8_t, 16>, first),
                            offset, 0, opus::number<0>{});
            opus::store<16>(buffer_o, __builtin_bit_cast(opus::vector_t<uint8_t, 16>, second),
                            offset + (kOneRow ? 256 : ori_cols), 0, opus::number<0>{});
        }
        else if constexpr(full_group_stores && kTunedForThisArch && !std::is_same_v<DTYPE_O, opus::fp4_t>)
        {
            static_assert(thread_data_size == 32 && group_size == 128 &&
                          std::is_same_v<DTYPE_O, opus::fp8_t> && kHwConvertDiv);
            // Each store covers a complete 128B group across the lanes of groups gid and
            // gid ^ 1, so both must be live together.
            const auto converted = scaled_cast_div<opus::fp8_t>(thread_data, inverted_scale);
            const auto words = __builtin_bit_cast(opus::vector_t<uint32_t,8>, converted);
            opus::vector_t<uint32_t,4> even_words, odd_words;
            const bool odd = (threadIdx.x & 4) != 0;
            // Partner lanes (lane ^ 4) swap halves over DPP rather than LDS.
            opus::static_for<4>([&](auto i) {
                const uint32_t lo = words[i.value];
                const uint32_t hi = words[i.value+4];
                const uint32_t partner = aiter_dpp::move_dpp<uint32_t, 0x164>(odd ? lo : hi);
                even_words[i.value] = odd ? partner : lo;
                odd_words[i.value] = odd ? hi : partner;
            });
            auto buffer_o = opus::make_gmem<uint8_t>(reinterpret_cast<uint8_t*>(out),oob_size);
            const int64_t even_x = kColumnMajorGroups ? x - static_cast<int>(odd) : x;
            const int32_t even_y = kColumnMajorGroups ? y : y - static_cast<int>(odd);
            const int32_t offset0 = static_cast<int32_t>(even_x*ori_cols +
                                        even_y*128 + lane_in_group*16 + (odd ? 64 : 0));
            const auto even_bytes = __builtin_bit_cast(opus::vector_t<uint8_t,16>,even_words);
            const auto odd_bytes = __builtin_bit_cast(opus::vector_t<uint8_t,16>,odd_words);
            opus::store<16>(buffer_o, even_bytes, offset0, 0, opus::number<0>{});
            asm volatile("s_nop 0");
            opus::store<16>(buffer_o, odd_bytes, offset0 + pair_stride, 0, opus::number<0>{});
            asm volatile("s_nop 0");
        }
        else
        {
            using DTYPE_STORE = std::conditional_t<std::is_same_v<DTYPE_O, opus::fp4_t>, uint8_t, DTYPE_O>;
            auto* out_ptr     = reinterpret_cast<DTYPE_STORE*>(out);
            auto store_output = [&](auto& buffer_o, int64_t offset) __attribute__((always_inline)) {
                if constexpr(kMxFp8 && !kHwConvertDiv)
                {
                    store_vector<DTYPE_STORE, DTYPE_I, thread_data_size, RT,
                                 kInterleavedChunks,
                                 kInterleavedChunks ? num_thread_per_group : WARP_SIZE,
                                 kInterleavedChunks ? kChunks : 1, DTYPE_O, true, true>(
                        buffer_o, thread_data, offset, row_scale);
                }
                else if constexpr(kInterleavedChunks)
                {
                    store_vector<DTYPE_STORE, DTYPE_I, thread_data_size, RT, true,
                                 num_thread_per_group, kChunks, DTYPE_O, kStoreTakesDivisor>(
                        buffer_o, thread_data, offset, inverted_scale);
                }
                else
                {
                    store_vector<DTYPE_STORE, DTYPE_I, thread_data_size, RT, false, WARP_SIZE, 1,
                                 DTYPE_O, kStoreTakesDivisor>(
                        buffer_o, thread_data, offset, inverted_scale);
                }
            };

            // Buffer resources expose a 32-bit byte range. For larger outputs, rebase the
            // descriptor to this row and retain the optimized interleaved store mapping.
            constexpr int64_t kDescriptorReach = (int64_t{1} << 32) - 1;
            if(oob_size <= kDescriptorReach)
            {
                auto buffer_o = opus::make_gmem<DTYPE_STORE>(out_ptr, oob_size);
                store_output(buffer_o, row_offset);
            }
            else
            {
                const int64_t out_row_elems =
                    std::is_same_v<DTYPE_O, opus::fp4_t> ? ori_cols / 2 : ori_cols;
                auto buffer_o = opus::make_gmem<DTYPE_STORE>(
                    out_ptr + out_row_offset, out_row_elems * sizeof(DTYPE_STORE));
                store_output(buffer_o, out_thread_offset);
            }

        }

        // Scale write, deferred to last on purpose: address and value were resolved above, so
        // this is a bare store with no arithmetic after it competing for the data stores'
        // registers. See the note at `scale_dst`.
        if(scale_dst != nullptr)
        {
            if(scale_run_in_lds)
                reinterpret_cast<uint8_t*>(s_scale_run)[threadIdx.x / num_thread_per_group] =
                    scale_val;
            else
                *scale_dst = scale_val;
        }
    };   // process

    if constexpr(mx32_tile)
    {
        // 256 threads, one group each: thread = row_in * 8 + col_in, so eight
        // lanes own one row's groups and their 32 B fp8 stores sit back to back.
        static_assert(block_size == 256 && group_size == 32 && num_thread_per_group == 1);
        const int row_in = threadIdx.x / 8;
        const int col_in = threadIdx.x % 8;
        const int64_t gx = static_cast<int64_t>(blockIdx.y) * 32 + row_in;
        constexpr int kTilesX = mx32_tiles_x;
        for(int t = 0; t < kTilesX; ++t)
        {
            const int tile_x = static_cast<int>(blockIdx.x) * kTilesX + t;
            if(tile_x * 8 >= scaleN)
                break;
            const int32_t gy = tile_x * 8 + col_in;
            process(gather(input + gx * ori_row_stride + static_cast<int64_t>(gy) * group_size),
                    gx,
                    gy,
                    gx * scaleN + gy);
            __syncthreads();
            // (x/32)*scaleN_pad*32 + (y/8)*256, with x = 32*by and y = 8*tile_x.
            const int64_t tile_base =
                (static_cast<int64_t>(blockIdx.y) * scaleN_pad + static_cast<int64_t>(tile_x) * 8) *
                32;
            if(threadIdx.x < 16)
            {
                const uint4 word = *reinterpret_cast<const uint4*>(s_mx32 + threadIdx.x * 16);
                *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(scale) + tile_base +
                                          threadIdx.x * 16) = word;
            }
            if constexpr(kTilesX > 1)
                __syncthreads();
        }
        return;
    }

#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    if constexpr(kUseTdmShape)
    {
        // Wave 0 stages the block's groups into shared LDS. It waits on tensorcnt;
        // the following block barrier makes each tile available to all waves.
        //
        // The tile is why this works: under column-major order a wave's kGroupsPerWave
        // groups are that many CONSECUTIVE rows at one y, a plain 2D region one descriptor
        // can move. The hardware then picks transaction sizes instead of us paying the 50%
        // coverage of a b128 whose lanes sit 32B apart.
        __shared__ DTYPE_I tdm_lds[kTdmLdsWaves * kTdmRing * kTdmSlotElems];

        const int wave_id  = threadIdx.x / WARP_SIZE;
        const int lane_grp = (threadIdx.x % WARP_SIZE) / num_thread_per_group;
        DTYPE_I* my_lds    = tdm_lds;
        const int slot_grp = wave_id * kGroupsPerWave + lane_grp;   // group within the tile
        const bool issuer  = (wave_id == 0);

        // Tile t of this wave starts at group base + t * kTdmGroupsPerStep.
        const int64_t block_g0 = static_cast<int64_t>(blockIdx.x) * kTdmGroupsPerBlock;
        const int64_t win_g0  = block_g0;                       // one window for the block
        const int64_t wave_g0 = block_g0 + wave_id * kGroupsPerWave;
        int64_t x0;
        int32_t y0;
        // The launch grid retains the unstaged span. Empty blocks must exit before
        // issuing zero-extent tensor loads and waiting at the block barriers.
        // win_g0 is block-uniform, so all waves take the same exit.
        if(!resolve(win_g0, x0, y0))
            return;

        auto w = opus::make_tdm<TdmWindow>(
            static_cast<u32_t>(reinterpret_cast<u64_t>(my_lds)), input,
            static_cast<u32_t>(ori_cols), static_cast<u32_t>(ori_rows),
            static_cast<u64_t>(ori_row_stride),
            static_cast<u32_t>(y0 * group_size), static_cast<u32_t>(x0));

        // Prime the ring, then for each tile wait only for ITS load. The count left
        // outstanding is what is still in flight behind it -- waiting on <0> instead
        // serialises the ring and gives back most of the gain.
        if(issuer)
        {
            opus::static_for<kTdmRing < kTdmKPT ? kTdmRing : kTdmKPT>([&](auto i) {
                if constexpr(i.value > 0) w.move(kStepMoveCols, kStepMoveRows);
                w.async_load(static_cast<u32_t>((i.value % kTdmRing) * kTdmSlotElems));
            });
        }

        opus::static_for<kTdmKPT>([&](auto k) {
            constexpr int issued    = (k.value + kTdmRing) < kTdmKPT ? (k.value + kTdmRing)
                                                                     : kTdmKPT;
            constexpr int remaining = issued - (k.value + 1);
            // Resolved before the wait: the issuer's barrier arrival gates every wave.
            const int64_t gid = wave_g0 + static_cast<int64_t>(k.value) * kTdmGroupsPerStep
                                + lane_grp;
            int64_t gx;
            int32_t gy;
            const bool valid = resolve(gid, gx, gy);
            DTYPE_I const* slot = my_lds + (k.value % kTdmRing) * kTdmSlotElems
                                 + (wide_group_stores ? slot_grp :
                                    (kTiledTdm ? (slot_grp % kTileRows) * (kTdmGroupsPerStep / kTileRows)
                                               + slot_grp / kTileRows
                                            : slot_grp)) * group_size;
            // Unconditional: the other waves have no tensor ops in flight, and a branch here
            // let the compiler sink the indexing above past the wait.
            __builtin_amdgcn_sched_barrier(0);
            opus::s_wait_tensorcnt<(remaining < 0 ? 0 : remaining)>();
            __builtin_amdgcn_s_barrier();   // publish the tile to the non-issuing waves

            if(valid)
                process(gather(slot), gx, gy, gid);

            if constexpr(k.value + kTdmRing < kTdmKPT)
            {
                // The refill lands in the slot this iteration just read, and the compiler
                // does not model the async DMA as aliasing the ds_reads above -- without
                // this barrier the refill can overwrite the slot while they are still
                // outstanding.
                opus::s_wait_dscnt<0>();
                __builtin_amdgcn_s_barrier();   // all waves done reading before the refill
                if(issuer)
                { w.move(kStepMoveCols, kStepMoveRows); w.async_load(
                    static_cast<u32_t>(((k.value + kTdmRing) % kTdmRing) * kTdmSlotElems)); }
            }
        });
        if constexpr(kTdmScaleTiles)
        {
            // Wait on LDS only; __syncthreads would also drain the data stores. Building
            // the words in registers instead skips this barrier but leaves dword stores
            // 64B apart, measured slower: 1536x7168 fp4 4.38 -> 4.80 us.
            opus::s_wait_dscnt<0>();
            __builtin_amdgcn_s_barrier();
            // (x/32)*scaleN_pad*32 + (y/8)*256, with x = 32*tile_band and y = 16*tile_col.
            const int64_t tile_base =
                (static_cast<int64_t>(tile_band) * scaleN_pad + static_cast<int64_t>(tile_col) * 16) *
                32;
            if(threadIdx.x < 32)
            {
                const uint4 word = *reinterpret_cast<const uint4*>(s_tdm_scale + threadIdx.x * 16);
                *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(scale) + tile_base +
                                          threadIdx.x * 16) = word;
            }
        }
        return;
    }
#endif

    if(scale_run_in_lds)
    {
        if(resolve(groupId, x, y))
            process(gather(input + x * ori_row_stride + y * group_size), x, y, groupId);
        // Wait on LDS only; __syncthreads would also drain the data stores.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        opus::s_wait_dscnt<0>();
#endif
        __builtin_amdgcn_s_barrier();
        // The run starts at thread 0's group and may wrap into the next column. Words
        // need rows and the scale base 4-aligned; otherwise store bytes.
        const bool words = ori_rows % 4 == 0 && reinterpret_cast<uintptr_t>(scale) % 4 == 0;
        const int step   = words ? 4 : 1;
        if(threadIdx.x < WARP_SIZE)
        {
            const int64_t x0 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(x));
            const int32_t y0 = __builtin_amdgcn_readfirstlane(y);
            for(int i = threadIdx.x * step; i < kScaleRun; i += WARP_SIZE * step)
            {
                int64_t gx = x0 + i;
                int32_t gy = y0;
                while(gx >= ori_rows)
                {
                    gx -= ori_rows;
                    ++gy;
                }
                auto* dst = reinterpret_cast<uint8_t*>(scale) + gy * ori_rows + gx;
                if(gy < scaleN)
                {
                    if(words)
                        *reinterpret_cast<uint32_t*>(dst) = s_scale_run[i / 4];
                    else
                        *dst = reinterpret_cast<const uint8_t*>(s_scale_run)[i];
                }
            }
        }
    }
    else
    {
        if(!resolve(groupId, x, y))
            return;
        process(gather(input + x * ori_row_stride + y * group_size), x, y, groupId);
    }
}

__global__ void initializeScale(float *d_data, int size, float value)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        d_data[idx] = value;
    }
}

template <typename DTYPE_I, typename DTYPE_O, int thread_data_size = 16, bool check_tail = false>
__device__ auto data_to_per_row_scale(const DTYPE_I* __restrict__ input,
                                                             const int32_t cols)
{
    static constexpr int32_t vec_size_i =
        thread_data_size == 0 ? 16 / sizeof(DTYPE_O) : thread_data_size;
    static constexpr int32_t vec_size_o =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? vec_size_i / 2 : vec_size_i;
    static constexpr int32_t load_chunk_bytes = sizeof(DTYPE_I) * vec_size_i % 16 == 0 ? 16 : (sizeof(DTYPE_I) * vec_size_i % 8 == 0 ? 8 : 4);
    using vec_i = opus::vector_t<DTYPE_I, vec_size_i>;
    const float inverted_DTYPE_MAX =
        (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    const int64_t row_offset        = blockIdx.x * cols;
    auto const* ptr_i               = reinterpret_cast<DTYPE_I const*>(input + row_offset);
    auto const* input_vecs          = reinterpret_cast<vec_i const*>(ptr_i);
    static constexpr int32_t ooba_i = 4 / sizeof(DTYPE_I);
    const int32_t oob_i             = (cols + ooba_i - 1) / ooba_i * ooba_i;
    auto buffer_i = opus::make_gmem<DTYPE_I>(ptr_i, oob_i * sizeof(DTYPE_I));

    // Only the per-tensor non-dword-aligned path needs scalar row-tail loads.
    auto load_vec = [&](size_t index) {
        if constexpr(check_tail)
        {
            const size_t offset = index * vec_size_i;
            if(offset + vec_size_i > static_cast<size_t>(cols))
            {
                vec_i tail{};
#pragma unroll
                for(int j = 0; j < vec_size_i; ++j)
                    if(offset + j < static_cast<size_t>(cols))
                        tail[j] = ptr_i[offset + j];
                return tail;
            }
        }
        return load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes>(buffer_i, index * vec_size_i);
    };

    // double load core loop start
    const int32_t num_elems_tail = cols % vec_size_i;
    const int32_t num_vecs       = (cols + vec_size_i - 1) / vec_size_i;

    vec_i vec_cur;
    size_t vec_idx    = threadIdx.x;
    size_t vec_stride = BlockSize;
    if(vec_idx < num_vecs)
    {
        if constexpr(check_tail)
            vec_cur = load_vec(vec_idx);
        else
            vec_cur = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes>(buffer_i, vec_idx * vec_size_i);
    }

    float absMax = 0.f;
    if constexpr(thread_data_size == 0)
    {
        vec_i vec_nxt;
        for(vec_idx += vec_stride; vec_idx < num_vecs; vec_idx += vec_stride)
        {
            if constexpr(check_tail)
                vec_nxt = load_vec(vec_idx);
            else
                vec_nxt = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes>(buffer_i, vec_idx * vec_size_i);
            for(size_t j = 0; j < vec_size_i; j++)
            {
                absMax = max(absMax, abs(opus::cast<opus::fp32_t>(vec_cur[j])));
            }
            vec_cur = vec_nxt;
        }
        vec_idx -= vec_stride;
    }
    if(vec_idx < num_vecs)
    {
#pragma unroll
        for(size_t j = 0; j < vec_size_i; j++)
        {
            absMax = max(absMax, abs(opus::cast<opus::fp32_t>(vec_cur[j])));
        }
    }
    // double load core loop end

    absMax = block_reduce<float, aiter::Max, BlockSize, true>(absMax, aiter::Max());

    float row_scale = std::is_same_v<DTYPE_O, opus::fp4_t>
                          ? aiter::fp4_f32_to_e8m0_scale(absMax)
                          : absMax * inverted_DTYPE_MAX;
    // Return the row vector by value. A pointer to the local vec_cur dangles after return.
    return std::make_tuple(row_scale, vec_cur);
}

__device__ __forceinline__ float atomicMaxFloat(float *addr, float value)
  {
    float old;
    old = (value >= 0)
              ? __int_as_float(atomicMax((int *)addr, __float_as_int(value)))
              : __uint_as_float(
                    atomicMin((unsigned int *)addr, __float_as_uint(value)));

    return old;
  }

template <typename DTYPE_I, typename DTYPE_O, bool use_atomic = true>
__global__ void
data_to_scale_kernel(float* __restrict__ scale, const DTYPE_I* __restrict__ input, const int cols)
{
    auto res        = data_to_per_row_scale<DTYPE_I, DTYPE_O, 0>(input, cols);
    float row_scale = std::get<0>(res);
    if(threadIdx.x == 0)
    {
        if constexpr(use_atomic)
            atomicMaxFloat(scale, row_scale);
        else
            scale[blockIdx.x] = row_scale;
    }
}

__global__ void reduce_per_tensor_scale(float* scale, const float* partials, int count)
{
    float maximum = 0.0f;
    for(int64_t i = threadIdx.x; i < count; i += BlockSize)
        maximum = max(maximum, partials[i]);
    maximum = block_reduce<float, aiter::Max, BlockSize, true>(maximum, aiter::Max());
    if(threadIdx.x == 0)
        *scale = maximum;
}

template <typename DTYPE_I, typename DTYPE_O>
__global__ void
data_to_scale_tail_kernel(float* __restrict__ scale,
                          const DTYPE_I* __restrict__ input,
                          const int cols)
{
    auto res        = data_to_per_row_scale<DTYPE_I, DTYPE_O, 0, true>(input, cols);
    float row_scale = std::get<0>(res);
    if(threadIdx.x == 0)
    {
        atomicMaxFloat(scale, row_scale);
    }
}

template <typename DTYPE_I, typename DTYPE_O, bool check_tail = false>
__device__ void scaled_quant_impl(DTYPE_O* __restrict__ out,
                                  const DTYPE_I* __restrict__ input,
                                  const float* __restrict__ scale,
                                  const int32_t cols)
{

    const float inverted_scale =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? (*scale) : __builtin_amdgcn_rcpf(*scale);
    static constexpr int32_t vec_size_i = 16 / sizeof(DTYPE_O);
    static constexpr int32_t vec_size_o =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? vec_size_i / 2 : vec_size_i;

    using vec_i       = opus::vector_t<DTYPE_I, vec_size_i>;
    using DTYPE_STORE = std::conditional_t<std::is_same_v<DTYPE_O, opus::fp4_t>, uint8_t, DTYPE_O>;

    const int64_t row_offset        = blockIdx.x * cols;
    auto const* ptr_i               = reinterpret_cast<DTYPE_I const*>(input + row_offset);
    auto const* input_vecs          = reinterpret_cast<vec_i const*>(ptr_i);
    auto* ptr_o                     = std::is_same_v<DTYPE_O, opus::fp4_t>
                                          ? reinterpret_cast<DTYPE_STORE*>(out + row_offset / 2)
                                          : reinterpret_cast<DTYPE_STORE*>(out + row_offset);
    static constexpr int32_t ooba_i = 4 / sizeof(DTYPE_I);
    static constexpr int32_t ooba_o = 4 / sizeof(DTYPE_O);
    const int32_t oob_i             = (cols + ooba_i - 1) / ooba_i * ooba_i;
    const int32_t oob_o             = (cols + ooba_o - 1) / ooba_o * ooba_o;

    auto buffer_i = opus::make_gmem<DTYPE_I>(ptr_i, oob_i * sizeof(DTYPE_I));
    auto buffer_o = opus::make_gmem<DTYPE_STORE>(ptr_o, oob_o * sizeof(DTYPE_STORE));

    // Only the per-tensor non-dword-aligned path needs scalar row-tail loads.
    auto load_vec = [&](size_t index) {
        if constexpr(check_tail)
        {
            const size_t offset = index * vec_size_i;
            if(offset + vec_size_i > static_cast<size_t>(cols))
            {
                vec_i tail{};
#pragma unroll
                for(int j = 0; j < vec_size_i; ++j)
                    if(offset + j < static_cast<size_t>(cols))
                        tail[j] = ptr_i[offset + j];
                return tail;
            }
        }
        return load_vector_nbytes<DTYPE_I, vec_size_i, 16>(buffer_i, index * vec_size_i);
    };

    auto store_vec = [&](const vec_i& vec, size_t index) {
        if constexpr(check_tail)
        {
            static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> ||
                          std::is_same_v<DTYPE_O, opus::i8_t>);
            const size_t offset = index * vec_size_i;
            if(offset + vec_size_i > static_cast<size_t>(cols))
            {
                // Keep the same FP8 saturation and int8 conversion as store_vector.
                const auto converted = scaled_cast<DTYPE_O>(vec, inverted_scale);
#pragma unroll
                for(int j = 0; j < vec_size_i; ++j)
                    if(offset + j < static_cast<size_t>(cols))
                        ptr_o[offset + j] = converted[j];
                return;
            }
        }
        store_vector<DTYPE_STORE, DTYPE_I, vec_size_i, RT, false, WARP_SIZE, 1, DTYPE_O>(
            buffer_o, vec, index * vec_size_o, inverted_scale);
    };

    // double load core loop start
    const int32_t num_elems_tail = cols % vec_size_i;
    const int32_t num_vecs       = (cols + vec_size_i - 1) / vec_size_i;
    const int32_t tail_thread    = num_vecs % BlockSize;
    vec_i vec_nxt;
    vec_i vec_cur;
    // size_t vec_idx = threadIdx.x * vec_size_i;
    // size_t vec_stride = BlockSize * vec_size_i;
    size_t vec_idx    = threadIdx.x;
    size_t vec_stride = BlockSize;
    if(vec_idx < num_vecs)
    {
        if constexpr(check_tail)
            vec_cur = load_vec(vec_idx);
        else
            vec_cur = load_vector_nbytes<DTYPE_I, vec_size_i, 16>(buffer_i, vec_idx * vec_size_i);
    }

    for(vec_idx += vec_stride; vec_idx < num_vecs; vec_idx += vec_stride)
    {
        if constexpr(check_tail)
            vec_nxt = load_vec(vec_idx);
        else
            vec_nxt = load_vector_nbytes<DTYPE_I, vec_size_i, 16>(buffer_i, vec_idx * vec_size_i);
        if constexpr(check_tail)
            store_vec(vec_cur, vec_idx - vec_stride);
        else
            store_vector<DTYPE_STORE, DTYPE_I, vec_size_i, RT, false, WARP_SIZE, 1, DTYPE_O>(
                buffer_o, vec_cur, (vec_idx - vec_stride) * vec_size_o, inverted_scale);
        vec_cur = vec_nxt;
    }

    if(vec_idx - vec_stride < num_vecs)
    {
        if constexpr(check_tail)
            store_vec(vec_cur, vec_idx - vec_stride);
        else
            store_vector<DTYPE_STORE, DTYPE_I, vec_size_i, RT, false, WARP_SIZE, 1, DTYPE_O>(
                buffer_o, vec_cur, (vec_idx - vec_stride) * vec_size_o, inverted_scale);
    }
    // double load core loop end
}

template <typename DTYPE_I, typename DTYPE_O, int thread_data_size = 16, bool check_tail = false>
__device__ void scaled_quant_vgpr_impl(DTYPE_O* __restrict__ out,
                                       DTYPE_I* __restrict__ input,
                                       const float* __restrict__ scale,
                                       const int cols,
                                       int64_t out_offset)
{

    const float inverted_scale =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? (*scale) : __builtin_amdgcn_rcpf(*scale);
    static constexpr int32_t vec_size_i = thread_data_size;
    static constexpr int32_t vec_size_o =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? vec_size_i / 2 : vec_size_i;

    using vec_i       = opus::vector_t<DTYPE_I, vec_size_i>;
    using DTYPE_STORE = std::conditional_t<std::is_same_v<DTYPE_O, opus::fp4_t>, uint8_t, DTYPE_O>;

    auto const* ptr_i               = reinterpret_cast<DTYPE_I const*>(input);
    auto const* input_vecs          = reinterpret_cast<vec_i const*>(ptr_i);
    auto* out_ptr                   = reinterpret_cast<DTYPE_O*>(out);
    auto* ptr_o                     = std::is_same_v<DTYPE_O, opus::fp4_t>
                                          ? reinterpret_cast<DTYPE_STORE*>(out + out_offset / 2)
                                          : reinterpret_cast<DTYPE_STORE*>(out + out_offset);
    static constexpr int32_t ooba_i = 4 / sizeof(DTYPE_I);
    static constexpr int32_t ooba_o = 4 / sizeof(DTYPE_O);
    const int32_t oob_i             = (cols + ooba_i - 1) / ooba_i * ooba_i;
    const int32_t oob_o             = (cols + ooba_o - 1) / ooba_o * ooba_o;

    auto buffer_o = opus::make_gmem<DTYPE_STORE>(ptr_o, oob_o * sizeof(DTYPE_STORE));
    const int32_t num_vecs = (cols + vec_size_i - 1) / vec_size_i;

    if(threadIdx.x < num_vecs)
    {
        // Only the per-token non-dword-aligned path needs scalar row-tail stores.
        if constexpr(check_tail)
        {
            static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> ||
                          std::is_same_v<DTYPE_O, opus::i8_t>);
            const int32_t offset = threadIdx.x * vec_size_i;
            if(offset + vec_size_i > cols)
            {
                // Keep the same FP8 saturation and int8 conversion as store_vector.
                const auto converted = scaled_cast<DTYPE_O>(*input_vecs, inverted_scale);
#pragma unroll
                for(int j = 0; j < vec_size_i; ++j)
                    if(offset + j < cols)
                        ptr_o[offset + j] = converted[j];
                return;
            }
        }
        store_vector<DTYPE_STORE, DTYPE_I, thread_data_size, RT, false, WARP_SIZE, 1, DTYPE_O>(buffer_o, *input_vecs, threadIdx.x * vec_size_o, inverted_scale);
    }
}

template <typename DTYPE_I, typename DTYPE_O>
__global__ void scaled_quant_kernel(DTYPE_O* __restrict__ out,
                                    const DTYPE_I* __restrict__ input,
                                    const float* __restrict__ scale,
                                    const int cols)
{
    scaled_quant_impl<DTYPE_I>(out, input, scale, cols);
}

template <typename DTYPE_I, typename DTYPE_O>
__global__ void scaled_quant_tail_kernel(DTYPE_O* __restrict__ out,
                                         const DTYPE_I* __restrict__ input,
                                         const float* __restrict__ scale,
                                         const int cols)
{
    scaled_quant_impl<DTYPE_I, DTYPE_O, true>(out, input, scale, cols);
}

template <typename DTYPE_I, typename DTYPE_O, int thread_data_size = 16>
__global__ void
dynamic_per_token_scaled_quant_kernel(DTYPE_O* __restrict__ out,
                                      float* __restrict__ scale,
                                      DTYPE_I* __restrict__ input,
                                      float const* __restrict__ scale_ub,
                                      const int32_t cols,
                                      int32_t const* __restrict__ num_rows = nullptr,
                                      const int32_t num_rows_factor        = 1)
{
    const int token_idx = blockIdx.x;
    if(num_rows != nullptr)
    {
        int32_t rows = *num_rows * num_rows_factor;
        if(token_idx >= rows)
            return;
    }
    auto res         = data_to_per_row_scale<DTYPE_I, DTYPE_O, thread_data_size>(input, cols);
    float row_scale  = std::get<0>(res);
    DTYPE_I* vec_ptr = reinterpret_cast<DTYPE_I*>(&std::get<1>(res));

    if(threadIdx.x == 0)
    {
        if constexpr(std::is_same_v<DTYPE_O, opus::fp4_t>)
        {
            auto* tmp        = reinterpret_cast<uint8_t*>(scale);
            uint8_t exponent = (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0b11111111;
            tmp[token_idx]   = exponent;
        }
        else
        {
            scale[token_idx] = row_scale;
        }
    }

    if constexpr(thread_data_size == 0)
    {
        scaled_quant_impl<DTYPE_I>(out, input, &row_scale, cols);
    }
    else
    {
        const int64_t row_offset = blockIdx.x * cols;
        scaled_quant_vgpr_impl<DTYPE_I, DTYPE_O, thread_data_size>(out, vec_ptr, &row_scale, cols, row_offset);
    }
}

// cols % 4 != 0. The kernel above rounds each row up to whole dwords, so its last vector store
// also writes the first bytes of the next row (past `out` for the last row), and for odd bf16 /
// fp16 widths the row's scale takes one input element past the row. Here the row's last vector
// loads only the row's elements, zero elsewhere, and stores only the row's bytes.
template <typename DTYPE_I, typename DTYPE_O, int thread_data_size = 16>
__global__ void
dynamic_per_token_scaled_quant_tail_kernel(DTYPE_O* __restrict__ out,
                                           float* __restrict__ scale,
                                           DTYPE_I* __restrict__ input,
                                           float const* __restrict__ scale_ub,
                                           const int32_t cols,
                                           int32_t const* __restrict__ num_rows = nullptr,
                                           const int32_t num_rows_factor        = 1)
{
    static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> || std::is_same_v<DTYPE_O, opus::i8_t>);
    const int token_idx = blockIdx.x;
    if(num_rows != nullptr)
    {
        int32_t rows = *num_rows * num_rows_factor;
        if(token_idx >= rows)
            return;
    }
    auto res         = data_to_per_row_scale<DTYPE_I, DTYPE_O, thread_data_size, true>(input, cols);
    float row_scale  = std::get<0>(res);
    DTYPE_I* vec_ptr = reinterpret_cast<DTYPE_I*>(&std::get<1>(res));

    if(threadIdx.x == 0)
        scale[token_idx] = row_scale;

    if constexpr(thread_data_size == 0)
    {
        scaled_quant_impl<DTYPE_I, DTYPE_O, true>(out, input, &row_scale, cols);
    }
    else
    {
        const int64_t row_offset = blockIdx.x * cols;
        scaled_quant_vgpr_impl<DTYPE_I, DTYPE_O, thread_data_size, true>(
            out, vec_ptr, &row_scale, cols, row_offset);
    }
}

// A thread's |x| max over its 8 inputs, the loop data_to_per_row_scale<DTYPE_I, DTYPE_O, 8> runs.
//
// fp16: the result for a signaling NaN input depends on how the compiler lowers that loop. ROCm
// 7.2 widens with v_cvt_f32_f16, which quiets it so the max drops it, while ROCm 7.14 keeps a
// v_max3_f16 chain that passes it on as a quiet NaN. So fp16 runs the same source per vector.
//
// bf16: both lowerings fold v_max_f32 from +0 over |x| widened to f32, the running max in src0
// (v_max_f32 picks between two NaNs by operand position). ROCm 7.2 emits v_max3_f32, which is
// v_max_f32(v_max_f32(S0, S1), S2); ROCm 7.14 rounds the running max back to bf16 after each step,
// an identity on a v_max_f32 result whose operands have zero low halves, at about 1.7x the VALU
// work. So bf16 runs the fold directly, |x| being the source modifier on the widened value.
template <typename DTYPE_I, int vec_size>
__device__ __forceinline__ float per_token_thread_absmax(const opus::vector_t<DTYPE_I, vec_size>& v)
{
    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
    {
        static_assert(vec_size % 2 == 0);
        struct Words
        {
            uint32_t w[vec_size / 2];
        };
        const Words d = __builtin_bit_cast(Words, v);
        float acc;
#pragma unroll
        for(int k = 0; k < vec_size / 2; k++)
        {
            const float lo = __builtin_bit_cast(float, d.w[k] << 16);
            const float hi = __builtin_bit_cast(float, d.w[k] & 0xffff0000u);
            if(k == 0)
                asm("v_max_f32 %0, 0, |%1|" : "=v"(acc) : "v"(lo));
            else
                asm("v_max_f32 %0, %1, |%2|" : "=v"(acc) : "v"(acc), "v"(lo));
            asm("v_max_f32 %0, %1, |%2|" : "=v"(acc) : "v"(acc), "v"(hi));
        }
        // The result feeds a DPP move next; the hazard recognizer does not see into asm.
        asm volatile("s_nop 1" : "+v"(acc));
        return acc;
    }
    else
    {
        float absMax = 0.f;
#pragma unroll
        for(size_t j = 0; j < vec_size; j++)
            absMax = max(absMax, abs(opus::cast<opus::fp32_t>(v[j])));
        return absMax;
    }
}

// Several rows per block for the thread_data_size = 8 shapes (cols <= 8 * BlockSize). One block
// per row leaves most of the block idle there -- a 384-wide row keeps 48 of 256 threads busy --
// so a row gets kRowLanes lanes of one wave instead (two rows per wave at kRowLanes = 32), lane l
// holding the row's vectors l, l + kRowLanes, ... (kVecsPerLane of them), and every thread carries
// kRowsPerThread rows whose loads all issue before the first reduction.
//
// Output and scales match dynamic_per_token_scaled_quant_kernel<DTYPE_I, DTYPE_O, 8> bit for bit,
// including where a NaN partial ends up. Vector l + v * WARP_SIZE is thread l of wave v there;
// block_reduce<BlockSize> runs wave_reduce over each wave and then has lane l combine the results
// of wave l % waves (0.f for the waves past the row's last vector) in a second wave_reduce, so
// every lane can end up with a different value. The NaN path below replays both stages per
// virtual wave v. A row on lanes 0-31 with zeros above gives wave_reduce's lane 63 the value the
// 32-lane form of the same steps (multithread_reduce, 32) leaves on lane 31.
template <typename DTYPE_I, typename DTYPE_O, int kRowLanes, int kVecsPerLane, int kRowsPerThread>
__global__ void __launch_bounds__(BlockSize)
dynamic_per_token_scaled_quant_multirow_kernel(DTYPE_O* __restrict__ out,
                                               float* __restrict__ scale,
                                               DTYPE_I const* __restrict__ input,
                                               const int32_t rows,
                                               const int32_t cols,
                                               int32_t const* __restrict__ num_rows,
                                               const int32_t num_rows_factor)
{
#if defined(__gfx942__)
    static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> || std::is_same_v<DTYPE_O, opus::i8_t>);
    static constexpr int32_t vec_size      = 8;
    static constexpr int32_t waves         = BlockSize / WARP_SIZE;
    static constexpr int32_t rows_per_wave = WARP_SIZE / kRowLanes;
    static constexpr int32_t rows_per_step = waves * rows_per_wave;
    static_assert(kVecsPerLane <= waves && WARP_SIZE % waves == 0);
    static_assert(kRowLanes == WARP_SIZE || (kRowLanes == 32 && WARP_SIZE == 64 && kVecsPerLane == 1));
    using vec_i = opus::vector_t<DTYPE_I, vec_size>;
    static constexpr int32_t ooba_i = 4 / sizeof(DTYPE_I);
    static constexpr int32_t ooba_o = 4 / sizeof(DTYPE_O);
    const float inverted_DTYPE_MAX  = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    int32_t valid_rows = rows;
    if(num_rows != nullptr)
        valid_rows = min(rows, *num_rows * num_rows_factor);
    const int32_t num_vecs = (cols + vec_size - 1) / vec_size;
    const int32_t oob_i    = (cols + ooba_i - 1) / ooba_i * ooba_i;
    const int32_t oob_o    = (cols + ooba_o - 1) / ooba_o * ooba_o;
    const int32_t lane     = threadIdx.x % WARP_SIZE;
    const int32_t row_lane = lane % kRowLanes;
    const int32_t half     = lane / kRowLanes;
    // Wave-uniform: keeps the buffer descriptors in SGPRs. The rows_per_wave rows of a wave share
    // one; with two, cols % 8 == 0 (host side) keeps every vector inside its row.
    const int64_t first_row = static_cast<int64_t>(blockIdx.x) * rows_per_step * kRowsPerThread +
                              __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE) * rows_per_wave;
    auto live_rows = [&](int64_t wave_row) {
        const int64_t n = valid_rows - wave_row;
        return static_cast<uint32_t>(n <= 0 ? 0 : (n < rows_per_wave ? n : rows_per_wave));
    };
    // Element offset of vector v of this lane's row; past num_vecs it must miss both rows.
    auto vec_offset = [&](int v) {
        const int32_t vec_idx = row_lane + v * kRowLanes;
        if constexpr(rows_per_wave == 1)
            return vec_idx * vec_size;
        else
            return vec_idx < num_vecs ? half * cols + vec_idx * vec_size : 0x3ffffff0;
    };

    // Rows past valid_rows get no buffer bytes and vectors past num_vecs lie past them, so both
    // load zeros and give the +0.f partial an idle thread has there.
    vec_i vec_cur[kRowsPerThread][kVecsPerLane];
    float partial[kRowsPerThread][kVecsPerLane];
    bool nan_partial = false;
    float prev       = 0.f;
#pragma unroll
    for(int r = 0; r < kRowsPerThread; r++)
    {
        const int64_t wave_row = first_row + r * rows_per_step;
        auto buffer_i          = opus::make_gmem<DTYPE_I>(input + wave_row * cols,
                                                 live_rows(wave_row) * oob_i * sizeof(DTYPE_I));
#pragma unroll
        for(int v = 0; v < kVecsPerLane; v++)
            vec_cur[r][v] = load_vector_nbytes<DTYPE_I, vec_size, 16>(buffer_i, vec_offset(v));
    }
#pragma unroll
    for(int r = 0; r < kRowsPerThread; r++)
#pragma unroll
        for(int v = 0; v < kVecsPerLane; v++)
        {
            // Each vector's max waits on the previous one, so the compiler cannot pack the maxes
            // of two vectors into v_pk_max_f16, which handles a signaling NaN differently from
            // the one-row kernel's single loop.
            if(r + v > 0)
                asm("" : "+v"(vec_cur[r][v]) : "v"(prev));
            partial[r][v] = per_token_thread_absmax<DTYPE_I, vec_size>(vec_cur[r][v]);
            prev          = partial[r][v];
            nan_partial |= __builtin_isnan(partial[r][v]);
        }

    // x on the last lane of this lane's row.
    auto row_last_lane = [&](float x) {
        const float a = __builtin_bit_cast(
            float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), kRowLanes - 1));
        if constexpr(rows_per_wave == 1)
            return a;
        const float b = __builtin_bit_cast(
            float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), WARP_SIZE - 1));
        return half == 0 ? a : b;
    };
    float absMax[kRowsPerThread];
    if(__any(nan_partial))
    {
        // Only a NaN partial (it takes a signaling NaN input) makes the order of the
        // (local > remote ? local : remote) steps visible.
        const int32_t q = lane % waves;
#pragma unroll
        for(int r = 0; r < kRowsPerThread; r++)
        {
            float local = 0.f;
#pragma unroll
            for(int v = 0; v < kVecsPerLane; v++)
            {
                float w;
                if constexpr(rows_per_wave == 1)
                    w = wave_reduce<float, aiter::Max, WARP_SIZE, false>(partial[r][v], aiter::Max());
                else
                    w = multithread_reduce<float, aiter::Max, WARP_SIZE, false>(
                        partial[r][v], aiter::Max(), kRowLanes);
                const float wave_result = row_last_lane(w);
                if(q == v)
                    local = wave_result;
            }
            absMax[r] = wave_reduce<float, aiter::Max, waves, true>(local, aiter::Max());
        }
    }
    else
    {
        // Without one both stages give every lane the plain maximum, which a v_max_f32 chain gets
        // too. The one value it could differ on is an f32 denormal, and that becomes the same +0
        // scale below either way (the module builds with -fgpu-flush-denormals-to-zero).
#pragma unroll
        for(int r = 0; r < kRowsPerThread; r++)
        {
            float m = partial[r][0];
#pragma unroll
            for(int v = 1; v < kVecsPerLane; v++)
                m = max(m, partial[r][v]);
            absMax[r] = row_last_lane(multithread_reduce_max_dpp<kRowLanes, false>(m));
        }
    }

#pragma unroll
    for(int r = 0; r < kRowsPerThread; r++)
    {
        const int64_t wave_row = first_row + r * rows_per_step;
        const int64_t row      = wave_row + half;
        if(row >= valid_rows)
            continue;
        const float row_scale = absMax[r] * inverted_DTYPE_MAX;
        if(row_lane == 0)
            scale[row] = row_scale;
        const float inverted_scale = __builtin_amdgcn_rcpf(row_scale);
        auto buffer_o              = opus::make_gmem<DTYPE_O>(out + wave_row * cols,
                                                 live_rows(wave_row) * oob_o * sizeof(DTYPE_O));
#pragma unroll
        for(int v = 0; v < kVecsPerLane; v++)
        {
            if(row_lane + v * kRowLanes < num_vecs)
                store_vector<DTYPE_O, DTYPE_I, vec_size, RT, false, WARP_SIZE, 1, DTYPE_O>(
                    buffer_o, vec_cur[r][v], vec_offset(v), inverted_scale);
        }
    }
#else
    // Measured and launched on gfx942 only (per_token_multirow_enabled).
    __builtin_trap();
#endif
}

template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size = 16>
__device__ auto
smooth_data_to_per_row_scale(const DTYPE_I* __restrict__ input,
                             const float* __restrict__ smooth_scale,
                             int32_t smscale_map_idx,
                             const int32_t cols)
{
    static constexpr int32_t vec_size_i =
        thread_data_size == 0 ? 16 / sizeof(DTYPE_O) : thread_data_size;
    static constexpr int32_t vec_size_o =
        std::is_same_v<DTYPE_O, opus::fp4_t> ? vec_size_i / 2 : vec_size_i;
    using vec_s = opus::vector_t<float, vec_size_i>;
    const float inverted_DTYPE_MAX =
        (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    auto const* ptr_smscale = reinterpret_cast<float const*>(smooth_scale + smscale_map_idx * cols);
    auto const* smscale_vecs = reinterpret_cast<vec_s const*>(ptr_smscale);
    auto buffer_s = opus::make_gmem<float>(ptr_smscale, cols * sizeof(float));

    vec_s smscale_cur;
    size_t vec_idx = threadIdx.x;
    float absMax   = aiter::kAmaxFloor;
    smscale_cur = load_vector_nbytes<float, thread_data_size, 16>(buffer_s, vec_idx * vec_size_i);
#pragma unroll
    for(size_t j = 0; j < vec_size_i; j++)
    {
        smscale_cur[j] = opus::cast<opus::fp32_t>(input[j]) * smscale_cur[j];
        absMax         = max(absMax, abs(smscale_cur[j]));
    }

    absMax = block_reduce<float, aiter::Max, block_size, true>(absMax, aiter::Max());

    float row_scale = std::is_same_v<DTYPE_O, opus::fp4_t>
                          ? aiter::fp4_f32_to_e8m0_scale(absMax)
                          : absMax * inverted_DTYPE_MAX;
    // Return by value. A pointer to the local smscale_cur dangles after return.
    return std::make_tuple(row_scale, smscale_cur);
}

template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size = 16, bool transpose_out_dim01 = false, bool has_smscale_map = false, bool has_smscale_hash = false, int max_smscale_map_hash_size = 1024>
__global__ void smooth_per_token_scaled_quant_kernel(DTYPE_O* __restrict__ out,
                                                     float* __restrict__ scale,
                                                     DTYPE_I* __restrict__ input,
                                                     float* __restrict__ smooth_scale,
                                                     int* __restrict__ smooth_scale_map,
                                                     int* __restrict__ smooth_scale_map_hash,
                                                     const int32_t num_tg,
                                                     const int32_t cols,
                                                     int32_t const* __restrict__ num_rows = nullptr,
                                                     const int32_t num_rows_factor        = 1,
                                                     const int32_t input_dim0             = 1,
                                                     const int32_t input_dim1             = 1,
                                                     const int32_t input_stride0_cols     = 1,
                                                     const int32_t input_stride1_cols     = 1,
                                                     const int32_t out_stride0_cols       = 1,
                                                     const int32_t out_stride1_cols       = 1,
                                                     const int32_t smooth_scale_map_hash_size = 256,
                                                     const int64_t out_row_stride0        = 1,
                                                     const int64_t out_row_stride1        = 1)
{
    __shared__ int32_t smooth_scale_map_hash_shared[1024];
    // const int num_tg = gridDim.x;
    int rows = num_rows == nullptr ? input_dim0 * input_dim1 : *num_rows * num_rows_factor;
    if constexpr(has_smscale_hash)
    {
        auto buffer_hash = opus::make_gmem<int>(smooth_scale_map_hash, smooth_scale_map_hash_size * sizeof(int));
        constexpr int32_t async_load_num = (max_smscale_map_hash_size + block_size - 1) / block_size;
        static_assert(max_smscale_map_hash_size <= 1024, "max_smscale_map_hash_size must be less than 1024");
        #pragma unroll
        for(int i = 0; i < async_load_num; i++)
        {
#if defined(__GFX9__)
            const int lds_ptr_sgpr = __builtin_amdgcn_readfirstlane((reinterpret_cast<uintptr_t>((smooth_scale_map_hash_shared + threadIdx.x / WARP_SIZE * WARP_SIZE + i * block_size))));
            uint32_t offset = threadIdx.x * sizeof(int) + i * block_size * sizeof(int);
            asm volatile( "s_mov_b32 m0 %0\n\t"
                "buffer_load_dword %1, %2, 0 offen offset:0 lds\n\t"
                ::"s"(lds_ptr_sgpr), "v"(offset), "s"(buffer_hash.cached_rsrc): "memory", "m0");
#else
            buffer_hash.async_load(smooth_scale_map_hash_shared + threadIdx.x + i * block_size, threadIdx.x + i * block_size);
#endif
        }
    }

    const int rows_per_tg = rows / num_tg;
    const int remainder   = rows - rows_per_tg * num_tg;
    const int chunk_start = blockIdx.x < remainder
                          ? blockIdx.x * (rows_per_tg + 1)
                          : remainder * (rows_per_tg + 1) + (blockIdx.x - remainder) * rows_per_tg;
    const int chunk_size  = rows_per_tg + (blockIdx.x < remainder ? 1 : 0);
    const int chunk_end   = chunk_start + chunk_size;
    const int lane_idx    = threadIdx.x % WARP_SIZE;

    int smscale_map_idx_list = 0;
    int pre_real_token_idx = -1;
    static constexpr int32_t vec_size_i =
        thread_data_size == 0 ? 16 / sizeof(DTYPE_O) : thread_data_size;
    static constexpr int32_t load_chunk_bytes = sizeof(DTYPE_I) * vec_size_i % 16 == 0 ? 16 : (sizeof(DTYPE_I) * vec_size_i % 8 == 0 ? 8 : 4);
    using vec_i = opus::vector_t<DTYPE_I, vec_size_i>;
    using vec_f = opus::vector_t<float, vec_size_i>;
    // Outside the loop: a row of the same token as the row before it does not load again.
    vec_f vec_input_f;
    float* input_f_ptr = reinterpret_cast<float*>(&vec_input_f);
    for(int i = 0; i < chunk_size; i++)
    {
        int i_rem = i & (WARP_SIZE - 1);
        if constexpr(has_smscale_map)
        {
            if (i_rem == 0)
            {
                auto buffer_map = opus::make_gmem<int>(smooth_scale_map + chunk_start, chunk_size * sizeof(int));
                smscale_map_idx_list = buffer_map.load(lane_idx + i)[0];
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
                opus::s_wait_loadcnt(opus::number<0>{});
#else
                opus::s_waitcnt_vmcnt(opus::number<0>{});
#endif
                if (i == 0)
                {
                    __syncthreads();
                }
                if constexpr(has_smscale_hash)
                {
                    smscale_map_idx_list = smooth_scale_map_hash_shared[smscale_map_idx_list];
                }
            }
            
        }
        int token_idx = chunk_start + i;
        int idx_input_dim0 = token_idx / input_dim1;
        int idx_input_dim1 = token_idx % input_dim1;
        int real_token_idx = idx_input_dim1 * input_stride1_cols +
                            idx_input_dim0 * input_stride0_cols;
        int32_t smscale_map_idx = __builtin_amdgcn_readlane(smscale_map_idx_list, i_rem);
       
        if (smscale_map_idx < 0)
        {
            continue;
        }
        if (real_token_idx != pre_real_token_idx)
        {
            pre_real_token_idx = real_token_idx;
            auto buffer_input = opus::make_gmem<DTYPE_I>(input + (int64_t)real_token_idx * (int64_t)cols, cols * sizeof(DTYPE_I));
            vec_i vec_input = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes, RT>(buffer_input, threadIdx.x * vec_size_i);
            for(int i = 0; i < vec_size_i; i++)
            {
                vec_input_f[i] = opus::cast<opus::fp32_t>(vec_input[i]);
            }
        }
        // block_reduce stages the waves' partial maxima in LDS with its only barrier after the
        // write: wait until every wave has read the previous row's partials before this row's
        // are written, or a wave that is behind quantizes its part of that row with this row's
        // maximum (seen on gfx942 with the GPU shared between processes).
        if constexpr(block_size > WARP_SIZE)
        {
            if(i > 0)
                __syncthreads();
        }
        auto res = smooth_data_to_per_row_scale<float, DTYPE_O, block_size, thread_data_size>(
            input_f_ptr, smooth_scale, smscale_map_idx, cols);
        float row_scale = std::get<0>(res);
        float* vec_ptr  = reinterpret_cast<float*>(&std::get<1>(res));

        // out_token_idx indexes the row's scale; out_offset is where the row starts in out, in
        // elements. They differ only when the output rows are padded (see the host function).
        int out_token_idx;
        int64_t out_offset;
        if constexpr(transpose_out_dim01)
        {   
            int idx_out_dim0 = token_idx / input_dim0;
            int idx_out_dim1 = token_idx % input_dim0;
            out_token_idx = idx_out_dim1 * out_stride1_cols +
                            idx_out_dim0 * out_stride0_cols;
            out_offset    = idx_out_dim1 * out_row_stride1 +
                            idx_out_dim0 * out_row_stride0;
        }
        else
        {
            out_token_idx = idx_input_dim1 * out_stride1_cols +
                            idx_input_dim0 * out_stride0_cols;
            out_offset    = idx_input_dim1 * out_row_stride1 +
                            idx_input_dim0 * out_row_stride0;
        }
        if(threadIdx.x == 0)
        {
            if constexpr(std::is_same_v<DTYPE_O, opus::fp4_t>)
            {
                auto* tmp        = reinterpret_cast<uint8_t*>(scale);
                uint8_t exponent = (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0b11111111;
                tmp[out_token_idx]   = exponent;
            }
            else
            {
                scale[out_token_idx] = row_scale;
            }
        }

        scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(out, vec_ptr, &row_scale, cols, out_offset);
    }
}

// One row a thread group with every argument in registers: two forms of
// smooth_per_token_scaled_quant_kernel for the launches where the host gives each row its own
// group (grid == rows), without hash, num_rows or a transposed out.
// The compiler preloads the first 14 dwords of a kernel's arguments into registers; an argument
// past them is fetched by a scalar load inside the kernel and waited for before the row's first
// load. The general kernel takes 28 dwords and derives a chunk of rows from rows / num_tg, then
// loops over it. Measured on gfx950, from 5 thread groups on the device time of a launch is a
// floor plus one group's latency, so those instructions in front of the first store are paid in
// full. Here the row is blockIdx.x: no chunk split and no row loop, and the arguments fit 13
// (2D) / 14 (map) dwords.
// The row work is the general kernel's own (the same loads, the arithmetic of
// smooth_data_to_per_row_scale in the same order per element, scaled_quant_vgpr_impl), so the
// bytes are the same. What differs is when the loads are issued: the input and the smooth scale
// are both in flight before either is waited for, where the general kernel waits for the input
// and converts it before it issues the scale load.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size>
__device__ __forceinline__ auto smooth_quant_lean_load(DTYPE_I const* __restrict__ input_row,
                                                       const int32_t cols)
{
    static constexpr int32_t load_chunk_bytes =
        sizeof(DTYPE_I) * thread_data_size % 16 == 0
            ? 16
            : (sizeof(DTYPE_I) * thread_data_size % 8 == 0 ? 8 : 4);
    auto buffer_input = opus::make_gmem<DTYPE_I>(input_row, cols * sizeof(DTYPE_I));
    return load_vector_nbytes<DTYPE_I, thread_data_size, load_chunk_bytes, RT>(
        buffer_input, threadIdx.x * thread_data_size);
}

// The row's smooth scale vector, loaded like smooth_data_to_per_row_scale loads it. The lean
// kernels issue this load themselves so that it is in flight together with the input load.
template <int thread_data_size>
__device__ __forceinline__ auto smooth_quant_lean_load_scale(float const* __restrict__ smooth_scale,
                                                            const int32_t smscale_map_idx,
                                                            const int32_t cols)
{
    auto const* ptr_smscale = reinterpret_cast<float const*>(smooth_scale + smscale_map_idx * cols);
    auto buffer_s           = opus::make_gmem<float>(ptr_smscale, cols * sizeof(float));
    return load_vector_nbytes<float, thread_data_size, 16>(buffer_s,
                                                           threadIdx.x * thread_data_size);
}

// The row maximum of the lean kernels: block_reduce<float, aiter::Max, block_size, true>'s
// value in fewer instructions. Every lane's partial maximum is a number, never a NaN (it starts
// from kAmaxFloor and a max drops a NaN operand; the products are never signaling), and it is
// at least kAmaxFloor, so the maximum over the lanes does not depend on how it is formed: the
// compare + select steps of wave_reduce and a v_max_f32 give the same bits.
// On gfx9 (wave 64) one reduce step is a single v_max_f32 with the DPP source (wave_reduce:
// v_mov_b32_dpp, v_cmp_gt_f32, v_cndmask_b32, with the wait states a DPP needs after each),
// the steps are wave_reduce's six, and the row maximum is read from the last lane into a scalar
// register instead of being spread by a ds_bpermute_b32 that every lane waits for. bound_ctrl:1
// makes a missing DPP source 0, which a maximum of positive numbers ignores. A DPP needs two
// wait states after the VALU write of its source, and the assembler does not add them inside
// an asm statement (see multithread_reduce_max_dpp in hip_reduce.h): they are spelled out.
// A group of 4 waves still passes its 4 wave maxima through LDS behind one barrier, as
// block_reduce does; every lane then reads one of them and two steps give each quad all four.
// Other targets and group sizes call block_reduce.
#if defined(__GFX9__)
#define SMOOTH_QUANT_LEAN_DPP_STEP(dpp_mod) "s_nop 1\n\tv_max_f32 %0, %0, %0 " dpp_mod " bound_ctrl:1\n\t"
// clang-format off
#define SMOOTH_QUANT_LEAN_DPP_MAX_4                                                    \
    SMOOTH_QUANT_LEAN_DPP_STEP("quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")       \
    SMOOTH_QUANT_LEAN_DPP_STEP("quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
#define SMOOTH_QUANT_LEAN_DPP_MAX_64                                                   \
    SMOOTH_QUANT_LEAN_DPP_MAX_4                                                        \
    SMOOTH_QUANT_LEAN_DPP_STEP("row_half_mirror row_mask:0xf bank_mask:0xf")           \
    SMOOTH_QUANT_LEAN_DPP_STEP("row_mirror row_mask:0xf bank_mask:0xf")                \
    SMOOTH_QUANT_LEAN_DPP_STEP("row_bcast:15 row_mask:0xf bank_mask:0xf")              \
    SMOOTH_QUANT_LEAN_DPP_STEP("row_bcast:31 row_mask:0xf bank_mask:0xf")
// clang-format on
#endif
template <int block_size>
__device__ __forceinline__ float smooth_quant_lean_max(float absMax)
{
#if defined(__GFX9__)
    if constexpr(WARP_SIZE == 64 && (block_size == WARP_SIZE || block_size == 4 * WARP_SIZE))
    {
        // The wave's maximum is on its last lane.
        asm volatile(SMOOTH_QUANT_LEAN_DPP_MAX_64 : "+v"(absMax));
        if constexpr(block_size == WARP_SIZE)
        {
            return __builtin_bit_cast(
                float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, absMax), WARP_SIZE - 1));
        }
        else
        {
            __shared__ float smem[4];
            const int wave_id = threadIdx.x / WARP_SIZE;
            const int lane_id = threadIdx.x % WARP_SIZE;
            if(lane_id == WARP_SIZE - 1)
            {
                smem[wave_id] = absMax;
            }
            __syncthreads();
            absMax = smem[lane_id % 4];
            asm volatile(SMOOTH_QUANT_LEAN_DPP_MAX_4 : "+v"(absMax));
            return absMax;
        }
    }
#endif
    return block_reduce<float, aiter::Max, block_size, true>(absMax, aiter::Max());
}
#if defined(__GFX9__)
#undef SMOOTH_QUANT_LEAN_DPP_MAX_64
#undef SMOOTH_QUANT_LEAN_DPP_MAX_4
#undef SMOOTH_QUANT_LEAN_DPP_STEP
#endif

// smooth_data_to_per_row_scale's arithmetic (input as float times smooth scale, block max,
// max * 1 / dtype max) on two vectors that are already loaded, then the general kernel's stores.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size>
__device__ __forceinline__ void
smooth_quant_lean_row(DTYPE_O* __restrict__ out,
                      float* __restrict__ scale,
                      const opus::vector_t<DTYPE_I, thread_data_size>& vec_input,
                      opus::vector_t<float, thread_data_size> smscale_cur,
                      const int32_t cols,
                      const int32_t out_token_idx,
                      const int64_t out_offset,
                      const bool write = true)
{
    const float inverted_DTYPE_MAX = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));
    float absMax                   = aiter::kAmaxFloor;
#pragma unroll
    for(int j = 0; j < thread_data_size; j++)
    {
        smscale_cur[j] = static_cast<float>(vec_input[j]) * smscale_cur[j];
        absMax         = max(absMax, abs(smscale_cur[j]));
    }
    absMax = smooth_quant_lean_max<block_size>(absMax);
    float row_scale = absMax * inverted_DTYPE_MAX;
    // The empty asm statement takes row_scale in a register: everything it is computed from
    // (both loads) stays in front of the test below. Without it the compiler moves the loads
    // behind the test, i.e. behind the wait for the id.
    asm volatile("" : : "v"(row_scale));
    if(!write)
        return;
    if(threadIdx.x == 0)
    {
        scale[out_token_idx] = row_scale;
    }
    scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(
        out, reinterpret_cast<float*>(&smscale_cur), &row_scale, cols, out_offset);
}

// No map and one row per input_dim0 index (a 2D input): the row index is the token index, so
// there is no division. out_row_stride0 is where a row starts in out, in elements (padded rows
// included); out_stride0_cols is the stride of its scale. 13 dwords of arguments.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_lean_2d_kernel(DTYPE_O* __restrict__ out,
                                             float* __restrict__ scale,
                                             DTYPE_I const* __restrict__ input,
                                             float const* __restrict__ smooth_scale,
                                             const int64_t out_row_stride0,
                                             const int32_t cols,
                                             const int32_t input_stride0_cols,
                                             const int32_t out_stride0_cols)
{
    const int32_t token_idx      = blockIdx.x;
    const int32_t real_token_idx = token_idx * input_stride0_cols;
    // Both loads are issued before either is waited for.
    const auto vec_input = smooth_quant_lean_load<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
        input + (int64_t)real_token_idx * (int64_t)cols, cols);
    const auto vec_smscale = smooth_quant_lean_load_scale<thread_data_size>(smooth_scale, 0, cols);
    smooth_quant_lean_row<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
        out, scale, vec_input, vec_smscale, cols,
        token_idx * out_stride0_cols, token_idx * out_row_stride0);
}

// With a map: 5 pointers and 4 dwords of 16-bit fields the host checks to fit:
// cols_dim1 = cols | input_dim1 << 16, in_strides = input_stride0_cols | input_stride1_cols << 16,
// out_strides = out_stride0_cols | out_stride1_cols << 16, and dim1_recip =
// ceil(2^31 / input_dim1), which gives token / input_dim1 as the high half of one multiply:
// floor(2 * token * dim1_recip / 2^32) is exact while token * input_dim1 < 2^31 (host check).
// The host also checks that a row of out starts at its scale index times cols and that this
// index fits int32. A row whose id is negative is left alone, as in the general kernel.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_lean_map_kernel(DTYPE_O* __restrict__ out,
                                              float* __restrict__ scale,
                                              DTYPE_I const* __restrict__ input,
                                              float const* __restrict__ smooth_scale,
                                              int const* __restrict__ smooth_scale_map,
                                              const uint32_t cols_dim1,
                                              const uint32_t in_strides,
                                              const uint32_t out_strides,
                                              const uint32_t dim1_recip)
{
    const uint32_t token_idx = blockIdx.x;
    auto buffer_map = opus::make_gmem<int>(smooth_scale_map + token_idx, sizeof(int));
    const int32_t smscale_map_idx = buffer_map.load(0)[0];

    const int32_t cols                = static_cast<int32_t>(cols_dim1 & 0xffffu);
    const uint32_t input_dim1         = cols_dim1 >> 16;
    const uint32_t input_stride0_cols = in_strides & 0xffffu;
    const uint32_t input_stride1_cols = in_strides >> 16;
    const uint32_t out_stride0_cols   = out_strides & 0xffffu;
    const uint32_t out_stride1_cols   = out_strides >> 16;

    const uint32_t idx_input_dim0 = __umulhi(token_idx << 1, dim1_recip);
    const uint32_t idx_input_dim1 = token_idx - idx_input_dim0 * input_dim1;
    const int32_t real_token_idx  = static_cast<int32_t>(idx_input_dim1 * input_stride1_cols +
                                                         idx_input_dim0 * input_stride0_cols);
    const int32_t out_token_idx   = static_cast<int32_t>(idx_input_dim1 * out_stride1_cols +
                                                         idx_input_dim0 * out_stride0_cols);

    // Neither the input row nor the row's arithmetic needs the sign of the id: the input load
    // is issued while the id load is in flight and the scale load as soon as the id is there
    // (the general kernel waits for the id, then for the input, then for the scale). Only the
    // stores are skipped for a negative id, which then reads scale row 0 and writes nothing.
    const auto vec_input = smooth_quant_lean_load<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
        input + (int64_t)real_token_idx * (int64_t)cols, cols);
    const auto vec_smscale = smooth_quant_lean_load_scale<thread_data_size>(
        smooth_scale, max(smscale_map_idx, 0), cols);
    smooth_quant_lean_row<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
        out, scale, vec_input, vec_smscale, cols,
        out_token_idx, (int64_t)out_token_idx * (int64_t)cols, smscale_map_idx >= 0);
}

// The lean kernels for one-wave launches with more rows than thread groups: a group takes
// group_rows consecutive rows (the last group what is left) and runs them side by side in
// straight-line code instead of a row loop. All the group's loads are issued before the first row
// is reduced, so the rows of a group share one memory round trip (the general kernel waits for
// each row's id, input and smooth scale in turn, and for the row before it). Row slots past the
// last row repeat the group's last row and store nothing. Per element the arithmetic is
// smooth_quant_lean_row's, i.e. the general kernel's: same bytes. One wave only: the row max is
// a wave reduce, there is no barrier between the rows.
template <typename DTYPE_I, int thread_data_size>
__device__ __forceinline__ float
smooth_quant_lean_rows_scale(const opus::vector_t<DTYPE_I, thread_data_size>& vec_input,
                             opus::vector_t<float, thread_data_size>& smscale_cur,
                             const float inverted_DTYPE_MAX)
{
    float absMax = aiter::kAmaxFloor;
#pragma unroll
    for(int j = 0; j < thread_data_size; j++)
    {
        smscale_cur[j] = static_cast<float>(vec_input[j]) * smscale_cur[j];
        absMax         = max(absMax, abs(smscale_cur[j]));
    }
    absMax = smooth_quant_lean_max<WARP_SIZE>(absMax);
    return absMax * inverted_DTYPE_MAX;
}

// 2D form: the arguments of smooth_per_token_scaled_quant_lean_2d_kernel and the row count
// (14 dwords). The host launches ceil(rows / group_rows) groups. The smooth scale is the same
// for every row and is loaded once.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size, int group_rows>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_lean_2d_rows_kernel(DTYPE_O* __restrict__ out,
                                                  float* __restrict__ scale,
                                                  DTYPE_I const* __restrict__ input,
                                                  float const* __restrict__ smooth_scale,
                                                  const int64_t out_row_stride0,
                                                  const int32_t cols,
                                                  const int32_t input_stride0_cols,
                                                  const int32_t out_stride0_cols,
                                                  const int32_t rows)
{
    // One wave a group. A wave-32 device pass compiles this kernel too (the host pass names it)
    // but the host never launches it there (one_wave_ok).
    static_assert((block_size == WARP_SIZE || WARP_SIZE != 64) && group_rows <= block_size);
    const float inverted_DTYPE_MAX = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));
    const int32_t first = blockIdx.x * group_rows;
    const int32_t last  = min(first + group_rows, rows) - 1;
    opus::vector_t<DTYPE_I, thread_data_size> vec_input[group_rows];
    opus::vector_t<float, thread_data_size> vec_scaled[group_rows];
    float row_scale[group_rows];
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        const int32_t token_idx      = min(first + r, last);
        const int32_t real_token_idx = token_idx * input_stride0_cols;
        vec_input[r] = smooth_quant_lean_load<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
            input + (int64_t)real_token_idx * (int64_t)cols, cols);
    }
    const auto vec_smscale = smooth_quant_lean_load_scale<thread_data_size>(smooth_scale, 0, cols);
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        vec_scaled[r] = vec_smscale;
        row_scale[r]  = smooth_quant_lean_rows_scale<DTYPE_I, thread_data_size>(
            vec_input[r], vec_scaled[r], inverted_DTYPE_MAX);
    }
    // As in smooth_quant_lean_row: keeps every row's loads in front of the tests below.
#pragma unroll
    for(int r = 0; r < group_rows; r++)
        asm volatile("" : : "v"(row_scale[r]));
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        const int32_t token_idx = first + r;
        if(token_idx > last)
            continue;
        if(threadIdx.x == 0)
        {
            scale[token_idx * out_stride0_cols] = row_scale[r];
        }
        scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(
            out, reinterpret_cast<float*>(&vec_scaled[r]), &row_scale[r], cols,
            token_idx * out_row_stride0);
    }
}

// Map form: 5 pointers and 4 dwords, cols_dim1 / out_strides / dim1_recip as in
// smooth_per_token_scaled_quant_lean_map_kernel and in_strides_dim0 = input_stride0_cols |
// input_stride1_cols << 8 | input_dim0 << 16 (the host checks the fields fit), which gives the
// row count as input_dim0 * input_dim1. A row whose id is negative stores nothing.
template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size, int group_rows>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_lean_map_rows_kernel(DTYPE_O* __restrict__ out,
                                                   float* __restrict__ scale,
                                                   DTYPE_I const* __restrict__ input,
                                                   float const* __restrict__ smooth_scale,
                                                   int const* __restrict__ smooth_scale_map,
                                                   const uint32_t cols_dim1,
                                                   const uint32_t in_strides_dim0,
                                                   const uint32_t out_strides,
                                                   const uint32_t dim1_recip)
{
    // One wave a group. A wave-32 device pass compiles this kernel too (the host pass names it)
    // but the host never launches it there (one_wave_ok).
    static_assert((block_size == WARP_SIZE || WARP_SIZE != 64) && group_rows <= block_size);
    const float inverted_DTYPE_MAX    = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));
    const int32_t cols                = static_cast<int32_t>(cols_dim1 & 0xffffu);
    const uint32_t input_dim1         = cols_dim1 >> 16;
    const uint32_t input_stride0_cols = in_strides_dim0 & 0xffu;
    const uint32_t input_stride1_cols = (in_strides_dim0 >> 8) & 0xffu;
    const uint32_t input_dim0         = in_strides_dim0 >> 16;
    const uint32_t out_stride0_cols   = out_strides & 0xffffu;
    const uint32_t out_stride1_cols   = out_strides >> 16;
    const uint32_t rows               = input_dim0 * input_dim1;
    const uint32_t first              = blockIdx.x * group_rows;
    const uint32_t last               = (first + group_rows < rows ? first + group_rows : rows) - 1;

    // Lane l loads the id of row first + l; lanes past the group's rows read 0 (out of the
    // buffer's range), as in the general kernel.
    auto buffer_map = opus::make_gmem<int>(smooth_scale_map + first, (last - first + 1) * sizeof(int));
    const int32_t smscale_map_idx_list = buffer_map.load(threadIdx.x)[0];

    opus::vector_t<DTYPE_I, thread_data_size> vec_input[group_rows];
    opus::vector_t<float, thread_data_size> vec_scaled[group_rows];
    float row_scale[group_rows];
    int32_t out_token_idx[group_rows];
    bool write[group_rows];
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        const uint32_t token_idx      = first + r < last ? first + r : last;
        const uint32_t idx_input_dim0 = __umulhi(token_idx << 1, dim1_recip);
        const uint32_t idx_input_dim1 = token_idx - idx_input_dim0 * input_dim1;
        const int32_t real_token_idx  = static_cast<int32_t>(idx_input_dim1 * input_stride1_cols +
                                                             idx_input_dim0 * input_stride0_cols);
        out_token_idx[r] = static_cast<int32_t>(idx_input_dim1 * out_stride1_cols +
                                                idx_input_dim0 * out_stride0_cols);
        vec_input[r] = smooth_quant_lean_load<DTYPE_I, DTYPE_O, block_size, thread_data_size>(
            input + (int64_t)real_token_idx * (int64_t)cols, cols);
    }
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        const int32_t smscale_map_idx = __builtin_amdgcn_readlane(smscale_map_idx_list, r);
        write[r]      = first + r <= last && smscale_map_idx >= 0;
        vec_scaled[r] = smooth_quant_lean_load_scale<thread_data_size>(
            smooth_scale, max(smscale_map_idx, 0), cols);
    }
#pragma unroll
    for(int r = 0; r < group_rows; r++)
        row_scale[r] = smooth_quant_lean_rows_scale<DTYPE_I, thread_data_size>(
            vec_input[r], vec_scaled[r], inverted_DTYPE_MAX);
#pragma unroll
    for(int r = 0; r < group_rows; r++)
        asm volatile("" : : "v"(row_scale[r]));
#pragma unroll
    for(int r = 0; r < group_rows; r++)
    {
        if(!write[r])
            continue;
        if(threadIdx.x == 0)
        {
            scale[out_token_idx[r]] = row_scale[r];
        }
        scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(
            out, reinterpret_cast<float*>(&vec_scaled[r]), &row_scale[r], cols,
            (int64_t)out_token_idx[r] * (int64_t)cols);
    }
}

// Short-row tier of smooth_per_token_scaled_quant for cols == 64: the rows sit side by side
// inside a wave instead of one row per thread group. A row is 8 vectors of 8 elements, so it
// takes 8 lanes: thread t of group g handles vector t % 8 of row g * (block_size / 8) + t / 8
// (8 rows a 64-lane wave, block_size / 8 rows a group) and a thread group has no row loop.
// Everything a row needs is per lane: its row index, its map id (one dword load of its own),
// the offsets of its input row, smooth scale row and output row, its scale index. The row
// maximum is the first three DPP steps of the wave reduce, which stay inside an 8-lane segment,
// so there is no LDS, no barrier and no cross-wave step.
//
// The bytes are those of smooth_per_token_scaled_quant_kernel<..., 8, false, has_map, false>:
// the same loads, the same product and running max per thread in the same element order
// (the loop of smooth_data_to_per_row_scale), the same scale and the same store_vector. Only the
// order in which the 8 thread partials of a row are combined differs; a partial is never NaN (it
// is a maxnum chain that starts from kAmaxFloor over products, and a product is never a
// signaling NaN) and never below kAmaxFloor, so every order gives the same maximum.
//
// Lanes whose row is past the end leave at once (a row's 8 lanes together, a wave without rows
// as a whole). A row whose map id is negative, which the one-row kernel skips, is a lane mask: its
// smooth scale offset is forced past the buffer's range, so that load reads zeros, and its stores
// are not issued. The host function only launches this kernel when every offset fits the 32-bit
// buffer offset (see smooth_per_token_scaled_quant).
template <typename DTYPE_I, typename DTYPE_O, int block_size, bool has_smscale_map = false>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_rows64_kernel(DTYPE_O* __restrict__ out,
                                            float* __restrict__ scale,
                                            DTYPE_I const* __restrict__ input,
                                            float const* __restrict__ smooth_scale,
                                            int const* __restrict__ smooth_scale_map,
                                            const int32_t rows,
                                            const int32_t input_dim1,
                                            const int32_t input_stride0_cols,
                                            const int32_t input_stride1_cols,
                                            const int32_t out_stride0_cols,
                                            const int32_t out_stride1_cols,
                                            const uint32_t out_row_stride0,
                                            const uint32_t out_row_stride1,
                                            const uint32_t input_bytes,
                                            const uint32_t smooth_scale_bytes,
                                            const uint32_t out_bytes)
{
    static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> || std::is_same_v<DTYPE_O, opus::i8_t>);
    static constexpr int32_t cols      = 64;
    static constexpr int32_t vec_size  = 8;
    static constexpr int32_t row_lanes = cols / vec_size;
    static_assert(block_size % row_lanes == 0);
    using vec_i = opus::vector_t<DTYPE_I, vec_size>;
    using vec_f = opus::vector_t<float, vec_size>;
    // An element offset whose byte offset is 2^31: past the smooth scale buffer (the host keeps
    // every buffer at 2^31 bytes or less), and still past it with a vector's own offsets added.
    static constexpr int32_t oob_s = static_cast<int32_t>(0x80000000u / sizeof(float));
    const float inverted_DTYPE_MAX = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    const uint32_t row = blockIdx.x * (block_size / row_lanes) + threadIdx.x / row_lanes;
    const int32_t vec  = threadIdx.x % row_lanes;

    int32_t smscale_map_idx = 0;
    if constexpr(has_smscale_map)
    {
        // Rows past the end read 0 here and leave below.
        auto buffer_map = opus::make_gmem<int>(smooth_scale_map, rows * sizeof(int));
        smscale_map_idx = buffer_map.load(static_cast<int>(row))[0];
    }
    // A row's 8 lanes leave together, so the DPP steps below never read a lane that left; a wave
    // with no row at all skips everything.
    if(row >= static_cast<uint32_t>(rows))
        return;
    const bool live = smscale_map_idx >= 0;

    const uint32_t idx_input_dim0 = row / static_cast<uint32_t>(input_dim1);
    const uint32_t idx_input_dim1 = row - idx_input_dim0 * static_cast<uint32_t>(input_dim1);
    const int32_t real_token_idx  = static_cast<int32_t>(idx_input_dim1) * input_stride1_cols +
                                    static_cast<int32_t>(idx_input_dim0) * input_stride0_cols;

    auto buffer_input = opus::make_gmem<DTYPE_I>(input, input_bytes);
    auto buffer_s     = opus::make_gmem<float>(smooth_scale, smooth_scale_bytes);
    const int32_t input_offset = real_token_idx * cols + vec * vec_size;
    const int32_t s_offset     = live ? smscale_map_idx * cols + vec * vec_size : oob_s;
    vec_i vec_input   = load_vector_nbytes<DTYPE_I, vec_size, 16, RT>(buffer_input, input_offset);
    vec_f smscale_cur = load_vector_nbytes<float, vec_size, 16>(buffer_s, s_offset);

    float absMax = aiter::kAmaxFloor;
#pragma unroll
    for(size_t j = 0; j < vec_size; j++)
    {
        smscale_cur[j] = static_cast<float>(vec_input[j]) * smscale_cur[j];
        absMax         = max(absMax, abs(smscale_cur[j]));
    }
    absMax = multithread_reduce_max_dpp<row_lanes, false>(absMax);
    const float row_scale = absMax * inverted_DTYPE_MAX;

    if(live)
    {
        if(vec == 0)
        {
            const int32_t out_token_idx = static_cast<int32_t>(idx_input_dim1) * out_stride1_cols +
                                          static_cast<int32_t>(idx_input_dim0) * out_stride0_cols;
            scale[out_token_idx] = row_scale;
        }
        const float inverted_scale = __builtin_amdgcn_rcpf(row_scale);
        const uint32_t out_offset  = idx_input_dim1 * out_row_stride1 +
                                     idx_input_dim0 * out_row_stride0 + vec * vec_size;
        auto buffer_o = opus::make_gmem<DTYPE_O>(out, out_bytes);
        store_vector<DTYPE_O, float, vec_size, RT, false, WARP_SIZE, 1, DTYPE_O>(
            buffer_o, smscale_cur, static_cast<int32_t>(out_offset), inverted_scale);
    }
}

// Two forms of smooth_per_token_scaled_quant_rows64_kernel whose arguments fit in 14 dwords.
// The compiler preloads the first 14 dwords of a kernel's arguments into registers (the
// s_load / s_waitcnt / s_branch header of every kernel here); an argument past them is fetched by
// a scalar load inside the kernel, and the wait for it sits in front of the input load (or, when
// the compiler sinks it, in front of the stores). Measured on gfx950, with 4 thread groups or
// more that load costs about a tenth of the launch. The general kernel takes 21 dwords
// (5 pointers, 11 integers), so the two common call shapes get a kernel of their own with the same
// lane layout and the same arithmetic per element (smooth_quant_rows64_lane is the general
// kernel's row work); every other call keeps the general kernel.
template <typename DTYPE_I, typename DTYPE_O>
__device__ __forceinline__ void smooth_quant_rows64_lane(DTYPE_O* __restrict__ out,
                                                        float* __restrict__ scale,
                                                        DTYPE_I const* __restrict__ input,
                                                        float const* __restrict__ smooth_scale,
                                                        const uint32_t smooth_scale_bytes,
                                                        const int32_t vec,
                                                        const bool live,
                                                        const int32_t input_offset,
                                                        const int32_t s_offset,
                                                        const int32_t out_token_idx,
                                                        const uint32_t out_offset)
{
    static constexpr int32_t vec_size  = 8;
    static constexpr int32_t row_lanes = 64 / vec_size;
    // The host launches these kernels only when every input and out offset of a row below `rows`
    // is under 2^31 bytes, so the input and out bounds need not be arguments.
    static constexpr uint32_t max_bytes = 0x80000000u;
    using vec_i = opus::vector_t<DTYPE_I, vec_size>;
    using vec_f = opus::vector_t<float, vec_size>;
    const float inverted_DTYPE_MAX = (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));

    auto buffer_input = opus::make_gmem<DTYPE_I>(input, max_bytes);
    auto buffer_s     = opus::make_gmem<float>(smooth_scale, smooth_scale_bytes);
    vec_i vec_input   = load_vector_nbytes<DTYPE_I, vec_size, 16, RT>(buffer_input, input_offset);
    vec_f smscale_cur = load_vector_nbytes<float, vec_size, 16>(buffer_s, s_offset);

    float absMax = aiter::kAmaxFloor;
#pragma unroll
    for(size_t j = 0; j < vec_size; j++)
    {
        smscale_cur[j] = static_cast<float>(vec_input[j]) * smscale_cur[j];
        absMax         = max(absMax, abs(smscale_cur[j]));
    }
    absMax = multithread_reduce_max_dpp<row_lanes, false>(absMax);
    const float row_scale = absMax * inverted_DTYPE_MAX;

    if(live)
    {
        if(vec == 0)
            scale[out_token_idx] = row_scale;
        const float inverted_scale = __builtin_amdgcn_rcpf(row_scale);
        auto buffer_o = opus::make_gmem<DTYPE_O>(out, max_bytes);
        store_vector<DTYPE_O, float, vec_size, RT, false, WARP_SIZE, 1, DTYPE_O>(
            buffer_o, smscale_cur, static_cast<int32_t>(out_offset), inverted_scale);
    }
}

// No map and one row per input_dim0 index (a 2D input): the row index is the token index, so
// there is no division either. 13 dwords of arguments.
template <typename DTYPE_I, typename DTYPE_O, int block_size>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_rows64_2d_kernel(DTYPE_O* __restrict__ out,
                                               float* __restrict__ scale,
                                               DTYPE_I const* __restrict__ input,
                                               float const* __restrict__ smooth_scale,
                                               const int32_t rows,
                                               const int32_t input_stride0_cols,
                                               const int32_t out_stride0_cols,
                                               const uint32_t out_row_stride0,
                                               const uint32_t smooth_scale_bytes)
{
    static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> || std::is_same_v<DTYPE_O, opus::i8_t>);
    static constexpr int32_t cols      = 64;
    static constexpr int32_t vec_size  = 8;
    static constexpr int32_t row_lanes = cols / vec_size;
    static_assert(block_size % row_lanes == 0);

    const uint32_t row = blockIdx.x * (block_size / row_lanes) + threadIdx.x / row_lanes;
    const int32_t vec  = threadIdx.x % row_lanes;
    if(row >= static_cast<uint32_t>(rows))
        return;

    smooth_quant_rows64_lane<DTYPE_I, DTYPE_O>(
        out, scale, input, smooth_scale, smooth_scale_bytes, vec, true,
        static_cast<int32_t>(row) * input_stride0_cols * cols + vec * vec_size,
        vec * vec_size,
        static_cast<int32_t>(row) * out_stride0_cols,
        row * out_row_stride0 + vec * vec_size);
}

// With a map: 5 pointers and 4 dwords, the dimensions and strides packed as 16-bit fields (the
// host checks that they fit, that a row of out starts at its scale index times cols, and that the
// smooth scale is whole rows): dim1_instride1 = input_dim1 | input_stride1_cols << 16,
// stride0s = input_stride0_cols | out_stride0_cols << 16,
// outstride1_smrows = out_stride1_cols | smooth scale rows << 16.
template <typename DTYPE_I, typename DTYPE_O, int block_size>
__global__ void __launch_bounds__(block_size)
smooth_per_token_scaled_quant_rows64_map_kernel(DTYPE_O* __restrict__ out,
                                                float* __restrict__ scale,
                                                DTYPE_I const* __restrict__ input,
                                                float const* __restrict__ smooth_scale,
                                                int const* __restrict__ smooth_scale_map,
                                                const int32_t rows,
                                                const uint32_t dim1_instride1,
                                                const uint32_t stride0s,
                                                const uint32_t outstride1_smrows)
{
    static_assert(std::is_same_v<DTYPE_O, opus::fp8_t> || std::is_same_v<DTYPE_O, opus::i8_t>);
    static constexpr int32_t cols      = 64;
    static constexpr int32_t vec_size  = 8;
    static constexpr int32_t row_lanes = cols / vec_size;
    static_assert(block_size % row_lanes == 0);
    // As in the general kernel: an element offset past the smooth scale buffer.
    static constexpr int32_t oob_s = static_cast<int32_t>(0x80000000u / sizeof(float));

    const uint32_t row = blockIdx.x * (block_size / row_lanes) + threadIdx.x / row_lanes;
    const int32_t vec  = threadIdx.x % row_lanes;

    // Rows past the end read 0 here and leave below.
    auto buffer_map = opus::make_gmem<int>(smooth_scale_map, rows * sizeof(int));
    const int32_t smscale_map_idx = buffer_map.load(static_cast<int>(row))[0];
    if(row >= static_cast<uint32_t>(rows))
        return;
    const bool live = smscale_map_idx >= 0;

    const uint32_t input_dim1         = dim1_instride1 & 0xffffu;
    const uint32_t input_stride1_cols = dim1_instride1 >> 16;
    const uint32_t input_stride0_cols = stride0s & 0xffffu;
    const uint32_t out_stride0_cols   = stride0s >> 16;
    const uint32_t out_stride1_cols   = outstride1_smrows & 0xffffu;
    const uint32_t smooth_scale_bytes = (outstride1_smrows >> 16) * (cols * sizeof(float));

    const uint32_t idx_input_dim0 = row / input_dim1;
    const uint32_t idx_input_dim1 = row - idx_input_dim0 * input_dim1;
    const uint32_t real_token_idx =
        idx_input_dim1 * input_stride1_cols + idx_input_dim0 * input_stride0_cols;
    const uint32_t out_token_idx =
        idx_input_dim1 * out_stride1_cols + idx_input_dim0 * out_stride0_cols;

    smooth_quant_rows64_lane<DTYPE_I, DTYPE_O>(
        out, scale, input, smooth_scale, smooth_scale_bytes, vec, live,
        static_cast<int32_t>(real_token_idx * cols) + vec * vec_size,
        live ? smscale_map_idx * cols + vec * vec_size : oob_s,
        static_cast<int32_t>(out_token_idx),
        out_token_idx * cols + vec * vec_size);
}

void static_per_tensor_quant(aiter_tensor_t& out,         // [..., d]
                             const aiter_tensor_t& input, // [..., d]
                             const aiter_tensor_t& scale) // [1]
{
    const int cols = input.size(-1);
    int rows       = input.numel() / cols;
    dim3 grid(rows);
    dim3 block(BlockSize);
    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    if(out.dtype() == AITER_DTYPE_fp8)
    {
        AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "scaled_quant_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            if(cols % 4 == 0)
                aiter::scaled_quant_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::fp8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
            else
                aiter::scaled_quant_tail_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::fp8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
        });
    }
    else if(out.dtype() == AITER_DTYPE_i8)
    {
        AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "scaled_quant_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            if(cols % 4 == 0)
                aiter::scaled_quant_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::i8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
            else
                aiter::scaled_quant_tail_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::i8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
        });
    }
    else
    {
        AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
    }
}

#define DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA)      \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {             \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                        \
        aiter::quant_kernel<input_dtype, DTYPE_O, THREAD_DATA><<<grid, block, 0, stream>>>( \
            reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                     \
            reinterpret_cast<float*>(scales.data_ptr()),                                    \
            reinterpret_cast<input_dtype*>(input.data_ptr()),                               \
            scale_ub.has_value() ? reinterpret_cast<float*>(scale_ub->data_ptr()) : nullptr,            \
            cols,                                                                           \
            num_rows_ptr,                                                                   \
            num_rows_factor);                                                               \
    });

#define DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(quant_kernel, DTYPE_O, cols) \
    if(cols <= 8 * BlockSize)                                                       \
    {                                                                               \
        DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, 8)        \
    }                                                                               \
    else if(cols <= 16 * BlockSize)                                                 \
    {                                                                               \
        DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, 16)       \
    }                                                                               \
    else if(cols <= 32 * BlockSize)                                                 \
    {                                                                               \
        DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, 32)       \
    }                                                                               \
    else                                                                            \
    {                                                                               \
        DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, 0)        \
    }

#define DISPATCH_GROUP_SIZE(gs, ...) \
    if((gs) == 32)        { constexpr int32_t _GS = 32;  __VA_ARGS__ } \
    else if((gs) == 64)   { constexpr int32_t _GS = 64;  __VA_ARGS__ } \
    else                  { constexpr int32_t _GS = 128; __VA_ARGS__ }

void dynamic_per_tensor_quant(aiter_tensor_t& out,         // [..., d]
                              const aiter_tensor_t& input,  // [..., d]
                              aiter_tensor_t& scale)        // [1]
{
    const int cols = input.size(-1);
    int rows       = input.numel() / cols;
    dim3 grid(rows);
    HipDeviceGuard device_guard(input.device_id);
    // Input, output and scale storage must be disjoint, as on the atomic path.
    // Four-byte row boundaries keep the existing vector loads/stores in bounds.
    // The output holds one float per row; same-stream reduction finishes before conversion.
    // The 1024-row cutoff comes from gfx942 kernel timings, not a universal
    // public-call latency crossover. Other architectures retain the atomic path.
    const bool use_partials = out.is_contiguous() && rows >= 1024 && cols % 4 == 0 &&
                              out.numel() * out.element_size() >=
                                  static_cast<size_t>(rows) * sizeof(float) &&
                              reinterpret_cast<uintptr_t>(out.data_ptr()) % alignof(float) == 0 &&
                              get_device_gfx() == "gfx942";
    dim3 block(BlockSize);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    if(out.dtype() == AITER_DTYPE_fp8)
    {
        AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "scaled_quant_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            if(use_partials)
            {
                auto* partials = reinterpret_cast<float*>(out.data_ptr());
                aiter::data_to_scale_kernel<input_dtype, opus::fp8_t, false><<<grid, block, 0, stream>>>(
                    partials, reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
                aiter::reduce_per_tensor_scale<<<dim3(1), block, 0, stream>>>(
                    reinterpret_cast<float*>(scale.data_ptr()), partials, grid.x);
            }
            else
            {
                aiter::initializeScale<<<dim3(1), dim3(64), 0, stream>>>(
                    reinterpret_cast<float*>(scale.data_ptr()), 1, 0.0f);
                if(cols % 4 == 0)
                    aiter::data_to_scale_kernel<input_dtype, opus::fp8_t><<<grid, block, 0, stream>>>(
                        reinterpret_cast<float*>(scale.data_ptr()), reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
                else
                    aiter::data_to_scale_tail_kernel<input_dtype, opus::fp8_t><<<grid, block, 0, stream>>>(
                        reinterpret_cast<float*>(scale.data_ptr()), reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
            }
            if(cols % 4 == 0)
                aiter::scaled_quant_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::fp8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
            else
                aiter::scaled_quant_tail_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::fp8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
        });
    }
    else if(out.dtype() == AITER_DTYPE_i8)
    {
        AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "scaled_quant_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            if(use_partials)
            {
                auto* partials = reinterpret_cast<float*>(out.data_ptr());
                aiter::data_to_scale_kernel<input_dtype, opus::i8_t, false><<<grid, block, 0, stream>>>(
                    partials, reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
                aiter::reduce_per_tensor_scale<<<dim3(1), block, 0, stream>>>(
                    reinterpret_cast<float*>(scale.data_ptr()), partials, grid.x);
            }
            else
            {
                aiter::initializeScale<<<dim3(1), dim3(64), 0, stream>>>(
                    reinterpret_cast<float*>(scale.data_ptr()), 1, 0.0f);
                if(cols % 4 == 0)
                    aiter::data_to_scale_kernel<input_dtype, opus::i8_t><<<grid, block, 0, stream>>>(
                        reinterpret_cast<float*>(scale.data_ptr()), reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
                else
                    aiter::data_to_scale_tail_kernel<input_dtype, opus::i8_t><<<grid, block, 0, stream>>>(
                        reinterpret_cast<float*>(scale.data_ptr()), reinterpret_cast<input_dtype*>(input.data_ptr()), cols);
            }
            if(cols % 4 == 0)
                aiter::scaled_quant_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::i8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
            else
                aiter::scaled_quant_tail_kernel<<<grid, block, 0, stream>>>(
                    reinterpret_cast<opus::i8_t*>(out.data_ptr()),
                    reinterpret_cast<input_dtype*>(input.data_ptr()),
                    reinterpret_cast<float*>(scale.data_ptr()),
                    cols);
        });
    }
    else
    {
        AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
    }
}

void dynamic_per_token_scaled_quant(aiter_tensor_t& out,         // [..., d]
                                    const aiter_tensor_t& input, // [..., d]
                                    aiter_tensor_t& scales,
                                    std::optional<aiter_tensor_t> scale_ub,
                                    bool shuffle_scale,
                                    std::optional<aiter_tensor_t> num_rows,
                                    int num_rows_factor)
{
    AITER_CHECK(input.is_contiguous());
    AITER_CHECK(out.is_contiguous());

    int const cols        = input.size(-1);
    int const rows        = input.numel() / cols;
    int32_t* num_rows_ptr = num_rows.has_value() ? reinterpret_cast<int32_t*>(num_rows->data_ptr()) : nullptr;

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const DynGqDevice dev = dyn_gq_device();

    if(cols == 32 || cols == 64 || cols == 128)
    {
        DISPATCH_GROUP_SIZE(cols,
            static constexpr int thread_data_size     = 32;
            static constexpr int num_thread_per_group = _GS / thread_data_size;
            auto launch_group_quant = [&](auto out_type_tag, int ori_cols, int ori_rows, int num_group, auto shuffle_tag) {
                using out_t = decltype(out_type_tag);
                constexpr bool ss = decltype(shuffle_tag)::value;
            // Block size follows the group ordering. Row-major reads a longer contiguous
            // run when widened (28.7 -> 26.4 us at 64 -> 256); column-major spans more
            // rows instead, and the lost locality outweighs it (27.0 -> 27.7).
                constexpr bool kColMajor =
                    std::is_same_v<out_t, opus::fp4_t> && ss && _GS == 128;
                // See the note at the other launch site: the 64/256 split is gfx1250-only.
                // See the note at the other launch site: the wide block needs blocks to spare.
                static constexpr int32_t kBlkTuned = kColMajor ? 64 : 256;
                const int simds_bs = dev.num_cu * 4;
                const bool wide_ok =
                    dev.tuned &&
                    (static_cast<int64_t>(num_group) * num_thread_per_group / kBlkTuned) >=
                        static_cast<int64_t>(simds_bs);   // one block per SIMD, unswept path
                const int32_t blk_rt = wide_ok ? kBlkTuned : 64;
                const int num_group_per_tg = blk_rt / num_thread_per_group;
                static constexpr int32_t ooba = 4 / sizeof(out_t);
                const int64_t oob_elems =
                    (static_cast<int64_t>(ori_rows) * ori_cols + ooba - 1) / ooba * ooba;
                const int64_t oob_size = oob_elems * static_cast<int64_t>(sizeof(out_t));
                dim3 const grid((num_group + num_group_per_tg - 1) / num_group_per_tg);
                dim3 const block(blk_rt);
                AITER_DISPATCH_FLOATING16_TYPES_rmTorch(
                    input.dtype(), "dynamic_per_group_scaled_quant_kernel", [&] {
                        using input_dtype = typename aiter::hip2opus<scalar_t>::type;
                        auto launch_bs = [&](auto blk_tag) {
                        constexpr int32_t BS = decltype(blk_tag)::value;
                        aiter::dynamic_per_group_scaled_quant_kernel<input_dtype, out_t, thread_data_size, _GS, ss, BS>
                            <<<grid, block, 0, stream>>>(
                            reinterpret_cast<out_t*>(out.data_ptr()),
                            reinterpret_cast<float*>(scales.data_ptr()),
                            reinterpret_cast<input_dtype*>(input.data_ptr()),
                            scale_ub.has_value() ? reinterpret_cast<float*>(scale_ub->data_ptr()) : nullptr,
                            ori_rows,
                            ori_cols,
                            ori_cols,
                            oob_size,
                            num_rows_ptr,
                            num_rows_factor);
                        };
                        if(blk_rt == kBlkTuned)
                            launch_bs(std::integral_constant<int32_t, kBlkTuned>{});
                        else
                            launch_bs(std::integral_constant<int32_t, 64>{});
                    });
            };
            auto do_launch = [&](auto shuffle_tag) {
                if(out.dtype() == AITER_DTYPE_fp8)
                {
                    int ori_cols  = out.size(-1);
                    int ori_rows  = rows / (ori_cols / _GS);
                    launch_group_quant(opus::fp8_t{}, ori_cols, ori_rows, rows, shuffle_tag);
                }
                else if(out.dtype() == AITER_DTYPE_i8)
                {
                    int ori_cols  = _GS;
                    int ori_rows  = rows;
                    launch_group_quant(opus::i8_t{}, ori_cols, ori_rows, rows, shuffle_tag);
                }
#if defined(__Float4_e2m1fn_x2)
                else if(out.dtype() == AITER_DTYPE_fp4x2)
                {
                    int ori_cols  = out.size(-1) * 2;
                    int ori_rows  = rows / (ori_cols / _GS);
                    constexpr bool ss = decltype(shuffle_tag)::value;
                    int num_group = ss ? ori_rows * (((ori_cols / _GS) + 7) / 8 * 8) : rows;
                    launch_group_quant(opus::fp4_t{}, ori_cols, ori_rows, num_group, shuffle_tag);
                }
#endif
                else
                {
                    AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
                }
            };
            if(shuffle_scale)
                do_launch(std::true_type{});
            else
                do_launch(std::false_type{});
        )
    }
    else
    {
        dim3 const grid(rows);
        dim3 const block(BlockSize);
        // The multi-row kernel reproduces the thread_data_size = 8 instantiation (cols <= 8 *
        // BlockSize) of the one-row kernel, which keeps:
        //  - cols % 4 != 0: dynamic_per_token_scaled_quant_tail_kernel bounds the row's last vector;
        //  - rows * cols > 2^32: its row offsets are 32-bit;
        //  - rows < 256 with more than 64 vectors a row: its four waves a row finish sooner there.
        const int num_vecs      = (cols + 7) / 8;
        const int vecs_per_lane = num_vecs <= 64 ? 1 : (num_vecs <= 128 ? 2 : 4);
        const bool multirow =
            per_token_multirow_enabled() && cols <= 8 * BlockSize && cols % 4 == 0 &&
            static_cast<int64_t>(rows) * cols <= (int64_t{1} << 32) &&
            (vecs_per_lane == 1 || rows >= 256) &&
            (input.dtype() == AITER_DTYPE_bf16 || input.dtype() == AITER_DTYPE_fp16) &&
            (out.dtype() == AITER_DTYPE_fp8 || out.dtype() == AITER_DTYPE_i8);
        if(multirow)
        {
            // Two rows a wave when a row fits 32 lanes and no vector spans two rows. Up to four
            // vectors a lane in flight, fewer rows a thread while the grid would be smaller than
            // one round of 8 blocks per CU.
            const bool half_wave    = num_vecs <= 32 && cols % 8 == 0;
            const int rows_per_step = BlockSize / (half_wave ? 32 : 64);
            const int64_t round     = 8 * static_cast<int64_t>(get_device_cu_num());
            int rows_per_thread     = 4 / vecs_per_lane;
            while(rows_per_thread > 1 &&
                  (rows + rows_per_step * rows_per_thread - 1) / (rows_per_step * rows_per_thread) < round)
                rows_per_thread /= 2;
            auto launch = [&](auto out_tag, auto lanes_tag, auto vecs_tag, auto rows_tag) {
                using out_t                  = decltype(out_tag);
                constexpr int kRowLanes      = decltype(lanes_tag)::value;
                constexpr int kVecsPerLane   = decltype(vecs_tag)::value;
                constexpr int kRowsPerThread = decltype(rows_tag)::value;
                constexpr int kRowsPerBlock  = BlockSize / kRowLanes * kRowsPerThread;
                dim3 const mr_grid((rows + kRowsPerBlock - 1) / kRowsPerBlock);
                AITER_DISPATCH_FLOATING16_TYPES_rmTorch(
                    input.dtype(), "dynamic_per_token_scaled_quant_multirow_kernel", [&] {
                        using input_dtype = typename aiter::hip2opus<scalar_t>::type;
                        aiter::dynamic_per_token_scaled_quant_multirow_kernel<input_dtype,
                                                                              out_t,
                                                                              kRowLanes,
                                                                              kVecsPerLane,
                                                                              kRowsPerThread>
                            <<<mr_grid, block, 0, stream>>>(
                                reinterpret_cast<out_t*>(out.data_ptr()),
                                reinterpret_cast<float*>(scales.data_ptr()),
                                reinterpret_cast<input_dtype*>(input.data_ptr()),
                                rows,
                                cols,
                                num_rows_ptr,
                                num_rows_factor);
                    });
            };
            auto by_rows = [&](auto out_tag, auto lanes_tag, auto vecs_tag) {
                constexpr int kMaxRows = 4 / decltype(vecs_tag)::value;
                if constexpr(kMaxRows >= 4)
                {
                    if(rows_per_thread == 4)
                        return launch(out_tag, lanes_tag, vecs_tag, std::integral_constant<int, 4>{});
                }
                if constexpr(kMaxRows >= 2)
                {
                    if(rows_per_thread == 2)
                        return launch(out_tag, lanes_tag, vecs_tag, std::integral_constant<int, 2>{});
                }
                launch(out_tag, lanes_tag, vecs_tag, std::integral_constant<int, 1>{});
            };
            auto by_shape = [&](auto out_tag) {
                using one = std::integral_constant<int, 1>;
                if(half_wave)
                    by_rows(out_tag, std::integral_constant<int, 32>{}, one{});
                else if(vecs_per_lane == 1)
                    by_rows(out_tag, std::integral_constant<int, 64>{}, one{});
                else if(vecs_per_lane == 2)
                    by_rows(out_tag, std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
                else
                    by_rows(out_tag, std::integral_constant<int, 64>{}, std::integral_constant<int, 4>{});
            };
            if(out.dtype() == AITER_DTYPE_fp8)
                by_shape(opus::fp8_t{});
            else
                by_shape(opus::i8_t{});
        }
        else if(out.dtype() == AITER_DTYPE_fp8)
        {
            if(cols % 4 == 0)
            {
                DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
                    dynamic_per_token_scaled_quant_kernel, opus::fp8_t, cols);
            }
            else
            {
                DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
                    dynamic_per_token_scaled_quant_tail_kernel, opus::fp8_t, cols);
            }
        }
        else if(out.dtype() == AITER_DTYPE_i8)
        {
            if(cols % 4 == 0)
            {
                DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
                    dynamic_per_token_scaled_quant_kernel, opus::i8_t, cols);
            }
            else
            {
                DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
                    dynamic_per_token_scaled_quant_tail_kernel, opus::i8_t, cols);
            }
        }
#if defined(__Float4_e2m1fn_x2)
        else if(out.dtype() == AITER_DTYPE_fp4x2)
        {
            DYNAMIC_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
                dynamic_per_token_scaled_quant_kernel, opus::fp4_t, cols);
        }
#endif
        else
        {
            AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
        }
    }
}

// MXFP8 / MXFP4 1x32 quant whose e8m0 scale is written straight into the gfx1250 ASM / FlyDSL
// GEMM's A-scale layout ("m32k4", the byte layout of shuffle_mxfp8fp4_scale):
//     scale[(m / 32) * K + (g / 4) * 128 + (m % 32) * 4 + g % 4],   g = k / 32
// i.e. one contiguous 128B block per 32 rows x 128 columns. Rows are padded to a multiple of
// 32; the pad rows' scales are written as 0x7F (2^0, the shuffle_mxfp8fp4_scale pad value),
// so the caller only allocates (pad32(M), K/32) bytes and never pre-fills it.
//
// A lane holds 16 contiguous elements (32B load, 16B fp8 / 8B packed-fp4 store) and two lanes
// form a group, so
// a 32-lane slice covers four rows of a 32x128 tile per step. A slice runs kSteps steps and
// 32 / (4 * kSteps) slices share a tile; all of a slice's loads are issued before its first
// convert. The only cross-lane op is a quad-perm DPP, so nothing depends on the wave size. The
// amax / e8m0 rounding / saturation below mirror the g32 path of
// dynamic_per_group_scaled_quant_kernel, so the fp8 output and the unshuffled scale are
// bit-identical to that path.
template <typename DTYPE_I, typename DTYPE_O, int kWaves, int kSteps>
__global__ void __launch_bounds__(kWaves * 32)
dynamic_per_group_quant_m32k4_kernel(std::conditional_t<std::is_same_v<DTYPE_O, opus::fp4_t>,
                                                        uint8_t,
                                                        opus::fp8_t>* __restrict__ out,
                                     uint8_t* __restrict__ scale,
                                     DTYPE_I const* __restrict__ input,
                                     int64_t rows,
                                     int32_t cols,
                                     int64_t row_stride)
{
    static constexpr int kElems = 16; // per lane: two lanes per 32-element group
    // A slice covers 4 * kSteps rows of one 128-column tile; kSlices slices cover its 32 rows.
    static constexpr int kSlices = 32 / (4 * kSteps);
    static_assert(kSteps * 4 * kSlices == 32 && kWaves % kSlices == 0);
    static constexpr bool kFp4 = std::is_same_v<DTYPE_O, opus::fp4_t>;
    using vec_i = opus::vector_t<DTYPE_I, kElems>;
    // fp4 packs two values per byte: 16 elements store as 8 bytes.
    using vec_o = std::conditional_t<kFp4,
                                     opus::vector_t<uint8_t, kElems / 2>,
                                     opus::vector_t<opus::fp8_t, kElems>>;
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    // The hardware divide-by-scale convert is the fp8 path's; fp4 casts through scaled_cast.
    static constexpr bool kHwConvertDiv =
        !kFp4 && opus::is_any_of_v<DTYPE_I, opus::bf16_t, opus::fp16_t>;
#else
    static constexpr bool kHwConvertDiv = false;
#endif
    static constexpr bool kScaleMayClip =
        aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::RoundDown ||
        aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::Even;
    static constexpr aiter::MxDtype kMxDtype =
        kFp4 ? aiter::MxDtype::FP4_E2M1 : aiter::kHwFp8MxDtype;

    const int lane     = threadIdx.x % 32;
    const int slice    = threadIdx.x / 32;
    const int32_t kt   = blockIdx.x * (kWaves / kSlices) + slice / kSlices; // 128-column tile
    if(kt * 128 >= cols)
        return;
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * 32;
    const int rbase    = (slice % kSlices) * 4 * kSteps; // first row of this slice in the tile
    const int rsub     = rbase + lane / 8;
    const int32_t col  = kt * 128 + (lane % 8) * kElems;

    vec_i data[kSteps];
    opus::static_for<kSteps>([&](auto s) {
        const int64_t row = row0 + 4 * s.value + rsub;
        if(row < rows)
            data[s.value] = *reinterpret_cast<vec_i const*>(input + row * row_stride + col);
    });

    uint8_t* scale_blk = scale + (row0 / 32) * cols + kt * 128;
    opus::static_for<kSteps>([&](auto s) {
        const int r        = 4 * s.value + rsub; // row within the 32-row block
        const bool valid   = row0 + r < rows;
        vec_i thread_data  = data[s.value];
        float absMax       = aiter::kAmaxFloor;
        for(int j = 0; j < kElems; ++j)
            absMax = max(absMax, mx_amax_abs<DTYPE_I>(opus::cast<opus::fp32_t>(thread_data[j])));
        absMax = multithread_reduce(absMax, aiter::Max(), 2);
        float row_scale =
            aiter::fp_f32_to_e8m0_scale<aiter::kDefaultMxScaleRoundMode, kMxDtype>(absMax);
        if constexpr(!kFp4)
            row_scale = mxfp8_cap_scale(row_scale);
        if(lane % 2 == 0)
            scale_blk[r * 4 + (lane % 8) / 2] =
                valid ? static_cast<uint8_t>((__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0xFF)
                      : uint8_t{0x7F};
        if(!valid)
            return;
        // Only RoundDown / Even can floor the scale enough for finite data to overflow.
        if constexpr(kScaleMayClip)
        {
            const float hi = kMxFp8Max * row_scale;
            for(int j = 0; j < kElems; ++j)
            {
                const float v = opus::cast<opus::fp32_t>(thread_data[j]);
                if(v > hi)
#if __clang_major__ < 20
                    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                        thread_data[j] = opus::cast<DTYPE_I>(hi, opus::number<0>{});
                    else
#endif
                        thread_data[j] = static_cast<DTYPE_I>(hi);
                if(v < -hi)
#if __clang_major__ < 20
                    if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                        thread_data[j] = opus::cast<DTYPE_I>(-hi, opus::number<0>{});
                    else
#endif
                        thread_data[j] = static_cast<DTYPE_I>(-hi);
            }
        }
        if constexpr(kFp4)
        {
            // Same primitive as the grouped fp4 path (store_vector): the divisor, not its
            // reciprocal, so the packed bytes match that path bit for bit.
            const auto q = scaled_cast<opus::fp4_t>(thread_data, row_scale);
            static_assert(sizeof(q) == sizeof(vec_o));
            *reinterpret_cast<vec_o*>(out + ((row0 + r) * cols + col) / 2) =
                __builtin_bit_cast(vec_o, q);
        }
        else
        {
            vec_o q;
            if constexpr(kHwConvertDiv)
                q = scaled_cast_div<opus::fp8_t>(thread_data, row_scale);
            else
                q = scaled_cast_fp8_noclamp_div(thread_data, row_scale);
            *reinterpret_cast<vec_o*>(out + (row0 + r) * cols + col) = q;
        }
    });
}

static void dynamic_per_group_quant_m32k4(aiter_tensor_t& out,
                                          const aiter_tensor_t& input,
                                          aiter_tensor_t& scales,
                                          int group_size,
                                          const std::optional<aiter_tensor_t>& num_rows,
                                          hipStream_t stream)
{
    int const cols       = input.size(-1);
    int64_t const rows   = input.numel() / cols;
    int64_t const rstride = input.ndim > 1 ? input.stride(-2) : cols;
    AITER_CHECK(group_size == 32, __func__, " m32k4 scale layout needs group_size 32, got ", group_size);
    const bool out_fp4 = out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8;
    AITER_CHECK(out.dtype() == AITER_DTYPE_fp8 || out_fp4, __func__,
                " m32k4 scale layout needs fp8 or fp4x2 output, got ",
                AiterDtype_to_str(out.dtype()));
    AITER_CHECK(scales.dtype() == AITER_DTYPE_fp8_e8m0 || scales.dtype() == AITER_DTYPE_u8, __func__,
                " m32k4 scale layout needs an e8m0/u8 scale, got ", AiterDtype_to_str(scales.dtype()));
    AITER_CHECK(!num_rows.has_value(), __func__, " m32k4 scale layout does not support num_rows");
    AITER_CHECK(input.dtype() == AITER_DTYPE_bf16 || input.dtype() == AITER_DTYPE_fp16, __func__,
                " m32k4 scale layout needs bf16/fp16 input, got ", AiterDtype_to_str(input.dtype()));
    AITER_CHECK(cols % 128 == 0, __func__, " m32k4 scale layout needs K % 128 == 0, got ", cols);
    AITER_CHECK(input.stride(-1) == 1 && rstride % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 == 0,
                __func__, " m32k4 quant needs 32B-aligned contiguous input rows");
    AITER_CHECK(out.is_contiguous() && scales.is_contiguous(), __func__,
                " m32k4 quant needs contiguous out and scales");
    const int64_t rows_pad = (rows + 31) / 32 * 32;
    AITER_CHECK(scales.numel() >= rows_pad * (cols / 32), __func__,
                " m32k4 scale needs (pad32(M), K/32) = (", rows_pad, ", ", cols / 32,
                ") bytes, got numel ", scales.numel());
    AITER_CHECK(rows_pad / 32 <= 65535, __func__, " m32k4 quant supports M <= 2097120, got ", rows);
    if(rows == 0)
        return;

    const int ktiles = cols / 128;
    auto launch = [&](auto out_tag, auto waves_tag, auto steps_tag) {
        using out_dtype      = decltype(out_tag);
        constexpr int kWaves = decltype(waves_tag)::value;
        constexpr int kSteps = decltype(steps_tag)::value;
        using out_ptr_t =
            std::conditional_t<std::is_same_v<out_dtype, opus::fp4_t>, uint8_t, opus::fp8_t>;
        constexpr int kTilesPerBlock = kWaves / (32 / (4 * kSteps));
        dim3 const grid((ktiles + kTilesPerBlock - 1) / kTilesPerBlock,
                        static_cast<uint32_t>(rows_pad / 32));
        dim3 const block(kWaves * 32);
        AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "dynamic_per_group_quant_m32k4", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            dynamic_per_group_quant_m32k4_kernel<input_dtype, out_dtype, kWaves, kSteps>
                <<<grid, block, 0, stream>>>(reinterpret_cast<out_ptr_t*>(out.data_ptr()),
                                             reinterpret_cast<uint8_t*>(scales.data_ptr()),
                                             reinterpret_cast<input_dtype const*>(input.data_ptr()),
                                             rows,
                                             cols,
                                             rstride);
        });
    };
    // One 4-row step per wave, eight waves per 32x128 tile.
    // Fewer rows per wave means more waves in flight; 8x1 gives 8 waves/SIMD at this shape.
    if(out_fp4)
        launch(opus::fp4_t{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    else
        launch(opus::fp8_t{}, std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
}

// Canonical dynamic per-group scaled quant. Accepts fp8 / i8 / fp4x2 output;
// the per-group scale layout is selected by ``scales.dtype()``:
//   * AITER_DTYPE_fp8_e8m0 / u8 -> e8m0 byte scale (one byte per group of
//     ``group_size`` elements). Required for MXFP4/MXFP8 GEMM consumers.
//   * AITER_DTYPE_fp32          -> continuous fp32 per-group scale.
// fp4 outputs always emit e8m0 (there is no fp32-scale fp4 path); fp8 picks
// the path by scale dtype; i8 only supports fp32. The legacy entry point
// `dynamic_per_group_scaled_quant_fp4` (kept as a forwarder below) hard-coded
// fp4 only, which made the MXFP8 1xG byte-scale path unreachable here.
void dynamic_per_group_scaled_quant(aiter_tensor_t& out,         // [..., d]
                                    const aiter_tensor_t& input, // [..., d]
                                    aiter_tensor_t& scales,
                                    int group_size,
                                    bool shuffle_scale,
                                    std::optional<aiter_tensor_t> num_rows,
                                    int num_rows_factor,
                                    bool scale_layout_m32k4,
                                    bool hadamard_rotate)
{
    if(hadamard_rotate)
    {
        AITER_CHECK(group_size == 32 && !scale_layout_m32k4 &&
                        (out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8),
                    __func__,
                    " hadamard_rotate requires fp4x2 output with group_size 32");
        AITER_CHECK(get_gpu_arch() == "gfx950",
                    __func__,
                    " hadamard_rotate requires gfx950 hardware FP4 conversion");
    }
    if(scale_layout_m32k4)
    {
        // Separate kernel; shuffle_scale / num_rows_factor do not apply to this layout.
        HipDeviceGuard device_guard(input.device_id);
        dynamic_per_group_quant_m32k4(
            out, input, scales, group_size, num_rows, aiter::getCurrentHIPStream());
        return;
    }
    AITER_CHECK(group_size == 32 || group_size == 64 || group_size == 128,
                __func__,
                " only support group_size [32, 64 , 128]");

    int const cols        = input.size(-1);
    int const rows        = input.numel() / cols;
    int const row_stride  = input.stride(-2);
    int32_t* num_rows_ptr = num_rows.has_value() ? reinterpret_cast<int32_t*>(num_rows->data_ptr()) : nullptr;

    // Row-strided outputs: `out` and `scales` may be 2-D row views of one wider
    // buffer (e.g. MegaMoE S1F's combined wire rows, payload | e8m0 | pad), as
    // long as each row is dense and the scale is unshuffled. Dense tensors keep
    // the original (stride -1) code path.
    int64_t out_row_stride   = -1;
    int64_t scale_row_stride = -1;
    if(!out.is_contiguous() || !scales.is_contiguous())
    {
        AITER_CHECK(!shuffle_scale && out.dim() == 2 && scales.dim() == 2 &&
                        out.stride(-1) == 1 && scales.stride(-1) == 1 &&
                        out.size(0) == rows && scales.size(0) == rows &&
                        scales.size(1) >= cols / group_size && num_rows_ptr == nullptr,
                    __func__,
                    " row-strided out/scales need 2-D dense rows, rows == input rows, "
                    "an unshuffled scale and no num_rows");
        out_row_stride   = out.stride(0);
        scale_row_stride = scales.stride(0);
    }

    AITER_CHECK(cols % group_size == 0, __func__, " cols is not divisible by group_size");

    // Decide e8m0 vs fp32 scale path from scales.dtype(). Note u8 alias is
    // accepted for callers that build the scale tensor as raw uint8.
    const bool use_e8m0_scale =
        scales.dtype() == AITER_DTYPE_fp8_e8m0 || scales.dtype() == AITER_DTYPE_u8;
    AITER_CHECK(use_e8m0_scale || scales.dtype() == AITER_DTYPE_fp32,
                __func__,
                " expects scales.dtype in {fp8_e8m0, u8, fp32}, got ",
                AiterDtype_to_str(scales.dtype()));

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const DynGqDevice dev = dyn_gq_device();

    DISPATCH_GROUP_SIZE(group_size,
        static constexpr int thread_data_size     = 32;
        static constexpr int num_thread_per_group = _GS / thread_data_size;
        int scaleN    = cols / _GS;

        auto launch = [&](auto out_type_tag, auto shuffle_tag, auto e8m0_tag, auto had_tag) {
            using out_t = decltype(out_type_tag);
            constexpr bool ss = decltype(shuffle_tag)::value;
            constexpr bool ee = decltype(e8m0_tag)::value;
            constexpr bool hh = decltype(had_tag)::value && _GS == 32;
            // Column-major group order: consecutive groups walk x at a fixed y, which is
            // what makes the transposed scale store contiguous.
            constexpr bool kColMajor =
                (std::is_same_v<out_t, opus::fp4_t> || ee) && ss && _GS == 128;
            // Block size is a template argument, so both widths are instantiated and the
            // arch picks at launch; an untuned arch keeps the 64 it always had.
            // No TDM staging here: the unstaged path is faster wherever it applied.
            static constexpr int32_t kBlkTuned = 256;
            const int simds_bs = dev.num_cu * 4;
            const bool wide_ok =
                dev.tuned &&
                (static_cast<int64_t>(rows) * scaleN * num_thread_per_group / kBlkTuned) *
                        kDynGqWideBlkPerSimdDenom >=
                    static_cast<int64_t>(simds_bs);
            const int32_t blk_rt = wide_ok ? kBlkTuned : 64;
            const int num_group_per_tg = blk_rt / num_thread_per_group;
            dim3 const block(blk_rt);
            // e8m0 + shuffle pads scaleN up to a multiple of 8 (tile width)
            // for the MX hw layout (_GS == 32 only); group_size == 128
            // shuffle is a plain transpose, no padding.
            int num_group;
            if constexpr(ee)
            {
                num_group = (ss && _GS == 32) ? rows * ((scaleN + 7) / 8 * 8) : rows * scaleN;
            }
            else
            {
                num_group = rows * scaleN;
            }
            static constexpr int32_t ooba = 4 / sizeof(out_t);
            const int64_t oob_elems =
                (static_cast<int64_t>(rows) * cols + ooba - 1) / ooba * ooba;
            const int64_t oob_size =
                out_row_stride >= 0
                    ? (static_cast<int64_t>(rows) * out_row_stride + 3) / 4 * 4
                    : oob_elems * static_cast<int64_t>(sizeof(out_t));

            dim3 const grid((num_group + num_group_per_tg - 1) / num_group_per_tg);
            AITER_DISPATCH_FLOATING16_TYPES_rmTorch(
                input.dtype(), "dynamic_per_group_scaled_quant_kernel", [&] {
                    using input_dtype = typename aiter::hip2opus<scalar_t>::type;
                    constexpr bool kMxOut = std::is_same_v<out_t, opus::fp8_t> ||
                                            std::is_same_v<out_t, opus::fp4_t>;
                    constexpr bool kFp4 = std::is_same_v<out_t, opus::fp4_t>;
                    // TDM tile kernels, one per (block size, tile rows, steps); the tile
                    // width follows (kGridTileElems).
                    auto tile_kernel = [](auto block_tag, auto rows_tag, auto steps_tag) {
                        return aiter::dynamic_per_group_scaled_quant_kernel<
                            input_dtype, out_t, 32, _GS, ss, decltype(block_tag)::value, true,
                            true, decltype(rows_tag)::value, _GS == 128, true, true, false,
                            decltype(steps_tag)::value>;
                    };
                    // Blocks dispatch round-robin over 8 XCDs; each XCD should own whole
                    // 256B scale spans. Row-major scales pad the bands to a multiple of 8,
                    // the transposed group-128 scale the tiles. The MX-shuffled tile's scale
                    // bytes are already contiguous.
                    auto tile_grid = [](int tiles, int bands) {
                        const auto pad8 = [](int v) { return (v + 7) / 8 * 8; };
                        if(!ss)
                            return dim3(tiles, pad8(bands));
                        return _GS == 128 ? dim3(pad8(tiles), bands) : dim3(tiles, bands);
                    };
                    auto launch_tile = [&](auto kernel, dim3 g, int block) {
                        kernel<<<g, dim3(block), 0, stream>>>(
                            reinterpret_cast<out_t*>(out.data_ptr()),
                            reinterpret_cast<float*>(scales.data_ptr()),
                            reinterpret_cast<input_dtype*>(input.data_ptr()), nullptr,
                            rows, cols, row_stride, oob_size, nullptr, num_rows_factor,
                            int64_t{-1}, int64_t{-1});
                    };
                    auto all_resident = [&](dim3 g, int resident_per_cu) {
                        return static_cast<int64_t>(g.x) * g.y <=
                               static_cast<int64_t>(resident_per_cu) * dev.num_cu;
                    };
                    auto grid_y_ok = [](dim3 g) { return g.y <= kDynGqMaxGridY; };
                    const bool tile_ok =
                        dev.tuned && num_rows_ptr == nullptr && out_row_stride < 0 &&
                        row_stride % 8 == 0 &&
                        reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                        cols % 512 == 0 && oob_size <= std::numeric_limits<int32_t>::max();

                    // Group 32: 32x512 tiles in two 16-row steps, one group per thread, each
                    // 16-lane row writing whole output lines. Under the MX shuffle the
                    // block's two scale tiles are 512 adjacent bytes, stored at once.
                    // Narrower or shorter tiles split those lines and measured slower:
                    // 16384x7168 fp4 shuffled 18.6 -> 23.8 us at 32x256.
                    // The tile kernels do not rotate; hadamard_rotate keeps the generic kernel.
                    if constexpr(_GS == 32 && ee && kMxOut && !hh)
                    {
                        const bool tdm32 =
                            tile_ok && rows % 32 == 0 &&
                            (!ss || reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0) &&
                            // One 16x512 tile per two CUs, as for mx32: 112 tiles 1.01x,
                            // 224 0.93x.
                            static_cast<int64_t>(rows) * cols / 4096 >= dev.num_cu;
                        if(tdm32)
                        {
                            // Single step while every block is resident: the shuffled scale
                            // needs whole 32-row tiles, so it widens the block instead; the
                            // row-major one halves the tile to 16 rows.
                            constexpr int kBlock1 = ss ? 512 : 256;
                            constexpr int kRows1  = ss ? 32 : 16;
                            auto* const kernel1 =
                                tile_kernel(DynGqInt<kBlock1>{}, DynGqInt<kRows1>{}, DynGqInt<1>{});
                            static const int resident1 = dyn_gq_resident_per_cu(kernel1, kBlock1);
                            const dim3 grid1 = tile_grid(cols / 512, rows / kRows1);
                            const bool resident = all_resident(grid1, resident1);
                            const dim3 grid2 = tile_grid(cols / 512, rows / 32);
                            if(!resident && grid_y_ok(grid2))
                            {
                                launch_tile(
                                    tile_kernel(DynGqInt<256>{}, DynGqInt<32>{}, DynGqInt<2>{}),
                                    grid2, 256);
                                return;
                            }
                            // Row-major fp8 at single-step sizes keeps the generic kernel,
                            // whose 32B stores need no staging: 2048x4096 4.49 vs 4.88 us.
                            if constexpr(ss || kFp4)
                            {
                                if(resident)
                                {
                                    launch_tile(kernel1, grid1, kBlock1);
                                    return;
                                }
                            }
                        }
                    }
                    // group 32 + MX shuffle: one block covers kMx32TilesX 32x8
                    // scale tiles of a row band. Threads walk groups along the
                    // row, so the 32 B fp8 stores already coalesce; each tile's
                    // 256 scale bytes are staged and stored as sixteen uint4s
                    // instead of 256 scattered bytes.
                    if constexpr(_GS == 32 && ee && ss && kMxOut && !hh)
                    {
                        // Below these tile counts the generic kernel is faster: fp8 two per
                        // CU, fp4 one per two CUs (7168 cols: 112 tiles 1.05x, 224 tiles 0.96x).
                        constexpr int kTilesX = kMx32TilesX<out_t>;
                        const int64_t mx32_tiles =
                            static_cast<int64_t>(rows / 32) * (scaleN / 8);
                        const int64_t min_tiles = kFp4 ? dev.num_cu / 2
                                                       : 2 * static_cast<int64_t>(dev.num_cu);
                        const bool mx32 =
                            dev.tuned && num_rows_ptr == nullptr && mx32_tiles >= min_tiles &&
                            rows >= 32 && rows % 32 == 0 && rows / 32 <= kDynGqMaxGridY &&
                            scaleN % 8 == 0 &&
                            row_stride % 8 == 0 &&
                            reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                            reinterpret_cast<uintptr_t>(scales.data_ptr()) % 16 == 0;
                        if(mx32)
                        {
                            auto mx32_kernel = [](auto tiles_tag) {
                                return aiter::dynamic_per_group_scaled_quant_kernel<
                                    input_dtype, out_t, 32, 32, true, 256, true, false, 0, false,
                                    false, false, true, kDynGqTdmKPT, decltype(tiles_tag)::value>;
                            };
                            auto mx32_grid = [&](int tiles_x) {
                                return dim3((scaleN / 8 + tiles_x - 1) / tiles_x, rows / 32);
                            };
                            if constexpr(kTilesX > 1)
                            {
                                // As with the TDM tiles: a block per scale tile wins while
                                // every block is resident at once.
                                auto* const kernel1 = mx32_kernel(DynGqInt<1>{});
                                static const int resident1 = dyn_gq_resident_per_cu(kernel1, 256);
                                if(all_resident(mx32_grid(1), resident1))
                                {
                                    launch_tile(kernel1, mx32_grid(1), 256);
                                    return;
                                }
                            }
                            launch_tile(mx32_kernel(DynGqInt<kTilesX>{}), mx32_grid(kTilesX), 256);
                            return;
                        }
                    }
                    // Group 128: 16x512 tiles in two steps, four threads per group, with 256B
                    // row stores. Wins with a tile per SIMD and at most 1/8 padding blocks.
                    if constexpr(_GS == 128 && ee && kMxOut)
                    {
                        const int tiles = cols / 512, bands = rows / 16;
                        const dim3 grid2 = tile_grid(tiles, bands);
                        const int64_t tiles_total = static_cast<int64_t>(bands) * tiles;
                        const bool tiled =
                            tile_ok && rows % 16 == 0 && tiles_total >= simds_bs &&
                            tiles_total * 8 >= static_cast<int64_t>(grid2.x) * grid2.y * 7 &&
                            grid_y_ok(grid2);
                        if(tiled)
                        {
                            // Halving the tile (8x512 fp4, 16x256 fp8) shortens the serial
                            // work after the last load lands, but only while every block is
                            // resident at once; a second dispatch round costs more than it
                            // saves.
                            constexpr int kRows1  = kFp4 ? 8 : 16;
                            constexpr int kElems1 = kFp4 ? 512 : 256;
                            auto* const kernel1 =
                                tile_kernel(DynGqInt<128>{}, DynGqInt<kRows1>{}, DynGqInt<1>{});
                            static const int resident1 = dyn_gq_resident_per_cu(kernel1, 128);
                            const dim3 grid1 = tile_grid(cols / kElems1, rows / kRows1);
                            if(all_resident(grid1, resident1))
                                launch_tile(kernel1, grid1, 128);
                            else
                                launch_tile(
                                    tile_kernel(DynGqInt<128>{}, DynGqInt<16>{}, DynGqInt<2>{}),
                                    grid2, 128);
                            return;
                        }
                    }
                    auto launch_one = [&](auto blk_tag, auto fgs_tag) {
                    constexpr int32_t BS = decltype(blk_tag)::value;
                    constexpr bool fgs = decltype(fgs_tag)::value;
                    aiter::dynamic_per_group_scaled_quant_kernel<input_dtype, out_t, thread_data_size, _GS, ss, BS, ee, false,
                                                                 0, fgs, false, false, false, kDynGqTdmKPT,
                                                                 kMx32TilesX<out_t>, hh>
                        <<<grid, block, 0, stream>>>(
                        reinterpret_cast<out_t*>(out.data_ptr()),
                        reinterpret_cast<float*>(scales.data_ptr()),
                        reinterpret_cast<input_dtype*>(input.data_ptr()),
                        nullptr,
                        rows,
                        cols,
                        row_stride,
                        oob_size,
                        num_rows_ptr,
                        num_rows_factor,
                        out_row_stride,
                        scale_row_stride);
                    };
                    using BlkTuned = std::integral_constant<int32_t, kBlkTuned>;
                    using Blk64    = std::integral_constant<int32_t, 64>;
                    // full_group_stores: both groups of a pair must be live together, so
                    // rows (column-major) or groups per row (row-major) must be even. The
                    // store addresses the output in 32 bits and needs kStoreTakesDivisor.
                    constexpr bool kFgsType = std::is_same_v<out_t, opus::fp8_t> &&
                                              std::is_same_v<input_dtype, opus::bf16_t> &&
                                              ee && _GS == 128;
                    const bool fgs_pairs = kColMajor ? (num_rows_ptr == nullptr && rows % 2 == 0)
                                                     : scaleN % 2 == 0;
                    const bool fgs = kFgsType && dev.tuned && fgs_pairs && out_row_stride < 0 &&
                                     oob_size <= std::numeric_limits<int32_t>::max();
                    auto dispatch = [&](auto blk_tag) {
                        if constexpr(kFgsType)
                        {
                            if(fgs)
                            {
                                launch_one(blk_tag, std::true_type{});
                                return;
                            }
                        }
                        launch_one(blk_tag, std::false_type{});
                    };
                    if(blk_rt == kBlkTuned) dispatch(BlkTuned{});
                    else                    dispatch(Blk64{});
                });
        };

        auto do_launch = [&](auto shuffle_tag, auto e8m0_tag) {
            constexpr bool ee = decltype(e8m0_tag)::value;
            if(out.dtype() == AITER_DTYPE_fp8)
            {
                launch(opus::fp8_t{}, shuffle_tag, e8m0_tag, std::false_type{});
            }
            else if(out.dtype() == AITER_DTYPE_i8)
            {
                static_assert(true, "i8 path does not support e8m0 scale");
                AITER_CHECK(!ee, __func__, " i8 output does not support e8m0 scale");
                launch(opus::i8_t{}, shuffle_tag, std::false_type{}, std::false_type{});
            }
#if defined(__Float4_e2m1fn_x2)
            else if(out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8)
            {
                // fp4 always uses e8m0 scale regardless of `use_e8m0_scale`.
                if(hadamard_rotate)
                    launch(opus::fp4_t{}, shuffle_tag, std::true_type{}, std::true_type{});
                else
                    launch(opus::fp4_t{}, shuffle_tag, std::true_type{}, std::false_type{});
            }
#endif
            else
            {
                AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
            }
        };

        auto with_e8m0 = [&](auto shuffle_tag) {
            if(use_e8m0_scale)
                do_launch(shuffle_tag, std::true_type{});
            else
                do_launch(shuffle_tag, std::false_type{});
        };
        if(shuffle_scale)
            with_e8m0(std::true_type{});
        else
            with_e8m0(std::false_type{});
    )
}

// Backward-compat thin forwarder. Asserts fp4x2/u8 output and delegates to
// the dtype-aware canonical entry. Existing callers (Python compile_ops
// binding `dynamic_per_group_scaled_quant_fp4`, downstream tests, etc.)
// continue to work unchanged.
void dynamic_per_group_scaled_quant_fp4(aiter_tensor_t& out,         // [..., d]
                                        const aiter_tensor_t& input, // [..., d]
                                        aiter_tensor_t& scales,
                                        int group_size,
                                        bool shuffle_scale,
                                        std::optional<aiter_tensor_t> num_rows,
                                        int num_rows_factor)
{
    AITER_CHECK(out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8,
                __func__,
                " expects fp4x2 / uint8 output; use dynamic_per_group_scaled_quant for fp8/i8");
    dynamic_per_group_scaled_quant(
        out, input, scales, group_size, shuffle_scale, num_rows, num_rows_factor);
}

// Launches of the kernels whose arguments are all preloaded (see SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL).
#define SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_MAP_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE)                                \
    aiter::smooth_per_token_scaled_quant_lean_map_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA>                \
        <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                                       \
            reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                                \
            reinterpret_cast<float*>(scales.data_ptr()),                                                               \
            reinterpret_cast<input_dtype*>(input.data_ptr()),                                                          \
            reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                         \
            smooth_scale_map_ptr,                                                                                      \
            static_cast<uint32_t>(cols) | static_cast<uint32_t>(input_dim1) << 16,                                     \
            static_cast<uint32_t>(input_stride0_cols) | static_cast<uint32_t>(input_stride1_cols) << 16,               \
            static_cast<uint32_t>(out_stride0_cols) | static_cast<uint32_t>(out_stride1_cols) << 16,                   \
            lean_map_dim1_recip);

#define SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_2D_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE)                                 \
    aiter::smooth_per_token_scaled_quant_lean_2d_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA>                 \
        <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                                       \
            reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                                \
            reinterpret_cast<float*>(scales.data_ptr()),                                                               \
            reinterpret_cast<input_dtype*>(input.data_ptr()),                                                          \
            reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                         \
            out_row_stride0,                                                                                           \
            cols,                                                                                                      \
            input_stride0_cols,                                                                                        \
            out_stride0_cols);

// The same with several rows a group (smooth_per_token_scaled_quant_lean_*_rows_kernel).
#define SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_ROWS_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE, HAS_MAP, GROUP_ROWS)          \
    if constexpr(HAS_MAP)                                                                                              \
    {                                                                                                                  \
        aiter::smooth_per_token_scaled_quant_lean_map_rows_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA, GROUP_ROWS> \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                                   \
                reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                            \
                reinterpret_cast<float*>(scales.data_ptr()),                                                           \
                reinterpret_cast<input_dtype*>(input.data_ptr()),                                                      \
                reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                     \
                smooth_scale_map_ptr,                                                                                  \
                static_cast<uint32_t>(cols) | static_cast<uint32_t>(input_dim1) << 16,                                 \
                static_cast<uint32_t>(input_stride0_cols) | static_cast<uint32_t>(input_stride1_cols) << 8 |           \
                    static_cast<uint32_t>(input_dim0) << 16,                                                           \
                static_cast<uint32_t>(out_stride0_cols) | static_cast<uint32_t>(out_stride1_cols) << 16,               \
                lean_map_dim1_recip);                                                                                  \
    }                                                                                                                  \
    else                                                                                                               \
    {                                                                                                                  \
        aiter::smooth_per_token_scaled_quant_lean_2d_rows_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA, GROUP_ROWS> \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                                   \
                reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                            \
                reinterpret_cast<float*>(scales.data_ptr()),                                                           \
                reinterpret_cast<input_dtype*>(input.data_ptr()),                                                      \
                reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                     \
                out_row_stride0,                                                                                       \
                cols,                                                                                                  \
                input_stride0_cols,                                                                                    \
                out_stride0_cols,                                                                                      \
                rows);                                                                                                 \
    }

#define SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, TRANSPOSE_OUT_DIM01, HAS_MAP, HAS_HASH) \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                                       \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                                  \
        const int cu_num = get_num_cu_func();                                                                          \
        const int max_warp_per_simd = 8;                                                                               \
        /* Thread groups that fill a CU: 8 waves on each of its 4 SIMDs. Same count as before for groups */            \
        /* of 4 or 8 waves, and defined for a one-wave group (BLOCK_SIZE is parenthesized on purpose). */              \
        const int tg_per_cu = max_warp_per_simd * 4 * opus::get_warp_size() / (BLOCK_SIZE);                            \
        int grid_size = enable_ps ? tg_per_cu * cu_num : rows;                                                         \
        /* One-wave groups, more rows than about 2 groups a SIMD: launching a group for every row costs */             \
        /* more than letting part of the groups take a second row. Launch a whole number of groups a */                \
        /* SIMD (steps of 4 * cu_num), one step for every 7 * cu_num rows (at most 1.75 rows a group, */               \
        /* the first groups launched take the extra row), not below 2 a SIMD for 8 elements a thread */                \
        /* and 3 for 16 (measured on gfx950; below that one group a row is as fast or faster). */                      \
        if(enable_ps && (BLOCK_SIZE) == OneWaveBlockSize)                                                              \
        {                                                                                                              \
            const int tg_step = 4 * cu_num;                                                                            \
            const int row_step = 7 * cu_num;                                                                           \
            const int min_steps = (THREAD_DATA) <= 8 ? 2 : 3;                                                          \
            const int steps = (static_cast<int64_t>(rows) + row_step - 1) / row_step;                                  \
            grid_size = std::min(grid_size, std::max(steps, min_steps) * tg_step);                                     \
        }                                                                                                              \
        /* The kernel splits its rows over num_tg groups: groups past the row count get no row, so do */               \
        /* not launch them. Not when the row count comes from device memory (num_rows) or for calls */                 \
        /* with a hash: those keep the launch they had. */                                                             \
        if(num_rows_ptr == nullptr && smooth_scale_map_hash_ptr == nullptr)                                            \
            grid_size = std::min(grid_size, std::max(rows, 1));                                                        \
        /* One-wave groups, still more rows than groups, and a call the lean kernels take: two rows a */               \
        /* group, side by side with their loads issued together (..._lean_*_rows_kernel), on */                        \
        /* ceil(rows / 2) groups. Measured on gfx950 against the launch above: faster up to 8 times */                 \
        /* the full launch (tg_per_cu * cu_num groups) for 4 / 8 elements a thread, up to twice it */                  \
        /* for rows that fit 12 elements a thread and up to once it for 16; past that the launch above. */             \
        int lean_group_rows = 0;                                                                                       \
        constexpr bool lean_rows_k = !(TRANSPOSE_OUT_DIM01) && !(HAS_HASH) &&                                          \
                                     (BLOCK_SIZE) == OneWaveBlockSize &&                                               \
                                     !std::is_same_v<DTYPE_O, opus::fp4_t>;                                            \
        if constexpr(lean_rows_k)                                                                                      \
        {                                                                                                              \
            const int64_t lean_rows_max = (int64_t)tg_per_cu * cu_num *                                                \
                ((THREAD_DATA) <= 8 ? 8 : (cols <= 12 * (BLOCK_SIZE) ? 2 : 1));                                        \
            if(lean_ok && ((HAS_MAP) ? lean_map_rows_ok : lean_2d_ok) && grid_size < rows &&                           \
               rows <= lean_rows_max)                                                                                  \
            {                                                                                                          \
                lean_group_rows = 2;                                                                                   \
                grid_size = (rows + lean_group_rows - 1) / lean_group_rows;                                            \
            }                                                                                                          \
        }                                                                                                              \
        dim3 const grid(grid_size);                                                                                    \
        /* A group for every row, no hash / num_rows / transposed out: the kernels whose arguments are */              \
        /* all preloaded (smooth_per_token_scaled_quant_lean_*_kernel), same thread group, same bytes. */              \
        constexpr bool lean_k = !(TRANSPOSE_OUT_DIM01) && !(HAS_HASH) && (BLOCK_SIZE) <= BlockSize &&                  \
                                !std::is_same_v<DTYPE_O, opus::fp4_t>;                                                 \
        /* A one-wave group of 16 elements a thread whose row fits 12 a thread (cols <= 12 * wave): */                 \
        /* the lean kernels take it with 12, so every lane holds data and runs 12 elements' worth of */                \
        /* instructions. A max is exact and each element is quantized as before: same bytes. */                        \
        constexpr bool lean_td12 = (THREAD_DATA) == 16 && (BLOCK_SIZE) == OneWaveBlockSize;                            \
        bool lean_launched = false;                                                                                    \
        if constexpr(lean_k)                                                                                           \
        {                                                                                                              \
            if constexpr((BLOCK_SIZE) == OneWaveBlockSize)                                                             \
            {                                                                                                          \
                if(lean_group_rows)                                                                                    \
                {                                                                                                      \
                    if(lean_td12 && cols <= 12 * (BLOCK_SIZE))                                                         \
                        SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_ROWS_LAUNCH(DTYPE_O, lean_td12 ? 12 : (THREAD_DATA), BLOCK_SIZE, HAS_MAP, 2) \
                    else                                                                                               \
                        SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_ROWS_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE, HAS_MAP, 2)   \
                    lean_launched = true;                                                                              \
                }                                                                                                      \
            }                                                                                                          \
            if(!lean_launched && lean_ok && grid_size == rows)                                                         \
            {                                                                                                          \
                if constexpr(HAS_MAP)                                                                                  \
                {                                                                                                      \
                    if(lean_map_ok)                                                                                    \
                    {                                                                                                  \
                        if(lean_td12 && cols <= 12 * (BLOCK_SIZE))                                                     \
                            SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_MAP_LAUNCH(DTYPE_O, lean_td12 ? 12 : (THREAD_DATA), BLOCK_SIZE)\
                        else                                                                                           \
                            SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_MAP_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE)            \
                        lean_launched = true;                                                                          \
                    }                                                                                                  \
                }                                                                                                      \
                else                                                                                                   \
                {                                                                                                      \
                    if(lean_2d_ok)                                                                                     \
                    {                                                                                                  \
                        if(lean_td12 && cols <= 12 * (BLOCK_SIZE))                                                     \
                            SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_2D_LAUNCH(DTYPE_O, lean_td12 ? 12 : (THREAD_DATA), BLOCK_SIZE)\
                        else                                                                                           \
                            SMOOTH_PER_TOKEN_SCALED_QUANT_LEAN_2D_LAUNCH(DTYPE_O, THREAD_DATA, BLOCK_SIZE)             \
                        lean_launched = true;                                                                          \
                    }                                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
        if(!lean_launched)                                                                                             \
        {                                                                                                              \
            aiter::quant_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA, TRANSPOSE_OUT_DIM01, HAS_MAP, HAS_HASH, MAX_EXPERT_SIZE> \
                <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                               \
                    reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                        \
                    reinterpret_cast<float*>(scales.data_ptr()),                                                       \
                    reinterpret_cast<input_dtype*>(input.data_ptr()),                                                  \
                    reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                 \
                    smooth_scale_map_ptr,                                                                              \
                    smooth_scale_map_hash_ptr,                                                                         \
                    grid_size,                                                                                         \
                    cols,                                                                                              \
                    num_rows_ptr,                                                                                      \
                    num_rows_factor,                                                                                   \
                    input_dim0,                                                                                        \
                    input_dim1,                                                                                        \
                    input_stride0_cols,                                                                                \
                    input_stride1_cols,                                                                                \
                    out_stride0_cols,                                                                                  \
                    out_stride1_cols,                                                                                  \
                    smooth_scale_map_hash_size,                                                                        \
                    out_row_stride0,                                                                                   \
                    out_row_stride1);                                                                                  \
        }                                                                                                              \
    });

#define SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE)                             \
    if(transpose_out_dim01)                                                                                                    \
    {                                                                                                                          \
        if(smooth_scale_map_ptr != nullptr && smooth_scale_map_hash_ptr != nullptr)                                            \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, true, true)        \
        else if(smooth_scale_map_ptr != nullptr)                                                                               \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, true, false)       \
        else                                                                                                                   \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, false, false)      \
    }                                                                                                                          \
    else                                                                                                                       \
    {                                                                                                                          \
        if(smooth_scale_map_ptr != nullptr && smooth_scale_map_hash_ptr != nullptr)                                            \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, true, true)       \
        else if(smooth_scale_map_ptr != nullptr)                                                                               \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, true, false)      \
        else                                                                                                                   \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, false, false)     \
    }

// The launches without a hash only (the one-wave tiers below never take a hash call).
#define SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_NOHASH_(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE)                      \
    if(transpose_out_dim01)                                                                                                    \
    {                                                                                                                          \
        if(smooth_scale_map_ptr != nullptr)                                                                                    \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, true, false)       \
        else                                                                                                                   \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, false, false)      \
    }                                                                                                                          \
    else                                                                                                                       \
    {                                                                                                                          \
        if(smooth_scale_map_ptr != nullptr)                                                                                    \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, true, false)      \
        else                                                                                                                   \
            SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, false, false)     \
    }

// int8 / fp8 out: a row that fits one wave (4, 8 or 16 elements a thread) gets a one-wave thread group.
// The row's max is then a plain wave reduce (no LDS, no barrier) and no wave runs the row body
// without data; four times as many groups share the rows. The elements a thread holds and the
// arithmetic on them are those of the 4-wave tiers, so the bytes are the same. Kept on the 4-wave
// launch: calls with a hash (every group copies the hash table to LDS, 4 loads a thread there and
// 16 in a one-wave group), calls whose row count is read on the device (num_rows) and
// enable_ps = false.
// Rows of at most 4 waves' worth of elements (cols <= 4 * wave) take 4 elements a thread: the row
// spreads over twice the lanes of the wave and every lane runs half the per-element instructions
// (convert, multiply, max, quantize) of the 8-element tier. A max is exact, so the row's scale does
// not depend on how the elements are split over the lanes, and each element is quantized as before.
#define SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH_ONE_WAVE(quant_kernel, DTYPE_O, cols)              \
    if(one_wave_ok && cols <= 4 * OneWaveBlockSize)                                                      \
    {                                                                                                    \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_NOHASH_(quant_kernel, DTYPE_O, 4, OneWaveBlockSize)    \
    }                                                                                                    \
    else if(one_wave_ok && cols <= 8 * OneWaveBlockSize)                                                 \
    {                                                                                                    \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_NOHASH_(quant_kernel, DTYPE_O, 8, OneWaveBlockSize)    \
    }                                                                                                    \
    else if(one_wave_ok && cols <= 16 * OneWaveBlockSize)                                                \
    {                                                                                                    \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_NOHASH_(quant_kernel, DTYPE_O, 16, OneWaveBlockSize)   \
    }                                                                                                    \
    else                                                                                                 \
    {                                                                                                    \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(quant_kernel, DTYPE_O, cols)                       \
    }

#define SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(quant_kernel, DTYPE_O, cols)           \
    if(cols <= 8 * BlockSize)                                                                \
    {                                                                                        \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_(quant_kernel, DTYPE_O, 8, BlockSize)      \
    }                                                                                        \
    else if(cols <= 16 * BlockSize)                                                          \
    {                                                                                        \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_(quant_kernel, DTYPE_O, 16, BlockSize)     \
    }                                                                                        \
    else if(cols <= 16 * BlockSize * 2)                                                      \
    {                                                                                        \
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL_(quant_kernel, DTYPE_O, 16, BlockSize * 2) \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        AITER_CHECK(false, "input last dim has exceeded the maximum value ", 32 * BlockSize); \
    }

// The cols == 64 tier: BLOCK_SIZE / 8 rows a thread group, one group per that many rows.
#define SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE, HAS_MAP)                                 \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                                       \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                                  \
        const int64_t rows64_input_bytes = rows64_input_rows * cols * (int64_t)sizeof(input_dtype);                    \
        if(rows64_input_bytes <= rows64_max_bytes)                                                                     \
        {                                                                                                              \
            dim3 const grid((rows + (BLOCK_SIZE) / 8 - 1) / ((BLOCK_SIZE) / 8));                                       \
            aiter::smooth_per_token_scaled_quant_rows64_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, HAS_MAP>              \
                <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                               \
                    reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                        \
                    reinterpret_cast<float*>(scales.data_ptr()),                                                       \
                    reinterpret_cast<input_dtype*>(input.data_ptr()),                                                  \
                    reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                 \
                    smooth_scale_map_ptr,                                                                              \
                    rows,                                                                                              \
                    input_dim1,                                                                                        \
                    input_stride0_cols,                                                                                \
                    input_stride1_cols,                                                                                \
                    out_stride0_cols,                                                                                  \
                    out_stride1_cols,                                                                                  \
                    static_cast<uint32_t>(out_row_stride0),                                                            \
                    static_cast<uint32_t>(out_row_stride1),                                                            \
                    static_cast<uint32_t>(rows64_input_bytes),                                                         \
                    static_cast<uint32_t>(rows64_smooth_scale_bytes),                                                  \
                    static_cast<uint32_t>(rows64_out_bytes));                                                          \
            rows64_launched = true;                                                                                    \
        }                                                                                                              \
    });

// The two kernels with preloaded arguments (see smooth_quant_rows64_lane).
#define SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_2D_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE)                                     \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                                     \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                                \
        if(rows64_input_rows * cols * (int64_t)sizeof(input_dtype) <= rows64_max_bytes)                              \
        {                                                                                                            \
            dim3 const grid((rows + (BLOCK_SIZE) / 8 - 1) / ((BLOCK_SIZE) / 8));                                     \
            aiter::smooth_per_token_scaled_quant_rows64_2d_kernel<input_dtype, DTYPE_O, BLOCK_SIZE>                  \
                <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                             \
                    reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                      \
                    reinterpret_cast<float*>(scales.data_ptr()),                                                     \
                    reinterpret_cast<input_dtype*>(input.data_ptr()),                                                \
                    reinterpret_cast<float*>(smooth_scale.data_ptr()),                                               \
                    rows,                                                                                            \
                    input_stride0_cols,                                                                              \
                    out_stride0_cols,                                                                                \
                    static_cast<uint32_t>(out_row_stride0),                                                          \
                    static_cast<uint32_t>(rows64_smooth_scale_bytes));                                               \
            rows64_launched = true;                                                                                  \
        }                                                                                                            \
    });

#define SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_MAP_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE)                                    \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                                     \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                                \
        if(rows64_input_rows * cols * (int64_t)sizeof(input_dtype) <= rows64_max_bytes)                              \
        {                                                                                                            \
            dim3 const grid((rows + (BLOCK_SIZE) / 8 - 1) / ((BLOCK_SIZE) / 8));                                     \
            aiter::smooth_per_token_scaled_quant_rows64_map_kernel<input_dtype, DTYPE_O, BLOCK_SIZE>                 \
                <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                             \
                    reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                      \
                    reinterpret_cast<float*>(scales.data_ptr()),                                                     \
                    reinterpret_cast<input_dtype*>(input.data_ptr()),                                                \
                    reinterpret_cast<float*>(smooth_scale.data_ptr()),                                               \
                    smooth_scale_map_ptr,                                                                            \
                    rows,                                                                                            \
                    static_cast<uint32_t>(input_dim1) | static_cast<uint32_t>(input_stride1_cols) << 16,             \
                    static_cast<uint32_t>(input_stride0_cols) | static_cast<uint32_t>(out_stride0_cols) << 16,       \
                    static_cast<uint32_t>(out_stride1_cols) | static_cast<uint32_t>(rows64_smooth_rows) << 16);      \
            rows64_launched = true;                                                                                  \
        }                                                                                                            \
    });

#define SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_DISPATCH(DTYPE_O, BLOCK_SIZE)                                    \
    if(rows64_2d)                                                                                                    \
    {                                                                                                                \
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_2D_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE)                                     \
    }                                                                                                                \
    else if(rows64_packed_map)                                                                                       \
    {                                                                                                                \
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_MAP_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE)                                    \
    }                                                                                                                \
    else if(smooth_scale_map_ptr != nullptr)                                                                         \
    {                                                                                                                \
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE, true)                                  \
    }                                                                                                                \
    else                                                                                                             \
    {                                                                                                                \
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_IMPL(DTYPE_O, BLOCK_SIZE, false)                                 \
    }

void smooth_per_token_scaled_quant(
    aiter_tensor_t& out,         // [..., d]
    const aiter_tensor_t& input, // [..., d]
    aiter_tensor_t& scales,
    const aiter_tensor_t& smooth_scale,
    std::optional<aiter_tensor_t> smooth_scale_map,
    bool shuffle_scale,
    std::optional<aiter_tensor_t> num_rows,
    int num_rows_factor,
    std::optional<aiter_tensor_t> smooth_scale_map_hash,
    bool enable_ps)
{

    int const cols        = input.size(-1);
    int const rows        = input.numel() / cols;
    int32_t* num_rows_ptr = num_rows.has_value() ? reinterpret_cast<int32_t*>(num_rows->data_ptr()) : nullptr;
    int32_t* smooth_scale_map_ptr =
        smooth_scale_map.has_value() ? reinterpret_cast<int32_t*>(smooth_scale_map->data_ptr()) : nullptr;
    int32_t* smooth_scale_map_hash_ptr =
        smooth_scale_map_hash.has_value() ? reinterpret_cast<int32_t*>(smooth_scale_map_hash->data_ptr()) : nullptr;
    AITER_CHECK(
        input.dim() < 4, __func__, " only support input dim <=3, but get dim: ", input.dim());
    int32_t input_dim0    = input.size(0);
    int32_t input_dim1    = input.dim() > 2 ? input.size(1) : 1;
    int64_t input_stride0 = input.stride(0);
    int64_t input_stride1 = input.dim() > 2 ? input.stride(1) : cols;
    int32_t out_dim0 = out.size(0);
    int32_t out_dim1 = out.dim() > 2 ? out.size(1) : 1;
    int64_t out_stride0 = out.stride(0);
    int64_t out_stride1 = out.dim() > 2 ? out.stride(1) : cols;
    int32_t input_stride0_cols = input_stride0 / cols;
    int32_t input_stride1_cols = input_stride1 / cols;
    int32_t out_stride0_cols = out_stride0 / cols;
    int32_t out_stride1_cols = out_stride1 / cols;
    // Where a row starts in out, in elements: by default its scale index times cols.
    int64_t out_row_stride0 = (int64_t)out_stride0_cols * (int64_t)cols;
    int64_t out_row_stride1 = (int64_t)out_stride1_cols * (int64_t)cols;
    // A 2D int8 / fp8 out whose rows are padded (row stride larger than cols): rows start
    // at their own stride, scales stay one per row.
    if(out.dim() == 2 && out_stride0 > cols &&
       (out.dtype() == AITER_DTYPE_fp8 || out.dtype() == AITER_DTYPE_i8))
    {
        out_row_stride0  = out_stride0;
        out_stride0_cols = 1;
    }
    constexpr int32_t MAX_EXPERT_SIZE = 1024;
    int32_t smooth_scale_map_hash_size =
        smooth_scale_map_hash.has_value() ? smooth_scale_map_hash->numel() : 0;
    AITER_CHECK(
        smooth_scale_map_hash_size <= MAX_EXPERT_SIZE, __func__, " smooth_scale_map_hash_size is too large, only support <= ", MAX_EXPERT_SIZE);
    AITER_CHECK((input_dim0 * input_dim1 == out_dim0 * out_dim1) && (input_dim0 == out_dim0 || input_dim0 == out_dim1),
        __func__, "This kernel view input as 3D (m,k,n) and output as 3D (m,k,n)/(k,m,n)");
    const bool transpose_out_dim01 = input_dim0 != out_dim0;

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    // One wave: the thread group of the short-row tiers (SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH_ONE_WAVE).
    // A literal, not opus::get_warp_size(): it is a template argument of the kernels launched
    // below, and that function gives 64 in the host pass of every target but 32 in the device
    // pass of a wave-32 target (gfx1250), so the host would launch kernel instances the device
    // code object does not hold. Every short-row tier (rows64, one-wave, lean) is taken only
    // when the device's wave has 64 lanes (asked at run time); on a wave-32 device their calls
    // go to the 4- / 8-wave kernels they ran on before those tiers existed. The one-wave and
    // lean kernels are built on a 64-lane wave; the rows64 kernels are not, but they have not
    // been run on a wave-32 device.
    constexpr int32_t OneWaveBlockSize = 64;
    const bool wave64_ps =
        enable_ps && get_warp_size_func() == static_cast<uint32_t>(OneWaveBlockSize);
    const bool one_wave_ok =
        wave64_ps && num_rows_ptr == nullptr && smooth_scale_map_hash_ptr == nullptr;

    // 64 < cols <= 4096 with a thread group for every row (decided where the grid is, in
    // SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_IMPL): the kernels whose arguments are all preloaded
    // (smooth_per_token_scaled_quant_lean_2d_kernel / _lean_map_kernel). Without hash, num_rows
    // and transposed out only; the map form also needs dimensions and strides that fit its 16-bit
    // fields, rows * input_dim1 below 2^31 (its division by a reciprocal), an out whose rows
    // start at their scale index times cols, scale indices in int32, and a smooth scale of at
    // least one row (a row with a negative id loads scale row 0 there and stores nothing).
    const bool lean_ok = one_wave_ok && cols > 64 && cols <= 16 * BlockSize &&
                         (int64_t)input_dim0 * (int64_t)input_dim1 == (int64_t)rows;
    const bool lean_2d_ok = smooth_scale_map_ptr == nullptr && input_dim1 == 1;
    const bool lean_map_ok =
        smooth_scale_map_ptr != nullptr && (int64_t)smooth_scale.numel() >= (int64_t)cols &&
        input_dim1 >= 1 && input_dim1 <= 0xffff &&
        input_stride0_cols >= 0 && input_stride0_cols <= 0xffff && input_stride1_cols >= 0 &&
        input_stride1_cols <= 0xffff && out_stride0_cols >= 0 && out_stride0_cols <= 0xffff &&
        out_stride1_cols >= 0 && out_stride1_cols <= 0xffff &&
        (int64_t)rows * (int64_t)input_dim1 < (int64_t(1) << 31) &&
        out_row_stride0 == (int64_t)out_stride0_cols * cols &&
        out_row_stride1 == (int64_t)out_stride1_cols * cols &&
        (int64_t)(input_dim1 - 1) * out_stride1_cols +
                (int64_t)(input_dim0 - 1) * out_stride0_cols <= (int64_t)INT32_MAX;

    // Several rows a group (smooth_per_token_scaled_quant_lean_map_rows_kernel): input strides in
    // 8 bits and input_dim0 in 16.
    const bool lean_map_rows_ok = lean_map_ok && input_stride0_cols <= 0xff &&
                                  input_stride1_cols <= 0xff && input_dim0 >= 1 && input_dim0 <= 0xffff;

    // ceil(2^31 / input_dim1): the map form's token / input_dim1 as one multiply-high.
    const uint32_t lean_map_dim1_recip =
        lean_map_ok ? static_cast<uint32_t>(((int64_t(1) << 31) + input_dim1 - 1) / input_dim1) : 0;

    // cols == 64 on a 64-lane wave, without hash, transpose or num_rows, and not with
    // enable_ps = false (that call keeps its launch of a thread group for every row, as in the
    // other short-row tiers): rows
    // side by side in a wave (smooth_per_token_scaled_quant_rows64_kernel). That kernel addresses input, smooth scale,
    // map and out with 32-bit byte offsets from the tensors' starts, so it is launched only when
    // every row it can reach lies in the first 2^31 bytes; anything else takes the launch below.
    constexpr int64_t rows64_max_bytes = int64_t(1) << 31;
    const int64_t rows64_input_rows = (int64_t)(input_dim1 - 1) * input_stride1_cols +
                                      (int64_t)(input_dim0 - 1) * input_stride0_cols + 1;
    const int64_t rows64_out_bytes = (int64_t)(input_dim1 - 1) * out_row_stride1 +
                                     (int64_t)(input_dim0 - 1) * out_row_stride0 + cols;
    const int64_t rows64_smooth_scale_bytes = (int64_t)smooth_scale.numel() * (int64_t)sizeof(float);
    const bool rows64 =
        wave64_ps && cols == 64 && rows > 0 && !transpose_out_dim01 && num_rows_ptr == nullptr &&
        !(smooth_scale_map_ptr != nullptr && smooth_scale_map_hash_ptr != nullptr) &&
        input_stride0_cols >= 0 && input_stride1_cols >= 0 && out_row_stride0 >= 0 &&
        out_row_stride1 >= 0 && (int64_t)rows * (int64_t)sizeof(int) <= rows64_max_bytes &&
        rows64_out_bytes <= rows64_max_bytes && rows64_smooth_scale_bytes <= rows64_max_bytes;
    // Call shapes whose kernel arguments fit the preloaded 14 dwords (smooth_quant_rows64_lane):
    // a 2D call without map, and a call with map whose dimensions and strides fit 16-bit fields.
    const bool rows64_2d = smooth_scale_map_ptr == nullptr && input_dim1 == 1;
    const int64_t rows64_smooth_rows = (int64_t)smooth_scale.numel() / cols;
    const bool rows64_packed_map =
        smooth_scale_map_ptr != nullptr && input_dim1 <= 0xffff && input_stride0_cols <= 0xffff &&
        input_stride1_cols <= 0xffff && out_stride0_cols >= 0 && out_stride0_cols <= 0xffff &&
        out_stride1_cols >= 0 && out_stride1_cols <= 0xffff &&
        out_row_stride0 == (int64_t)out_stride0_cols * cols &&
        out_row_stride1 == (int64_t)out_stride1_cols * cols &&
        (int64_t)smooth_scale.numel() == rows64_smooth_rows * cols && rows64_smooth_rows <= 0xffff;
    // Launched with thread groups of BlockSize threads: 32 rows a group.
    bool rows64_launched = false;
    if(rows64 && out.dtype() == AITER_DTYPE_fp8)
    {
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_DISPATCH(opus::fp8_t, BlockSize);
    }
    else if(rows64 && out.dtype() == AITER_DTYPE_i8)
    {
        SMOOTH_PER_TOKEN_SCALED_QUANT_ROWS64_KERNEL_DISPATCH(opus::i8_t, BlockSize);
    }
    if(rows64_launched)
        return;

    if(out.dtype() == AITER_DTYPE_fp8)
    {
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH_ONE_WAVE(
            smooth_per_token_scaled_quant_kernel, opus::fp8_t, cols);
    }
    else if(out.dtype() == AITER_DTYPE_i8)
    {
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH_ONE_WAVE(
            smooth_per_token_scaled_quant_kernel, opus::i8_t, cols);
    }
#if defined(__Float4_e2m1fn_x2)
    else if(out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8)
    {
        SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_DISPATCH(
            smooth_per_token_scaled_quant_kernel, opus::fp4_t, cols);
    }
#endif
    else
    {
        AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
    }
}

template <typename DTYPE, int BLOCK_SIZE = 256, int thread_data_size = 4, int MAX_ITERS = 10000>
__global__ void partial_transpose_kernel(DTYPE* __restrict__ out,
                                         DTYPE* __restrict__ input,
                                         const int* __restrict__ num_rows,
                                         const int cols)
{
    using vec_i                     = opus::vector_t<DTYPE, thread_data_size>;
    int GRID_SIZE                   = gridDim.x;
    int ori_rows                    = *num_rows;
    int thread_per_row              = (cols + thread_data_size - 1) / thread_data_size;
    auto const* ptr_i               = reinterpret_cast<DTYPE const*>(input);
    static constexpr int32_t ooba_i = 4 / sizeof(DTYPE);
    const int32_t oob_i             = (ori_rows * cols + ooba_i - 1) / ooba_i * ooba_i;
    static constexpr int32_t load_chunk_bytes = sizeof(DTYPE) * thread_data_size % 16 == 0 ? 16 : (sizeof(DTYPE) * thread_data_size % 8 == 0 ? 8 : 4);
    auto buffer_i = opus::make_gmem<DTYPE>(ptr_i, oob_i * sizeof(DTYPE));
    for(int i = 0; i < MAX_ITERS; i++)
    {
        int64_t y = i * GRID_SIZE * BLOCK_SIZE + blockIdx.x * BLOCK_SIZE + threadIdx.x;
        int x     = y % thread_per_row * thread_data_size;
        y         = y / thread_per_row;
        if(y >= ori_rows)
            return;
        vec_i input_vecs   = load_vector_nbytes<DTYPE, thread_data_size, load_chunk_bytes>(buffer_i, y * cols + x);
        int64_t out_offset = x * ori_rows + y;
        // printf("blockIdx: %d, threadIdx:%d, y: %d, x: %d, ori_rows: %d, cols: %d, val:%f\n",
        // blockIdx.x, threadIdx.x, y, x, ori_rows, cols,
        // static_cast<float>(input_vecs[0]));
        for(int j = 0; j < thread_data_size; j++)
        {
            if((x + j) < cols)
            {
                out[out_offset + j * ori_rows] = input_vecs[j];
            }
        }
    }
}

void partial_transpose(aiter_tensor_t& out,         // [rows, d]
                       const aiter_tensor_t& input, // [rows, d]
                       const aiter_tensor_t& num_rows)
{
    AITER_CHECK(out.is_contiguous());
    AITER_CHECK(input.is_contiguous());

    uint32_t num_cu       = get_num_cu_func();
    int const cols        = input.size(-1);
    int const rows        = input.numel() / cols;
    int32_t* num_rows_ptr = reinterpret_cast<int32_t*>(num_rows.data_ptr());

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    if(cols <= 1024)
    {
        const int BlockSize        = 256;
        const int GridSize         = num_cu * 8; // Adjust as needed
        const int thread_data_size = 1024 / BlockSize;

        dim3 grid(GridSize);
        dim3 block(BlockSize);

        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "partial_transpose_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            aiter::partial_transpose_kernel<input_dtype, BlockSize, thread_data_size>
                <<<grid, block, 0, stream>>>(reinterpret_cast<input_dtype*>(out.data_ptr()),
                                             reinterpret_cast<input_dtype*>(input.data_ptr()),
                                             num_rows_ptr,
                                             cols);
        });
    }
    else if(cols <= 2048)
    {
        const int BlockSize        = 256;
        const int GridSize         = num_cu * 4;
        const int thread_data_size = 2048 / BlockSize;

        dim3 grid(GridSize);
        dim3 block(BlockSize);

        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "partial_transpose_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            aiter::partial_transpose_kernel<input_dtype, BlockSize, thread_data_size>
                <<<grid, block, 0, stream>>>(reinterpret_cast<input_dtype*>(out.data_ptr()),
                                             reinterpret_cast<input_dtype*>(input.data_ptr()),
                                             num_rows_ptr,
                                             cols);
        });
    }
    else if(cols <= 4096)
    {
        const int BlockSize        = 256;
        const int GridSize         = num_cu * 2;
        const int thread_data_size = 4096 / BlockSize;

        dim3 grid(GridSize);
        dim3 block(BlockSize);

        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "partial_transpose_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            aiter::partial_transpose_kernel<input_dtype, BlockSize, thread_data_size>
                <<<grid, block, 0, stream>>>(reinterpret_cast<input_dtype*>(out.data_ptr()),
                                             reinterpret_cast<input_dtype*>(input.data_ptr()),
                                             num_rows_ptr,
                                             cols);
        });
    }
    else if(cols <= 8192)
    {
        const int BlockSize        = 512;
        const int GridSize         = num_cu;
        const int thread_data_size = 8192 / BlockSize;

        dim3 grid(GridSize);
        dim3 block(BlockSize);

        VLLM_DISPATCH_FLOATING_TYPES_rmTorch(input.dtype(), "partial_transpose_kernel", [&] {
            using input_dtype = typename aiter::hip2opus<scalar_t>::type;
            aiter::partial_transpose_kernel<input_dtype, BlockSize, thread_data_size>
                <<<grid, block, 0, stream>>>(reinterpret_cast<input_dtype*>(out.data_ptr()),
                                             reinterpret_cast<input_dtype*>(input.data_ptr()),
                                             num_rows_ptr,
                                             cols);
        });
    }
    else
    {
        AITER_CHECK(false, __func__, " cols is not supported: ", cols);
    }
}


template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size = 16, bool transpose_out_dim01 = false, bool has_smscale_hash = false, int max_smscale_map_hash_size = 1024>
__global__ void moe_smooth_per_token_scaled_quant_kernel_v1(DTYPE_O* __restrict__ out,
                                                     float* __restrict__ scale,
                                                     DTYPE_I* __restrict__ input,
                                                     float* __restrict__ smooth_scale,
                                                     int* __restrict__ smooth_scale_map,
                                                     int* __restrict__ smooth_scale_map_hash,
                                                     const int32_t num_rows,
                                                     const int32_t m_repeat,
                                                     const int32_t cols,
                                                     const int32_t input_stride     = 1,
                                                     const int32_t smooth_scale_map_hash_size = 256)
{
    __shared__ int32_t smooth_scale_map_hash_shared[1024];
    int token_idx = blockIdx.x;
    int lane_idx = threadIdx.x % WARP_SIZE;
    static constexpr int32_t vec_size_i =
        thread_data_size == 0 ? 16 / sizeof(DTYPE_I) : thread_data_size;
    static constexpr int32_t load_chunk_bytes = 
        (sizeof(DTYPE_I) * vec_size_i % 16 == 0 ? 16 : (sizeof(DTYPE_I) * vec_size_i % 8 == 0 ? 8 : 4));
    if constexpr(has_smscale_hash)
    {
        auto buffer_hash = opus::make_gmem<int>(smooth_scale_map_hash, smooth_scale_map_hash_size * sizeof(int));
        constexpr int32_t async_load_num = (max_smscale_map_hash_size + block_size - 1) / block_size;
        static_assert(max_smscale_map_hash_size <= 1024, "max_smscale_map_hash_size must be less than 1024");
        #pragma unroll
        for(int i = 0; i < async_load_num; i++)
        {
#if defined(__GFX9__)
            const int lds_ptr_sgpr = __builtin_amdgcn_readfirstlane((reinterpret_cast<uintptr_t>((smooth_scale_map_hash_shared + threadIdx.x / WARP_SIZE * WARP_SIZE + i * block_size))));
            uint32_t offset = threadIdx.x * sizeof(int) + i * block_size * sizeof(int);
            asm volatile( "s_mov_b32 m0 %0\n\t"
                "buffer_load_dword %1, %2, 0 offen offset:0 lds\n\t"
                ::"s"(lds_ptr_sgpr), "v"(offset), "s"(buffer_hash.cached_rsrc): "memory", "m0");
#else
            buffer_hash.async_load(smooth_scale_map_hash_shared + threadIdx.x + i * block_size, threadIdx.x + i * block_size);
#endif
        }
    }
    int smscale_map_idx_list = 0;
    auto buffer_map = opus::make_gmem<int>(smooth_scale_map + token_idx * m_repeat, m_repeat * sizeof(int));
    smscale_map_idx_list = buffer_map.load(lane_idx)[0];
    using vec_i = opus::vector_t<DTYPE_I, vec_size_i>;
    using vec_f = opus::vector_t<float, vec_size_i>;
    vec_f vec_input_f;
    float* input_f_ptr = reinterpret_cast<float*>(&vec_input_f);
    auto buffer_input = opus::make_gmem<DTYPE_I>(input + (int64_t)token_idx * (int64_t)input_stride, cols * sizeof(DTYPE_I));
    vec_i vec_input = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes, RT>(buffer_input, threadIdx.x * vec_size_i);
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    opus::s_wait_loadcnt(opus::number<vec_size_i * sizeof(DTYPE_I) / load_chunk_bytes>{});
#else
    opus::s_waitcnt_vmcnt(opus::number<vec_size_i * sizeof(DTYPE_I) / load_chunk_bytes>{});
#endif
    __syncthreads();
    if constexpr(has_smscale_hash)
    {
        if(lane_idx < m_repeat && smscale_map_idx_list >= 0 && smscale_map_idx_list < smooth_scale_map_hash_size)
        {
            smscale_map_idx_list = smooth_scale_map_hash_shared[smscale_map_idx_list];
        }
    }
    for(int i = 0; i < vec_size_i; i++)
    {
        vec_input_f[i] = opus::cast<opus::fp32_t>(vec_input[i]);
    }
    for(int i = 0; i < m_repeat; i++)
    {
        // One wave holds WARP_SIZE expert ids: load the next batch every WARP_SIZE experts.
        int i_rem = i & (WARP_SIZE - 1);
        if(i_rem == 0 && i > 0)
        {
            smscale_map_idx_list = buffer_map.load(lane_idx + i)[0];
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
            opus::s_wait_loadcnt(opus::number<0>{});
#else
            opus::s_waitcnt_vmcnt(opus::number<0>{});
#endif
            if constexpr(has_smscale_hash)
            {
                if(lane_idx + i < m_repeat && smscale_map_idx_list >= 0 && smscale_map_idx_list < smooth_scale_map_hash_size)
                {
                    smscale_map_idx_list = smooth_scale_map_hash_shared[smscale_map_idx_list];
                }
            }
        }
        int32_t smscale_map_idx = __builtin_amdgcn_readlane(smscale_map_idx_list, i_rem);
        if(smscale_map_idx < 0)
        {
            continue;
        }
        // As in smooth_per_token_scaled_quant_kernel: every wave has read the previous slot's
        // partial maxima before this slot's are written.
        if constexpr(block_size > WARP_SIZE)
        {
            if(i > 0)
                __syncthreads();
        }
        auto res = smooth_data_to_per_row_scale<float, DTYPE_O, block_size, thread_data_size>(
            input_f_ptr, smooth_scale, smscale_map_idx, cols);
        float row_scale = std::get<0>(res);
        float* vec_ptr  = reinterpret_cast<float*>(&std::get<1>(res));

        int out_token_idx;
        if constexpr(transpose_out_dim01)
        {   
            out_token_idx = i * num_rows + token_idx;
        }
        else
        {
            out_token_idx = token_idx * m_repeat + i;
        }
        if(threadIdx.x == 0)
        {
            if constexpr(std::is_same_v<DTYPE_O, opus::fp4_t>)
            {
                auto* tmp        = reinterpret_cast<uint8_t*>(scale);
                uint8_t exponent = (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0b11111111;
                tmp[out_token_idx]   = exponent;
            }
            else
            {
                scale[out_token_idx] = row_scale;
            }
        }

        int64_t out_offset = (int64_t)out_token_idx * (int64_t)cols;    
        scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(out, vec_ptr, &row_scale, cols, out_offset);
    }
}


#define MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, TRANSPOSE_OUT_DIM01, HAS_HASH) \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                                       \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                                  \
        int grid_size = rows;                                                                                          \
        dim3 const grid(grid_size);                                                                                    \
        aiter::quant_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA, TRANSPOSE_OUT_DIM01, HAS_HASH, MAX_EXPERT_SIZE> \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                                   \
                reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                                            \
                reinterpret_cast<float*>(scales.data_ptr()),                                                           \
                reinterpret_cast<input_dtype*>(input.data_ptr()),                                                      \
                reinterpret_cast<float*>(smooth_scale.data_ptr()),                                                     \
                smooth_scale_map_ptr,                                                                                  \
                smooth_scale_map_hash_ptr,                                                                             \
                rows,                                                                                                  \
                m_repeat,                                                                                              \
                cols,                                                                                                  \
                input_stride,                                                                                          \
                smooth_scale_map_hash_size);                                                                           \
    });


#define MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL_(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE)                             \
    if(transpose_out_dim01)                                                                                                    \
    {                                                                                                                          \
        if(smooth_scale_map_hash_ptr != nullptr)                                                                               \
            MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, true)       \
        else                                                                                                                   \
            MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, true, false)      \
    }                                                                                                                          \
    else                                                                                                                       \
    {                                                                                                                          \
        if(smooth_scale_map_hash_ptr != nullptr)                                                                               \
            MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, true)      \
        else                                                                                                                   \
            MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE, false, false)     \
    }

#define MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_DISPATCH(quant_kernel, DTYPE_O, cols)           \
    if(cols <= 4 * BlockSize)                                                                \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL_(quant_kernel, DTYPE_O, 8, BlockSize /2)      \
    }                                                                                        \
    else if(cols <= 8 * BlockSize)                                                                \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL_(quant_kernel, DTYPE_O, 8, BlockSize)      \
    }                                                                                        \
    else if(cols <= 16 * BlockSize)                                                          \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL_(quant_kernel, DTYPE_O, 16, BlockSize)     \
    }                                                                                        \
    else if(cols <= 16 * BlockSize * 2)                                                      \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_IMPL_(quant_kernel, DTYPE_O, 16, BlockSize * 2) \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        AITER_CHECK(false, "input last dim has exceeded the maximum value ", 32 * BlockSize); \
    }

void moe_smooth_per_token_scaled_quant_v1(
    aiter_tensor_t& out,         // [..., d]
    const aiter_tensor_t& input, // [..., d]
    aiter_tensor_t& scales,
    const aiter_tensor_t& smooth_scale,
    const aiter_tensor_t& smooth_scale_map, // topk_ids
    bool shuffle_scale,
    std::optional<aiter_tensor_t> smooth_scale_map_hash,
    bool transpose_out)
{
    int const cols        = input.size(-1);
    int const rows        = input.numel() / cols;
    int32_t* smooth_scale_map_ptr = reinterpret_cast<int32_t*>(smooth_scale_map.data_ptr());
    int32_t* smooth_scale_map_hash_ptr =
        smooth_scale_map_hash.has_value() ? reinterpret_cast<int32_t*>(smooth_scale_map_hash->data_ptr()) : nullptr;
    int m_repeat = out.numel() / (rows * cols);
    int32_t input_stride = input.stride(-2);
    constexpr int32_t MAX_EXPERT_SIZE = 1024;
    int32_t smooth_scale_map_hash_size =
        smooth_scale_map_hash.has_value() ? smooth_scale_map_hash->numel() : 0;
    AITER_CHECK(out.is_contiguous(), __func__, " out is not contiguous");
    AITER_CHECK(
        smooth_scale_map_hash_size <= MAX_EXPERT_SIZE, __func__, " smooth_scale_map_hash_size is too large, only support <= ", MAX_EXPERT_SIZE);
    const bool transpose_out_dim01 = transpose_out;

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    if(out.dtype() == AITER_DTYPE_fp8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v1, opus::fp8_t, cols);
    }
    else if(out.dtype() == AITER_DTYPE_i8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v1, opus::i8_t, cols);
    }
#if defined(__Float4_e2m1fn_x2)
    else if(out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V1_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v1, opus::fp4_t, cols);
    }
#endif
    else
    {
        AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
    }
}


template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size = 16>
__global__ void moe_smooth_per_token_scaled_quant_kernel_v2(DTYPE_O* __restrict__ out,
                                                            float* __restrict__ scale,
                                                            DTYPE_I* __restrict__ input,
                                                            float* __restrict__ smooth_scale,
                                                            int* __restrict__ sorted_token_ids,
                                                            int* __restrict__ sorted_expert_ids,
                                                            int* __restrict__ num_valid_ids,
                                                            const int32_t num_experts,
                                                            const int32_t num_tokens,
                                                            const int32_t num_blocks,
                                                            const int32_t num_tg,
                                                            const int32_t cols,
                                                            const int32_t topk,
                                                            const int32_t block_m,
                                                            const int32_t block_m_log2split,
                                                            const int32_t input_stride0,
                                                            const int32_t input_stride1,
                                                            const bool shuffle_scale,
                                                            const bool transpose_out_dim01)
{
    int num_valid_ids_value = num_valid_ids[0];
    int block_idx = blockIdx.x;
    const int32_t sub_block_m = block_m >> block_m_log2split;
    for(; block_idx < num_blocks; block_idx += num_tg)
    {
        int sorted_ids_offset = block_idx * sub_block_m;
        if (sorted_ids_offset >= num_valid_ids_value)
        {
            return;
        }
        int lane_idx = threadIdx.x % WARP_SIZE;
        static constexpr int32_t vec_size_i =
            thread_data_size == 0 ? 16 / sizeof(DTYPE_I) : thread_data_size;
        static constexpr int32_t load_chunk_bytes =
            (sizeof(DTYPE_I) * vec_size_i % 16 == 0 ? 16 : (sizeof(DTYPE_I) * vec_size_i % 8 == 0 ? 8 : 4));
        auto buffer_token_ids = opus::make_gmem<int>(sorted_token_ids + sorted_ids_offset, sub_block_m * sizeof(int));
        int token_id_info_list = buffer_token_ids.load(lane_idx)[0];
        int expert_id = sorted_expert_ids[block_idx >> block_m_log2split];
        if (expert_id >= num_experts)
        {
            return;
        }
        using vec_i = opus::vector_t<DTYPE_I, vec_size_i>;
        using vec_f = opus::vector_t<float, vec_size_i>;
        const float inverted_DTYPE_MAX =
            (1. / static_cast<float>(opus::finfo<DTYPE_O>::max()));
        auto buffer_smscale = opus::make_gmem<float>(smooth_scale + expert_id * cols, cols * sizeof(float));
        vec_f smscale = load_vector_nbytes<float, thread_data_size, 16>(buffer_smscale, threadIdx.x * vec_size_i);
        int token_id_list = token_id_info_list & 0xFFFFFF;
        int topk_id_list = token_id_info_list >> 24;
        for(int i = 0; i < sub_block_m; i++)
        { 
            int token_idx = __builtin_amdgcn_readlane(token_id_list, i);
            int topk_id = __builtin_amdgcn_readlane(topk_id_list, i);
            if(token_idx >= num_tokens)
            {
                break;
            }
            int64_t input_offset = (int64_t)token_idx * (int64_t)input_stride0 + (int64_t)(topk_id * input_stride1);
            auto buffer_input = opus::make_gmem<DTYPE_I>(input + input_offset, cols * sizeof(DTYPE_I));
            vec_i vec_input = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes, RT>(buffer_input, threadIdx.x * vec_size_i);
            vec_f vec_input_f;
            float* input_f_ptr = reinterpret_cast<float*>(&vec_input_f);
            for(int i = 0; i < vec_size_i; i++)
            {
                vec_input_f[i] = opus::cast<opus::fp32_t>(vec_input[i]);
            }
            float absMax = aiter::kAmaxFloor;
            #pragma unroll
            for(int j = 0; j < vec_size_i; j++)
            {
                vec_input_f[j] = vec_input_f[j] * smscale[j];
                absMax         = max(absMax, abs(vec_input_f[j]));
            }
            absMax = block_reduce<float, aiter::Max, block_size, true>(absMax, aiter::Max());

            float row_scale = std::is_same_v<DTYPE_O, opus::fp4_t>
                                ? aiter::fp4_f32_to_e8m0_scale(absMax)
                                : absMax * inverted_DTYPE_MAX;
            
            int out_token_idx;
            if (transpose_out_dim01)
            {   
                out_token_idx = topk_id * num_tokens + token_idx;
            }
            else
            {
                out_token_idx = token_idx * topk + topk_id;
            }
            if(threadIdx.x == 0)
            {
                if constexpr(std::is_same_v<DTYPE_O, opus::fp4_t>)
                {
                    auto* tmp        = reinterpret_cast<uint8_t*>(scale);
                    uint8_t exponent = (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0b11111111;
                    tmp[out_token_idx]   = exponent;
                }
                else
                {
                    scale[out_token_idx] = row_scale;
                }
            }
            int64_t out_offset = (int64_t)out_token_idx * (int64_t)cols;    
            scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(out, input_f_ptr, &row_scale, cols, out_offset);
        }
    }
}


#define MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_IMPL(quant_kernel, DTYPE_O, THREAD_DATA, BLOCK_SIZE)  \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "quant_kernel", [&] {                           \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                                      \
        int blocks_per_cu = 8 * 4 / (BLOCK_SIZE / WARP_SIZE);                                             \
        int num_tg = persistent_mode ? num_cu * blocks_per_cu : num_blocks;                               \
        dim3 const grid(num_tg);                                                                          \
        aiter::quant_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA>                                \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                                      \
                reinterpret_cast<DTYPE_O*>(out.data_ptr()),                                               \
                reinterpret_cast<float*>(scales.data_ptr()),                                              \
                reinterpret_cast<input_dtype*>(input.data_ptr()),                                         \
                reinterpret_cast<float*>(smooth_scale.data_ptr()),                                        \
                reinterpret_cast<int*>(sorted_token_ids.data_ptr()),                                      \
                reinterpret_cast<int*>(sorted_expert_ids.data_ptr()),                                     \
                reinterpret_cast<int*>(num_valid_ids.data_ptr()),                                         \
                num_experts,                                                                              \
                num_tokens,                                                                               \
                num_blocks,                                                                               \
                num_tg,                                                                                   \
                cols,                                                                                     \
                topk,                                                                                     \
                block_m,                                                                                  \
                block_m_log2split,                                                                        \
                input_stride0,                                                                            \
                input_stride1,                                                                            \
                shuffle_scale,                                                                            \
                transpose_out);                                                                           \
    });


#define MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_DISPATCH(quant_kernel, DTYPE_O, cols)           \
    if(cols <= 4 * BlockSize)                                                                \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_IMPL(quant_kernel, DTYPE_O, 8, BlockSize /2)      \
    }                                                                                        \
    else if(cols <= 8 * BlockSize)                                                                \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_IMPL(quant_kernel, DTYPE_O, 8, BlockSize)      \
    }                                                                                        \
    else if(cols <= 16 * BlockSize)                                                          \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_IMPL(quant_kernel, DTYPE_O, 16, BlockSize)     \
    }                                                                                        \
    else if(cols <= 16 * BlockSize * 2)                                                      \
    {                                                                                        \
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_IMPL(quant_kernel, DTYPE_O, 16, BlockSize * 2) \
    }                                                                                        \
    else                                                                                     \
    {                                                                                        \
        AITER_CHECK(false, "input last dim has exceeded the maximum value ", 32 * BlockSize); \
    }


void moe_smooth_per_token_scaled_quant_v2(
    aiter_tensor_t& out,         // [..., d]
    const aiter_tensor_t& input, // [..., d]
    aiter_tensor_t& scales,
    const aiter_tensor_t& smooth_scale,
    const aiter_tensor_t& sorted_token_ids,
    const aiter_tensor_t& sorted_expert_ids,
    const aiter_tensor_t& num_valid_ids,
    int block_m,
    bool shuffle_scale,
    bool transpose_out)
{
    AITER_CHECK(out.is_contiguous());
    int cols = input.size(-1);
    int num_tokens = input.size(0);
    int num_experts = smooth_scale.size(0);
    int topk = out.numel() / (num_tokens * cols);
    int input_stride0= input.stride(0);
    int input_stride1= input.dim() == 2 ? 0 : input.stride(1);

    const int num_cu = get_num_cu_func();
    int block_split = 16;
    int block_m_log2split = log2(block_split);
    AITER_CHECK(block_m % block_split == 0, __func__, " block_m is not divisible by block_split");
    int sub_block_m = block_m >> block_m_log2split;
    int num_blocks = sorted_expert_ids.size(0) * block_split;
    const bool persistent_mode = true;

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    if(out.dtype() == AITER_DTYPE_fp8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v2, opus::fp8_t, cols);
    }
    else if(out.dtype() == AITER_DTYPE_i8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v2, opus::i8_t, cols);
    }
#if defined(__Float4_e2m1fn_x2)
    else if(out.dtype() == AITER_DTYPE_fp4x2 || out.dtype() == AITER_DTYPE_u8)
    {
        MOE_SMOOTH_PER_TOKEN_SCALED_QUANT_KERNEL_V2_DISPATCH(
            moe_smooth_per_token_scaled_quant_kernel_v2, opus::fp4_t, cols);
    }
#endif
    else
    {
        AITER_CHECK(false, __func__, " not support output type: ", AiterDtype_to_str(out.dtype()));
    }
}


// Fused dynamic MX (fp4 / fp8) quantization + MoE-sort writeback.
// Template parameter DTYPE_O selects the element format (opus::fp4_t for MXFP4,
// opus::fp8_t for MXFP8); both paths emit the same E8M0 scale byte layout via
// `aiter::mx_scale_shuffle_idx`. The legacy kernel name
// `mxfp4_quant_moe_sort_kernel` was misleading because it implied fp4-only
// — the implementation has always been dtype-templated.
// Zeroes a zero-weight route's output row and its scale. The row must be the
// route's own (one input row per route); see `route_owns_row`.
template <typename DTYPE_O, int thread_data_size>
__device__ void store_zero_mx_quant_moe_sort_row(
    DTYPE_O* __restrict__ out,
    uint8_t* __restrict__ scale,
    const int sorted_row,
    const int32_t scaleN_pad,
    const int32_t scaleN_valid,
    const int scale_k,
    const int num_thread_per_group,
    const bool route_valid,
    const int64_t offset_base,
    const int cols)
{
    if(threadIdx.x % num_thread_per_group == 0 && scale_k < scaleN_valid)
    {
        int addr    = aiter::mx_scale_shuffle_idx(scaleN_pad, sorted_row, scale_k);
        scale[addr] = 0;
    }
    // A sorting sentinel (topk_id == topk) names no route: its token may be a
    // real one under a num_local_tokens count, so offset_base can lie past `out`.
    if(!route_valid)
    {
        return;
    }
    const int64_t row_bytes = std::is_same_v<DTYPE_O, opus::fp4_t> ? cols / 2 : cols;
    uint8_t* out_u8 = reinterpret_cast<uint8_t*>(out);
    const int64_t row_offset = offset_base * row_bytes;
    auto buffer_o = opus::make_gmem<uint8_t>(out_u8 + row_offset, row_bytes);

    static constexpr int32_t zero_vec_bytes = 16;
    opus::vector_t<uint8_t, zero_vec_bytes> zero_vec;
#pragma unroll
    for(int j = 0; j < zero_vec_bytes; j++)
    {
        zero_vec[j] = 0;
    }

    const int32_t num_vecs = (row_bytes + zero_vec_bytes - 1) / zero_vec_bytes;
    for(int32_t vec_idx = threadIdx.x; vec_idx < num_vecs; vec_idx += blockDim.x)
    {
        buffer_o.template store<zero_vec_bytes>(zero_vec, vec_idx * zero_vec_bytes);
    }
}

// MXFP8 convert + store under the contract of the split path (dynamic_per_group_scaled_quant):
// `row_scale` is already capped by mxfp8_cap_scale, and the convert does not clamp, so NaN stays
// NaN and an Inf group's Inf turns into NaN. gfx1250 divides by the scale in hardware.
template <typename DTYPE_I, int vec_size>
__device__ void store_mxfp8_row_chunk(opus::fp8_t* __restrict__ out,
                                      opus::vector_t<DTYPE_I, vec_size> data,
                                      const float row_scale,
                                      const int cols,
                                      const int64_t out_offset)
{
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    static constexpr bool kHwConvertDiv = opus::is_any_of_v<DTYPE_I, opus::bf16_t, opus::fp16_t>;
#else
    static constexpr bool kHwConvertDiv = false;
#endif
    static constexpr bool kScaleMayClip =
        aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::RoundDown ||
        aiter::kDefaultMxScaleRoundMode == aiter::MxScaleRoundMode::Even;
    if constexpr(kScaleMayClip)
    {
        const float hi = kMxFp8Max * row_scale;
        for(int j = 0; j < vec_size; ++j)
        {
            const float v = opus::cast<opus::fp32_t>(data[j]);
            if(v > hi)
#if __clang_major__ < 20
                if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                    data[j] = opus::cast<DTYPE_I>(hi, opus::number<0>{});
                else
#endif
                    data[j] = static_cast<DTYPE_I>(hi);
            if(v < -hi)
#if __clang_major__ < 20
                if constexpr(std::is_same_v<DTYPE_I, opus::bf16_t>)
                    data[j] = opus::cast<DTYPE_I>(-hi, opus::number<0>{});
                else
#endif
                    data[j] = static_cast<DTYPE_I>(-hi);
        }
    }
    opus::vector_t<opus::fp8_t, vec_size> q;
    if constexpr(kHwConvertDiv)
        q = scaled_cast_div<opus::fp8_t>(data, row_scale);
    else
        q = scaled_cast_fp8_noclamp_div(data, row_scale);
    auto buffer_o = opus::make_gmem<opus::fp8_t>(out + out_offset, (cols + 3) / 4 * 4);
    if(threadIdx.x < (cols + vec_size - 1) / vec_size)
        store_vector<opus::fp8_t, opus::fp8_t, vec_size, RT>(buffer_o, q, threadIdx.x * vec_size);
}

template <typename DTYPE_I, typename DTYPE_O, int block_size, int thread_data_size = 16>
__global__ void fused_mx_quant_moe_sort_kernel(
    DTYPE_O* __restrict__ out,
    uint8_t* __restrict__ scale,
    DTYPE_I const* __restrict__ input,
    int32_t const* __restrict__ sorted_ids,
    int32_t const* __restrict__ num_valid_ids,
    float const* __restrict__ sorted_weights,
    const int32_t num_tokens,
    const int32_t cols,
    const int32_t group_size,
    const int32_t tgs_per_block_m,
    const int32_t sub_block_m,
    const int32_t num_blocks,
    const int32_t num_tg,
    const int32_t topk,
    const int32_t input_stride,
    const bool route_owns_row)
{
    int num_thread_per_group = group_size / thread_data_size;
    int num_valid_ids_value  = num_valid_ids[0];
    int block_idx            = blockIdx.x;
    int lane_idx             = threadIdx.x % WARP_SIZE;
    const int scale_k        = threadIdx.x / num_thread_per_group;
    static constexpr int32_t vec_size_i =
        thread_data_size == 0 ? 16 / sizeof(DTYPE_I) : thread_data_size;
    static constexpr int32_t load_chunk_bytes =
        (sizeof(DTYPE_I) * vec_size_i % 16 == 0 ? 16
                                                : (sizeof(DTYPE_I) * vec_size_i % 8 == 0 ? 8 : 4));
    using vec_i = opus::vector_t<DTYPE_I, vec_size_i>;
    using vec_f = opus::vector_t<float, vec_size_i>;
    // Continuous fp32 scale divisor for non-MX dtypes (e.g. int8). MX dtypes
    // (fp4 / fp8) take the e8m0 path via fp_f32_to_e8m0_scale<RoundUp, dtype>
    // below, which returns a pure pow-2 dequant scale directly.
    const float inverted_DTYPE_MAX =
        1.0f / static_cast<float>(opus::finfo<DTYPE_O>::max());

    const int32_t scaleN_valid = (cols + group_size - 1) / group_size;
    const int32_t scaleN_pad   = ((scaleN_valid + 7) / 8) * 8;

    for(; block_idx < num_blocks; block_idx += num_tg)
    {
        int sub_idx         = block_idx % tgs_per_block_m;
        int block_m_start   = (block_idx - sub_idx) * sub_block_m;
        int sorted_ids_base = block_m_start + sub_idx;
        if(sorted_ids_base >= num_valid_ids_value)
        {
            return;
        }
        int token_id_info_list;
        if (lane_idx < sub_block_m)
        {
            int strided_idx = sorted_ids_base + lane_idx * tgs_per_block_m;
            token_id_info_list = (strided_idx < num_valid_ids_value)
                ? sorted_ids[strided_idx]
                : num_tokens;
        }
        int token_id_list = token_id_info_list & 0xFFFFFF;
        int topk_id_list  = token_id_info_list >> 24;
        for(int i = 0; i < sub_block_m; i++)
        {
            int token_idx = __builtin_amdgcn_readlane(token_id_list, i);
            int topk_id   = __builtin_amdgcn_readlane(topk_id_list, i);
            if(token_idx >= num_tokens)
            {
                break;
            }

            int64_t offset_base = topk == 1 ? (int64_t)(token_idx) : (int64_t)(token_idx * topk + topk_id);
            const int sorted_row = sorted_ids_base + i * tgs_per_block_m;
            const bool route_valid = topk == 1 || topk_id < topk;
            // A shared row (one per token, quantized by each of its routes) only
            // ever receives the token's own bytes, so its writers agree; zeroing
            // it for one zero-weight route would race the token's other routes.
            if(!route_valid || (route_owns_row && sorted_weights != nullptr &&
                                sorted_weights[sorted_row] == 0.0f))
            {
                store_zero_mx_quant_moe_sort_row<DTYPE_O, thread_data_size>(
                    out,
                    scale,
                    sorted_row,
                    scaleN_pad,
                    scaleN_valid,
                    scale_k,
                    num_thread_per_group,
                    route_valid,
                    offset_base,
                    cols);
                continue;
            }
            auto buffer_input =
                opus::make_gmem<DTYPE_I>(input + offset_base * input_stride, cols * sizeof(DTYPE_I));
            vec_i vec_input = load_vector_nbytes<DTYPE_I, vec_size_i, load_chunk_bytes, RT>(
                buffer_input, threadIdx.x * vec_size_i);
            vec_f vec_input_f;
            float* input_f_ptr = reinterpret_cast<float*>(&vec_input_f);
            float absMax       = aiter::kAmaxFloor;
            #pragma unroll
            for(int j = 0; j < vec_size_i; j++)
            {
                vec_input_f[j] = opus::cast<opus::fp32_t>(vec_input[j]);
                absMax         = max(absMax, mx_amax_abs<DTYPE_I>(vec_input_f[j]));
            }
            absMax = multithread_reduce(absMax, aiter::Max(), num_thread_per_group);

            // MXFP4 / MXFP8 use the project-wide default round mode
            // (kDefaultMxScaleRoundMode, currently NV ROUND_UP =
            // ceil_pow2(amax / max_pos)). The helper returns the dequant
            // scale as a pow-2 fp32, so the ``(>> 23) & 0xFF`` extraction
            // below yields the stored e8m0 byte directly. Other dtypes fall
            // back to a continuous fp32 scale.
            float row_scale;
            if constexpr (std::is_same_v<DTYPE_O, opus::fp4_t>)
            {
                row_scale = aiter::fp4_f32_to_e8m0_scale(absMax);
            }
            else if constexpr (std::is_same_v<DTYPE_O, opus::fp8_t>)
            {
                row_scale = mxfp8_cap_scale(
                    aiter::fp_f32_to_e8m0_scale<aiter::kDefaultMxScaleRoundMode, aiter::kHwFp8MxDtype>(
                        absMax));
            }
            else
            {
                row_scale = absMax * inverted_DTYPE_MAX;
            }

            if(threadIdx.x % num_thread_per_group == 0 && scale_k < scaleN_valid)
            {
                uint8_t bs_e8m0 = (__builtin_bit_cast(uint32_t, row_scale) >> 23) & 0xFF;
                int addr        = aiter::mx_scale_shuffle_idx(scaleN_pad, sorted_row, scale_k);
                scale[addr]     = bs_e8m0;
            }

            if(topk_id < topk || topk == 1)
            {
                if constexpr(std::is_same_v<DTYPE_O, opus::fp8_t>)
                    store_mxfp8_row_chunk<DTYPE_I, vec_size_i>(
                        out, vec_input, row_scale, cols, offset_base * cols);
                else
                    scaled_quant_vgpr_impl<float, DTYPE_O, thread_data_size>(
                        out, input_f_ptr, &row_scale, cols, offset_base * cols);
            }
        }
    }
}


#define FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, THREAD_DATA, BLOCK_SIZE)                       \
    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(input.dtype(), "fused_mx_quant_moe_sort_kernel", [&] {  \
        using input_dtype = typename aiter::hip2opus<scalar_t>::type;                               \
        AITER_CHECK(group_size % THREAD_DATA == 0, __func__, " group_size is not divisible by THREAD_DATA"); \
        int blocks_per_cu = 8 * 4 / (BLOCK_SIZE / WARP_SIZE);                                       \
        int num_tg = persistent_mode ? num_cu * blocks_per_cu : num_blocks;                         \
        dim3 const grid(num_tg);                                                                    \
        fused_mx_quant_moe_sort_kernel<input_dtype, DTYPE_O, BLOCK_SIZE, THREAD_DATA>               \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                           \
                reinterpret_cast<DTYPE_O*>(output.data_ptr()),                                  \
                reinterpret_cast<uint8_t*>(scale.data_ptr()),                                   \
                reinterpret_cast<input_dtype const*>(input.data_ptr()),                         \
                reinterpret_cast<int32_t*>(sorted_ids.data_ptr()),                              \
                reinterpret_cast<int32_t*>(num_valid_ids.data_ptr()),                           \
                sorted_weights_ptr,                                                            \
                token_num,                                                                      \
                cols,                                                                           \
                group_size,                                                                     \
                tgs_per_block_m,                                                                \
                sub_block_m,                                                                     \
                num_blocks,                                                                     \
                num_tg,                                                                         \
                topk,                                                                           \
                input_stride,                                                                   \
                route_owns_row);                                                                \
    });


#define FUSED_MX_QUANT_MOE_SORT_KERNEL_DISPATCH(DTYPE_O, cols_)                                \
    if(cols_ <= 2 * BlockSize)                                                                 \
    {                                                                                          \
        FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, 8, BlockSize / 4)                         \
    }                                                                                          \
    else if(cols_ <= 4 * BlockSize)                                                            \
    {                                                                                          \
        FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, 8, BlockSize / 2)                         \
    }                                                                                          \
    else if(cols_ <= 8 * BlockSize)                                                            \
    {                                                                                          \
        FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, 8, BlockSize)                             \
    }                                                                                          \
    else if(cols_ <= 16 * BlockSize)                                                           \
    {                                                                                          \
        FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, 16, BlockSize)                            \
    }                                                                                          \
    else if(cols_ <= 16 * BlockSize * 2)                                                       \
    {                                                                                          \
        FUSED_MX_QUANT_MOE_SORT_KERNEL_IMPL(DTYPE_O, 32, BlockSize)                            \
    }                                                                                          \
    else                                                                                       \
    {                                                                                          \
        AITER_CHECK(false, "input last dim has exceeded the maximum value ", 32 * BlockSize);  \
    }

static void fused_dynamic_mx_quant_moe_sort_hip_impl(aiter_tensor_t& output,
                                                     aiter_tensor_t& scale,
                                                     const aiter_tensor_t& input,
                                                     const aiter_tensor_t& sorted_ids,
                                                     const aiter_tensor_t& num_valid_ids,
                                                     int token_num,
                                                     int block_m,
                                                     int64_t total_routes,
                                                     int group_size,
                                                     std::optional<aiter_tensor_t> sorted_weights,
                                                     int64_t padded_rows_upper_bound)
{
    AITER_CHECK(total_routes >= 0, __func__, " total_routes must be non-negative");
    int cols = input.size(-1);
    int topk = input.numel() / (cols * token_num);
    // One input row per route (stage 2's topk-replicated rows, or top-1
    // routing) versus one per token shared by its routes (stage 1).
    const bool route_owns_row = static_cast<int64_t>(topk) * token_num == total_routes;
    int num_experts = (sorted_ids.size(0) + topk - topk * token_num) / block_m;
    if(sorted_weights.has_value())
    {
        AITER_CHECK(sorted_weights->dtype() == AITER_DTYPE_fp32,
                    __func__,
                    " sorted_weights must be fp32 when provided");
        AITER_CHECK(sorted_weights->numel() >= sorted_ids.size(0),
                    __func__,
                    " sorted_weights must have at least sorted_ids.size(0) elements");
    }
    float const* sorted_weights_ptr =
        sorted_weights.has_value() ? reinterpret_cast<float const*>(sorted_weights->data_ptr()) : nullptr;

    const int num_cu = get_num_cu_func();
    int sub_block_m = (token_num * topk) > (num_cu * 8) || num_experts < 64 ? 2 : 4;
    AITER_CHECK(block_m % sub_block_m == 0, __func__, " block_m is not divisible by sub_block_m");
    int tgs_per_block_m = block_m / sub_block_m;
    const int64_t old_extent = sorted_ids.size(0);
    int64_t effective_extent = old_extent;
    if(padded_rows_upper_bound >= 0)
    {
        // An over-conservative host-side expert bound must never enlarge the
        // old launch. This also preserves the legacy extent if the calculated
        // upper bound is greater than the sorted_ids allocation.
        effective_extent =
            padded_rows_upper_bound < old_extent ? padded_rows_upper_bound : old_extent;
    }
    int num_blocks = (effective_extent + sub_block_m - 1) / sub_block_m;
    if(num_blocks == 0 && old_extent > 0)
    {
        // HIP does not accept a zero-sized grid. One workgroup is enough to
        // read num_valid_ids==0 and return; it is no larger than the legacy
        // launch, which also contains at least one workgroup.
        num_blocks = 1;
    }
    const bool persistent_mode = false;
    const int input_stride     = input.stride(-2);

    HipDeviceGuard device_guard(input.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    if(output.dtype() == AITER_DTYPE_fp8)
    {
        FUSED_MX_QUANT_MOE_SORT_KERNEL_DISPATCH(opus::fp8_t, cols);
    }
#if defined(__Float4_e2m1fn_x2)
    else if(output.dtype() == AITER_DTYPE_fp4x2 || output.dtype() == AITER_DTYPE_u8)
    {
        FUSED_MX_QUANT_MOE_SORT_KERNEL_DISPATCH(opus::fp4_t, cols);
    }
#endif
    else
    {
        AITER_CHECK(false, __func__, ": not support output type: ", AiterDtype_to_str(output.dtype()));
    }
}

void fused_dynamic_mx_quant_moe_sort_hip(aiter_tensor_t& output,
                                         aiter_tensor_t& scale,
                                         const aiter_tensor_t& input,
                                         const aiter_tensor_t& sorted_ids,
                                         const aiter_tensor_t& num_valid_ids,
                                         int token_num,
                                         int block_m,
                                         int64_t total_routes,
                                         int group_size,
                                         std::optional<aiter_tensor_t> sorted_weights)
{
    fused_dynamic_mx_quant_moe_sort_hip_impl(output,
                                             scale,
                                             input,
                                             sorted_ids,
                                             num_valid_ids,
                                             token_num,
                                             block_m,
                                             total_routes,
                                             group_size,
                                             sorted_weights,
                                             -1);
}

void fused_dynamic_mx_quant_moe_sort_hip_bounded(aiter_tensor_t& output,
                                                 aiter_tensor_t& scale,
                                                 const aiter_tensor_t& input,
                                                 const aiter_tensor_t& sorted_ids,
                                                 const aiter_tensor_t& num_valid_ids,
                                                 int token_num,
                                                 int block_m,
                                                 int64_t total_routes,
                                                 int64_t num_experts_upper_bound,
                                                 int group_size,
                                                 std::optional<aiter_tensor_t> sorted_weights)
{
    // A non-positive bound clamps the launch extent to 0, silently skipping
    // every row, so reject it instead of under-launching.
    AITER_CHECK(num_experts_upper_bound > 0, __func__, " num_experts_upper_bound must be positive");
    const int64_t padded_rows_upper_bound =
        moe_quant_padded_rows_upper_bound(total_routes, num_experts_upper_bound, block_m);
    fused_dynamic_mx_quant_moe_sort_hip_impl(output,
                                             scale,
                                             input,
                                             sorted_ids,
                                             num_valid_ids,
                                             token_num,
                                             block_m,
                                             total_routes,
                                             group_size,
                                             sorted_weights,
                                             padded_rows_upper_bound);
}

// Perf gate threshold for the coalesced LDS-staged store path in
// mxfp4_moe_sort_kernel (see below). The LDS staging + double __syncthreads
// cost scales with the LDS footprint per row (scaleN_pad bytes) times the
// number of grid tiles (num_blocks). On MI355X/gfx950 uncoalesced byte stores
// are already cheap. The bound was fitted on 224-byte rows (dim 7168) only:
// there the coalesced path wins at small/mid (scaleN_pad x num_blocks) and
// loses once that product is large (the only regressor is dim=7168 @ M=16384:
// 224*4352=974,848; the largest winner is dim=7168 @ M=8192:
// 224*2304=516,096). The threshold sits between them with ~35% margin. Other
// widths need not follow it: 112-byte rows win on gfx950 at products of
// 1.3M-1.7M, see MXFP4_MOE_SORT_COALESCE_COLS. This is a PURE PERFORMANCE
// knob: the coalesced path's output is identical in every byte the scatter
// path writes, so the value only affects speed, never correctness.
constexpr long MXFP4_MOE_SORT_COALESCED_LDS_WORK_MAX = 700000;

// On gfx950, rows of exactly this many scale bytes (scaleN_pad) take the
// coalesced path whatever the grid: Kimi-K3.1's prefill MoE (dim 3584 -> 112
// bytes, 896 experts, top-16, M = 16384) has a product of 1.3M (block_m 128)
// to 1.7M (block_m 256), and on MI355X the per-byte scatter takes 51.4 / 52.5
// us (block_m 128 / 256) against 32.1 / 34.1 us coalesced. Only that width and
// arch were timed; the rest keep the product gate above.
constexpr int MXFP4_MOE_SORT_COALESCE_COLS = 112;

// Bytes per buffer load of a mxfp4_moe_sort_kernel thread's scale bytes.
__host__ __device__ constexpr int mxfp4_moe_sort_load_bytes(int vec_size)
{
    return vec_size % 16 == 0 ? 16 : (vec_size % 8 == 0 ? 8 : (vec_size % 4 == 0 ? 4 : 2));
}

template <int block_size,
          int num_rows,
          int thread_data_size = 16,
          int group_size       = 32,
          bool byte_tail       = false>
__global__ void mxfp4_moe_sort_kernel(
    uint8_t* __restrict__ out_scale,
    uint8_t* __restrict__ scale,
    int32_t const* __restrict__ sorted_ids,
    int32_t const* __restrict__ num_valid_ids,
    const int32_t num_tokens,
    const int32_t cols,
    const int32_t num_blocks,
    const int32_t num_tg,
    const int32_t topk)
{
    constexpr int threads_per_row = block_size / num_rows;
    int num_valid_ids_value  = num_valid_ids[0];
    int block_idx            = blockIdx.x;
    int row_i                = threadIdx.x / threads_per_row;
    int scale_k              = threadIdx.x % threads_per_row * thread_data_size;
    const int scale_per_row = (cols + group_size - 1) / group_size;
    static constexpr int32_t vec_size_i = thread_data_size;
    static constexpr int32_t load_chunk_bytes = mxfp4_moe_sort_load_bytes(vec_size_i);
    using vec_i = opus::vector_t<uint8_t, vec_size_i>;
    const int32_t scaleN_valid = (cols + group_size - 1) / group_size;
    const int32_t scaleN_pad   = ((scaleN_valid + 7) / 8) * 8;
    const int32_t scale_bytes = scale_per_row * num_tokens * topk * sizeof(uint8_t);
    auto buffer_scale = opus::make_gmem<uint8_t>(scale, scale_bytes);
    // When the last row's final load crosses the end of the scales (byte_tail),
    // the buffer range check reads some of its in-range bytes as 0: the dword
    // holding them on gfx9 (#7646), the whole load if the check is per access.
    // That one load goes byte by byte.
    auto load_scales = [&](int32_t offset) {
        if constexpr(byte_tail)
        {
            if(offset + vec_size_i > scale_bytes)
                return load_vector_nbytes<uint8_t, vec_size_i, 1, RT>(buffer_scale, offset);
        }
        return load_vector_nbytes<uint8_t, vec_size_i, load_chunk_bytes, RT>(buffer_scale,
                                                                             offset);
    };

    // Optimized store path: when one threadblock maps to exactly one 32-row
    // swizzle tile (num_rows == 32), we stage this block's scale bytes into
    // LDS in natural [row][col] order, then emit the swizzled out_scale layout
    // with fully-coalesced 4-byte (dword) stores instead of 32 strided 1-byte
    // scatters. The swizzle address for a fixed 32-row tile decomposes so that
    // each contiguous 256-byte region == (one tile) x (8 columns), and one
    // aligned dword at offset (y_blk*256 + c*64 + xl_lo*4) packs exactly:
    //   byte0 = data[xl_lo   ][col_a]   byte1 = data[xl_lo+16][col_a]
    //   byte2 = data[xl_lo   ][col_a+4] byte3 = data[xl_lo+16][col_a+4]
    // with col_a = y_blk*8 + c. So 64 consecutive dwords fill a 256B block.
    //
    // The coalesced path is gated by a pure perf heuristic computed here from
    // values already in scope (scaleN_pad = LDS footprint per row, num_blocks =
    // grid tiles); see MXFP4_MOE_SORT_COALESCED_LDS_WORK_MAX above. On gfx950,
    // rows of MXFP4_MOE_SORT_COALESCE_COLS bytes skip the product and always
    // take the coalesced path. When the gate is off we fall through to the
    // original per-byte scatter path below. The coalesced output is identical
    // in every byte the scatter writes; the gate only selects the faster one.
    // The (long) casts avoid int32 overflow of the product.
    if constexpr (num_rows == 32)
    {
      if(
#if defined(__gfx950__)
         scaleN_pad == MXFP4_MOE_SORT_COALESCE_COLS ||
#endif
         ((long)scaleN_pad * (long)num_blocks) <= MXFP4_MOE_SORT_COALESCED_LDS_WORK_MAX)
      {
        // LDS holds 32 rows x scaleN_pad bytes (upper bound is compile-time:
        // threads_per_row * thread_data_size columns). Zero-staged so invalid
        // rows and padding columns store 0 (byte-exact with the reference,
        // whose buffer is zero-initialised).
        //
        // The LDS row stride is PADDED (LDS_STRIDE = lds_cols + LDS_PAD), kept
        // separate from the output stride scaleN_pad. Without padding, a
        // scaleN_pad that is a multiple of 32 dwords (e.g. dim=4096 ->
        // scaleN_pad=128 = 32 LDS banks) makes all 32 rows of a tile alias onto
        // the same LDS bank, causing a ~32-way bank conflict in the packed
        // read-out (s_scale[xl_lo*..] and s_scale[(xl_lo+16)*..]). Padding the
        // stride by 4 bytes (one dword) breaks that aliasing while preserving
        // dword alignment of the staged reads. This is invisible to the output:
        // out_scale addressing still uses scaleN_pad, so the result is
        // byte-identical; only the in-LDS layout changes.
        constexpr int lds_cols   = threads_per_row * thread_data_size;
        constexpr int LDS_PAD    = 4;
        constexpr int LDS_STRIDE = lds_cols + LDS_PAD;
        __shared__ uint8_t s_scale[num_rows * LDS_STRIDE];

        for(; block_idx < num_blocks; block_idx += num_tg)
        {
            // Skip tiles whose 32 rows are entirely in the padding region
            // (all rows >= num_valid_ids -> all invalid). The scatter writes no
            // byte of such tiles either (its per-row guard), so skipping them
            // keeps the output identical in every byte the scatter writes. This
            // avoids streaming zeros to the large E*block_m padding region.
            // block_idx is uniform across the block, so no __syncthreads hazard.
            if(block_idx * num_rows >= num_valid_ids_value)
            {
                continue;
            }
            int sorted_row = block_idx * num_rows + row_i;
            int token_id_info = num_tokens;
            if (sorted_row < num_valid_ids_value)
            {
                token_id_info = sorted_ids[sorted_row];
            }
            int token_idx = token_id_info & 0xFFFFFF;
            int topk_id   = token_id_info >> 24;
            bool valid = (token_idx < num_tokens && (topk == 1 || topk_id < topk));

            vec_i vec_scale;
            if(valid)
            {
                int64_t scale_offset;
                if (topk == 1)
                {
                    scale_offset = (int64_t)(token_idx) * scale_per_row;
                }
                else
                {
                    scale_offset = (int64_t)(token_idx * topk + topk_id) * scale_per_row;
                }
                vec_scale = load_scales(scale_offset + scale_k);
            }

            __syncthreads();
            for(int j = 0; j < vec_size_i; j++)
            {
                int col = scale_k + j;
                if(col < scaleN_pad)
                {
                    s_scale[row_i * LDS_STRIDE + col] =
                        (valid && col < scaleN_valid) ? vec_scale[j] : (uint8_t)0;
                }
            }
            __syncthreads();

            const int ngroups   = scaleN_pad / 8;
            const int total_dw  = ngroups * 64;
            const int64_t tile_base = (int64_t)block_idx * scaleN_pad * 32;
            for(int d = threadIdx.x; d < total_dw; d += block_size)
            {
                int y_blk  = d >> 6;
                int t      = d & 63;
                int xl_lo  = t & 15;
                int c      = t >> 4;
                int col_a  = y_blk * 8 + c;
                int col_b  = col_a + 4;
                uint32_t b0 = s_scale[xl_lo * LDS_STRIDE + col_a];
                uint32_t b1 = s_scale[(xl_lo + 16) * LDS_STRIDE + col_a];
                uint32_t b2 = s_scale[xl_lo * LDS_STRIDE + col_b];
                uint32_t b3 = s_scale[(xl_lo + 16) * LDS_STRIDE + col_b];
                uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                int64_t addr = tile_base + (int64_t)y_blk * 256 + (int64_t)c * 64 + xl_lo * 4;
                *reinterpret_cast<uint32_t*>(out_scale + addr) = packed;
            }
        }
        return;
      }
    }

    for(; block_idx < num_blocks; block_idx += num_tg)
    {
        int sorted_row = block_idx * num_rows + row_i;
        int token_id_info = num_tokens;
        if (sorted_row < num_valid_ids_value)
        {
            token_id_info = sorted_ids[sorted_row];
        }
        int token_idx = token_id_info & 0xFFFFFF;
        int topk_id   = token_id_info >> 24;
        if(token_idx < num_tokens && (topk == 1 || topk_id < topk))
        {
            int64_t scale_offset;
            if (topk == 1)
            {
                scale_offset = (int64_t)(token_idx) * scale_per_row;
            }
            else
            {
                scale_offset = (int64_t)(token_idx * topk + topk_id) * scale_per_row;
            }
            vec_i vec_scale = load_scales(scale_offset + scale_k);

            for(int j = 0; j < vec_size_i; j++)
            {
                if((scale_k + j) < scaleN_valid)
                {
                    int addr = aiter::mx_scale_shuffle_idx(scaleN_pad, sorted_row, scale_k + j);
                    out_scale[addr] = vec_scale[j];
                }
            }
        }
    }
}


#define MXFP4_MOE_SORT_KERNEL_IMPL(MAX_COL, THREAD_DATA, BLOCK_SIZE)                    \
    constexpr int GROUP_SIZE = 32;                                                      \
    constexpr int NUM_ROWS = BLOCK_SIZE / (MAX_COL /(GROUP_SIZE * THREAD_DATA));        \
    AITER_CHECK(BLOCK_SIZE % (MAX_COL /(GROUP_SIZE * THREAD_DATA)) == 0);               \
    int num_blocks = (sorted_ids.size(0) + NUM_ROWS - 1) / NUM_ROWS;                    \
    int blocks_per_cu = 8 * 4 / (BLOCK_SIZE / WARP_SIZE);                               \
    int num_tg = persistent_mode ? num_cu * blocks_per_cu : num_blocks;                 \
    dim3 const grid(num_tg);                                                            \
    /* The coalesced-store perf gate is computed inside the kernel from        */       \
    /* num_blocks + scaleN_pad (no extra launch arg / signature change).       */       \
    auto launch_sort = [&](auto byte_tail) {                                            \
        mxfp4_moe_sort_kernel<BLOCK_SIZE, NUM_ROWS, THREAD_DATA, GROUP_SIZE,            \
                              decltype(byte_tail)::value>                               \
            <<<grid, dim3(BLOCK_SIZE), 0, stream>>>(                                    \
                reinterpret_cast<uint8_t*>(out_scale.data_ptr()),                       \
                reinterpret_cast<uint8_t*>(scale.data_ptr()),                           \
                reinterpret_cast<int32_t*>(sorted_ids.data_ptr()),                      \
                reinterpret_cast<int32_t*>(num_valid_ids.data_ptr()),                   \
                token_num, cols, num_blocks, num_tg, topk);                             \
    };                                                                                  \
    /* Only rows whose last load crosses the row end need the byte tail.      */       \
    if(((cols + GROUP_SIZE - 1) / GROUP_SIZE) % mxfp4_moe_sort_load_bytes(THREAD_DATA)) \
        launch_sort(std::true_type{});                                                  \
    else                                                                                \
        launch_sort(std::false_type{});


#define MXFP4_MOE_SORT_KERNEL_DISPATCH(cols_)                                                  \
    if(cols_ <= 256)                                                                           \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(256, 4, 256)                                                \
    }                                                                                          \
    else if(cols_ <= 512)                                                                      \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(512, 4, 256)                                                \
    }                                                                                          \
    else if(cols_ <= 1024)                                                                     \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(1024, 4, 256)                                               \
    }                                                                                          \
    else if(cols_ <= 2048)                                                                     \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(2048, 8, 256)                                               \
    }                                                                                          \
    else if(cols_ <= 4096)                                                                     \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(4096, 16, 256)                                              \
    }                                                                                          \
    else if(cols_ <= 6144)                                                                     \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(6144, 24, 256)                                              \
    }                                                                                          \
    else if(cols_ <= 8192)                                                                     \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(8192, 32, 256)                                              \
    }                                                                                          \
    else if(cols_ <= 16384)                                                                    \
    {                                                                                          \
        MXFP4_MOE_SORT_KERNEL_IMPL(16384, 32, 256)                                             \
    }                                                                                          \
    else                                                                                       \
    {                                                                                          \
        AITER_CHECK(false, "input last dim has exceeded the maximum value ", 16384);            \
    }

void mxfp4_moe_sort_hip(
    aiter_tensor_t& out_scale,
    const aiter_tensor_t& scale,
    const aiter_tensor_t& sorted_ids,
    const aiter_tensor_t& num_valid_ids,
    int token_num,
    int cols
)
{
    const int num_cu = get_num_cu_func();
    const bool persistent_mode = false;
    int topk = scale.numel() / ((cols + 31) / 32 * token_num);

    HipDeviceGuard device_guard(scale.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    MXFP4_MOE_SORT_KERNEL_DISPATCH(cols);
}

} // namespace aiter
