// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// One wave per two wo_a rows. Lane l holds the same eight 16-byte vectors of its group's input and
// of each row: seven of the 448 vectors without RoPE, and in the last slot rotary vector l % 8 of
// head l / 8, so the inverse RoPE runs once on every lane instead of in divergent branches. All
// input and weight loads are issued before any math.

#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "inverse_rope_group_gemv_gfx942.h"

#include <cstdint>

namespace aiter {
namespace {

constexpr int kGroups      = 2;
constexpr int kRank        = 1024;
constexpr int kWidth       = 4096;
constexpr int kRowsPerWave = 2;
constexpr int kVectors     = kWidth / (64 * 8);
static_assert(kVectors == 8 && kRank % kRowsPerWave == 0);

#if defined(__gfx942__)
using Pair = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint16_t round_bf16(float value)
{
    const uint32_t bits = __float_as_uint(value);
    if((bits & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ Pair unpack(uint32_t word)
{
    return Pair{__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u)};
}

// e' = e * c + o * s, o' = o * c - e * s, each one fp32 FMA, rounded to bf16.
__device__ __forceinline__ Pair inverse_pair(Pair input, float cosine, float sine)
{
    const float even = fmaf(input.x, cosine, input.y * sine);
    const float odd  = fmaf(input.y, cosine, -input.x * sine);
    return Pair{__uint_as_float(uint32_t(round_bf16(even)) << 16),
                __uint_as_float(uint32_t(round_bf16(odd)) << 16)};
}

template <int Control, int Mask = 0xf, bool Bound = true>
__device__ __forceinline__ float exchange(float value)
{
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, __float_as_int(value), Control, Mask, 0xf, Bound));
}

__device__ __forceinline__ float reduce_wave(float value)
{
    value += exchange<0xb1>(value);
    value += exchange<0x4e>(value);
    value += exchange<0x124>(value);
    value += exchange<0x128>(value);
    value += exchange<0x142, 0xa, false>(value);
    value += exchange<0x143, 0xc, false>(value);
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(value), 63));
}

__device__ __forceinline__ int vector_index(int slot, int lane)
{
    if(slot == kVectors - 1)
        return (lane / 8) * 64 + 56 + lane % 8;
    const int plain = slot * 64 + lane;
    return (plain / 56) * 64 + plain % 56;
}

__device__ __forceinline__ void load_table(const uint32_t* table, int lane, float (&values)[4])
{
    uint32_t first = 0, second = 0;
#pragma unroll
    for(int part = 0; part < 8; ++part)
    {
        const uint32_t lower = table[part * 2];
        const uint32_t upper = table[part * 2 + 1];
        if(lane % 8 == part)
        {
            first  = lower;
            second = upper;
        }
    }
    const Pair lower = unpack(first), upper = unpack(second);
    values[0] = lower.x;
    values[1] = lower.y;
    values[2] = upper.x;
    values[3] = upper.y;
}
#endif

__global__ __launch_bounds__(64) void inverse_rope_group_gemv_kernel(
    uint16_t* __restrict__ out,
    const uint4* __restrict__ o,
    const uint4* __restrict__ weight,
    const uint16_t* __restrict__ cos_cache,
    const uint16_t* __restrict__ sin_cache,
    const void* __restrict__ positions,
    int64_t table_rows,
    int64_t table_stride,
    bool wide_position)
{
#if defined(__gfx942__)
    const int lane         = threadIdx.x;
    const int row          = blockIdx.x * kRowsPerWave;
    const int group        = row / kRank;
    const int64_t position = wide_position ? *static_cast<const int64_t*>(positions)
                                           : *static_cast<const int32_t*>(positions);
    if(position < 0 || position >= table_rows)
    {
        if(lane < kRowsPerWave)
            out[row + lane] = 0;
        return;
    }

    uint4 inputs[kVectors], blocks[kRowsPerWave][kVectors];
#pragma unroll
    for(int slot = 0; slot < kVectors; ++slot)
        inputs[slot] = o[group * (kWidth / 8) + vector_index(slot, lane)];
#pragma unroll
    for(int item = 0; item < kRowsPerWave; ++item)
#pragma unroll
        for(int slot = 0; slot < kVectors; ++slot)
            blocks[item][slot] = weight[(row + item) * (kWidth / 8) + vector_index(slot, lane)];
    __builtin_amdgcn_sched_barrier(0);

    float cosine[4], sine[4];
    load_table(
        reinterpret_cast<const uint32_t*>(cos_cache + position * table_stride), lane, cosine);
    load_table(reinterpret_cast<const uint32_t*>(sin_cache + position * table_stride), lane, sine);
    Pair activations[kVectors][4];
#pragma unroll
    for(int slot = 0; slot < kVectors; ++slot)
    {
        const uint4 block      = inputs[slot];
        const uint32_t words[] = {block.x, block.y, block.z, block.w};
#pragma unroll
        for(int pair = 0; pair < 4; ++pair)
        {
            const Pair value = unpack(words[pair]);
            activations[slot][pair] =
                slot == kVectors - 1 ? inverse_pair(value, cosine[pair], sine[pair]) : value;
        }
    }
    float mine = 0.f;
#pragma unroll
    for(int item = 0; item < kRowsPerWave; ++item)
    {
        Pair sums[4] = {};
#pragma unroll
        for(int slot = 0; slot < kVectors; ++slot)
        {
            const uint4 block      = blocks[item][slot];
            const uint32_t words[] = {block.x, block.y, block.z, block.w};
#pragma unroll
            for(int pair = 0; pair < 4; ++pair)
                sums[pair] = __builtin_elementwise_fma(
                    activations[slot][pair], unpack(words[pair]), sums[pair]);
        }
        const float total = ((sums[0].x + sums[0].y) + (sums[1].x + sums[1].y)) +
                            ((sums[2].x + sums[2].y) + (sums[3].x + sums[3].y));
        const float reduced = reduce_wave(total);
        if(lane == item)
            mine = reduced;
    }
    if(lane < kRowsPerWave)
        out[row + lane] = round_bf16(mine);
#else
    __builtin_trap();
#endif
}

bool is_table(const aiter_tensor_t& table)
{
    return table.dim() == 2 && table.size(0) > 0 && table.size(1) == 32 &&
           table.dtype() == AITER_DTYPE_bf16 && table.stride(1) == 1 && table.stride(0) >= 32 &&
           table.stride(0) % 2 == 0 && reinterpret_cast<uintptr_t>(table.data_ptr()) % 4 == 0;
}

bool contiguous_bf16(const aiter_tensor_t& tensor)
{
    return tensor.dtype() == AITER_DTYPE_bf16 && tensor.is_contiguous() &&
           reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

} // namespace

void inverse_rope_group_gemv_gfx942(aiter_tensor_t& out,
                                    const aiter_tensor_t& o,
                                    const aiter_tensor_t& weight,
                                    const aiter_tensor_t& cos_cache,
                                    const aiter_tensor_t& sin_cache,
                                    const aiter_tensor_t& positions)
{
    AITER_CHECK(o.is_gpu() && out.device_id == o.device_id && weight.device_id == o.device_id &&
                    cos_cache.device_id == o.device_id && sin_cache.device_id == o.device_id &&
                    positions.device_id == o.device_id,
                __func__,
                " all tensors must be on one GPU");
    AITER_CHECK(contiguous_bf16(o) && o.dim() == 3 && o.size(0) == 1 && o.size(1) == 16 &&
                    o.size(2) == 512,
                __func__,
                " o must be a 16-byte aligned contiguous bf16 [1, 16, 512]");
    AITER_CHECK(contiguous_bf16(weight) && weight.dim() == 3 && weight.size(0) == kGroups &&
                    weight.size(1) == kRank && weight.size(2) == kWidth,
                __func__,
                " weight must be a 16-byte aligned contiguous bf16 [2, 1024, 4096]");
    AITER_CHECK(contiguous_bf16(out) && out.dim() == 3 && out.size(0) == 1 &&
                    out.size(1) == kGroups && out.size(2) == kRank,
                __func__,
                " out must be a 16-byte aligned contiguous bf16 [1, 2, 1024]");
    AITER_CHECK(is_table(cos_cache) && is_table(sin_cache) &&
                    cos_cache.size(0) == sin_cache.size(0) &&
                    cos_cache.stride(0) == sin_cache.stride(0),
                __func__,
                " cos_cache / sin_cache must be matching 4-byte aligned bf16 [positions, 32] "
                "with an even row stride");
    AITER_CHECK(positions.dim() == 1 && positions.numel() == 1 &&
                    (positions.dtype() == AITER_DTYPE_i32 || positions.dtype() == AITER_DTYPE_i64),
                __func__,
                " positions must hold one int32 or int64 position");
    HipDeviceGuard guard(o.device_id);
    AITER_CHECK(get_device_gfx() == "gfx942", __func__, " runs on gfx942 only");
    inverse_rope_group_gemv_kernel<<<kGroups * kRank / kRowsPerWave,
                                     64,
                                     0,
                                     getCurrentHIPStream()>>>(
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<const uint4*>(o.data_ptr()),
        static_cast<const uint4*>(weight.data_ptr()),
        static_cast<const uint16_t*>(cos_cache.data_ptr()),
        static_cast<const uint16_t*>(sin_cache.data_ptr()),
        positions.data_ptr(),
        cos_cache.size(0),
        cos_cache.stride(0),
        positions.dtype() == AITER_DTYPE_i64);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
