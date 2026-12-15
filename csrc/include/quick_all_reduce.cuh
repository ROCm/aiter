#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "quick_all_reduce_base.h"
#include <cstdio>
#include <string>
#include <vector>
#define caltime

namespace aiter {

struct CodecBase
{
    const int thread;
    const int rank;
    const int group_leader;
    __quickreduce_device_inline__ CodecBase(int thread, int rank)
        : thread(thread),
          rank(rank),
          group_leader((threadIdx.x / kThreadGroupSize) * kThreadGroupSize)
    {
    }
};

// Default full precision codec.
template <typename T, int world_size>
struct CodecFP : public CodecBase
{
    static constexpr int kWorldSize = world_size;
    static constexpr int kRankAtoms = kAtoms / kWorldSize;

    // Codec tile size process by this workgroup.
    // Each thread processes atoms of f16x8_t (16B).
    static constexpr int kRankTransmittedTileSize = kBlockSize * kRankAtoms * sizeof(int32x4_t);
    static_assert(kRankTransmittedTileSize % 16 == 0,
                  "kRankTransmittedTileSize must be 16B aligned.");

    // Total tile size for the collective communication.
    static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

    __quickreduce_device_inline__ CodecFP(int thread, int rank) : CodecBase(thread, rank) {}

    __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                            const int32x4_t* __restrict__ data)
    {
        for(int i = 0; i < kRankAtoms; i++)
        {
            __builtin_nontemporal_store(data[i], send_buffer + thread);
            send_buffer += kAtomStride;
        }
    }

    __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                            int32x4_t* __restrict__ data)
    {
        for(int i = 0; i < kRankAtoms; i++)
        {
            data[i] = __builtin_nontemporal_load(*recv_buffer + thread);
            *recv_buffer += kAtomStride;
        }
    }
};

template <class Codec>
struct is_codec_fp : std::false_type
{
};

template <typename T, int world_size>
struct is_codec_fp<CodecFP<T, world_size>> : std::true_type
{
};

// Int4 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int4 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecQ4 : public CodecBase
{
    static constexpr int kWorldSize = world_size;

    // Codec tile size process by this workgroup.
    // Each threads processes a fragment of fp16x8_t (16B),
    // into a int4x8_t (4B) and a fp16 scale shared among 32 values.
    static constexpr int kRankAtoms               = kAtoms / kWorldSize;
    static constexpr int kRankTileStride          = 1152;
    static constexpr int kRankTileScaleOffset     = 1024;
    static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
    static_assert(kRankTransmittedTileSize % 16 == 0,
                  "kRankTransmittedTileSize must be 16B aligned.");

    static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);

    // Total tile size for the collective communication.
    static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

    // Constants configuration

    // {-1/8.0h, -1/8.0h}, f16x2_t
    static constexpr int kScaleFactor = std::is_same<T, half>::value ? 0xB000B000 : 0xBE00BE00;

    // {1e-7, 1e-7}, f16x2_t
    static constexpr int kScaleEpsilon = std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

    // {-8, -8}, f16x2_t
    static constexpr int kRangeMin = std::is_same<T, half>::value ? 0xC800C800 : 0xC100C100;

    // {+7, +7}, f16x2_t
    static constexpr int kRangeMax = std::is_same<T, half>::value ? 0x47004700 : 0x40E040E0;

    // {+8, +8}, int16x2_t
    static constexpr int kRangeBias = 0x00080008;

    __quickreduce_device_inline__ CodecQ4(int thread, int rank) : CodecBase(thread, rank) {}

    __quickreduce_device_inline__ void send_atom(int32x4_t* __restrict__ send_buffer,
                                                 const int32x4_t* __restrict__ data)
    {
        int32x4_t const atom = *data;

        // Compute the absolute maximum of the atom in the thread group
        // In 2 blocks of values, upper/lower halves of the f16x2_t
        int wblockmax = group_abs_max<T>(atom);

        // Derive scales
        int decoding_scale;
        int encoding_scale;
        decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
        encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
        encoding_scale = packed_rcp<T>(encoding_scale);

        // Apply scales to get quantized values
        int32x4_t w;
        for(int i = 0; i < 4; i++)
        {
            w[i] = packed_mul<T>(atom[i], encoding_scale);
            w[i] = packed_max<T>(w[i], kRangeMin);
            w[i] = packed_min<T>(w[i], kRangeMax);
        }

        // Convert from f16x2_t to uint16x2_t
        int32x4_t q;
        {
            int16_t* qi = reinterpret_cast<int16_t*>(&q);
            T* wh       = reinterpret_cast<T*>(&w);
            for(int i = 0; i < 8; i++)
                qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

            for(int i = 0; i < 4; i++)
            {
                q[i] = packed_add<int16_t>(q[i], kRangeBias);
            }
        }

        // Pack 8 x q4 into int32_t
        int qw = q[0] | (q[1] << 4) | (q[2] << 8) | (q[3] << 12);

        // Write quantized atom to send_buffer
        // note: only the group leader stores the scale
        uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer);
        int32_t* qw_ptr   = reinterpret_cast<int32_t*>(atom_ptr) + thread;
        int* qs_ptr       = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

        __builtin_nontemporal_store(qw, qw_ptr);
        if(threadIdx.x == group_leader)
        {
            __builtin_nontemporal_store(decoding_scale, qs_ptr);
        }
    }

    __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                            const int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            send_atom(send_buffer, &data[k]);
            send_buffer += kRankBufferTileStride;
        }
    }

    __quickreduce_device_inline__ void recv_atom(int32x4_t* __restrict__ recv_buffer,
                                                 int32x4_t* __restrict__ data)
    {
        uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(recv_buffer);
        int32_t* qw_ptr   = reinterpret_cast<int32_t*>(atom_ptr) + thread;
        int* qs_ptr       = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

        int32_t qw = __builtin_nontemporal_load(qw_ptr);
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        // One scale load per quantization group, broadcast within the wave32.
        int qs = 0;
        if(threadIdx.x == group_leader)
            qs = __builtin_nontemporal_load(qs_ptr);
        const int leader_lane = ((threadIdx.x % warpSize) / kThreadGroupSize) * kThreadGroupSize;
        qs                    = __shfl(qs, leader_lane);
#else
        int qs = __builtin_nontemporal_load(qs_ptr);
#endif

        // Unpack q4 into f16x8_t
        int32x4_t w;
        {
            static constexpr uint kMask000F   = 0x000F000F;
            static constexpr uint kHalf2_1024 = 0x64006400; // {1024.0, 1024.0}, fp16x2_t
            static uint constexpr kHalf2_1032 = 0xE408E408; // {-1032.0, -1032.0}, fp16x2_t

            for(int i = 0; i < 4; i++)
            {
                if constexpr(std::is_same<T, half>::value)
                {
                    int32_t q4 = ((qw >> (i * 4)) & kMask000F) | kHalf2_1024;
                    w[i]       = packed_add<half>(q4, kHalf2_1032);
                }
                else
                {
                    int32_t int16_2        = (qw >> (i * 4)) & kMask000F;
                    int16_t low            = static_cast<int16_t>(int16_2 & 0xFFFF);
                    int16_t high           = static_cast<int16_t>((int16_2 >> 16) & 0xFFFF);
                    __hip_bfloat16 bf_low  = __float2bfloat16(static_cast<float>(low));
                    __hip_bfloat16 bf_high = __float2bfloat16(static_cast<float>(high));
                    nv_bfloat162 bf2       = __halves2bfloat162(bf_low, bf_high);
                    int32_t packed_bf16    = *reinterpret_cast<int32_t*>(&bf2);
                    w[i]                   = packed_add<__hip_bfloat16>(packed_bf16, kRangeMin);
                }
            }
        }

        for(int i = 0; i < 4; i++)
            w[i] = packed_mul<T>(w[i], qs);
        *data = w;
    }

    __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                            int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            recv_atom(*recv_buffer, &data[k]);
            *recv_buffer += kRankBufferTileStride;
        }
    }
};

inline int64_t quick_reduce_data_size_per_phase(int64_t max_problem_size)
{
    return divceil(max_problem_size, kTileSize) * kTileSize;
}

inline int64_t quick_reduce_data_buffer_size(int64_t max_problem_size)
{
    return 2 * quick_reduce_data_size_per_phase(max_problem_size);
}

// Int3 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int3 in blocks of 4 *
// kThreadGroupSize. Uniform symmetric quantization (round-to-int + clip),
// matching the structure of CodecQ4. Signed range is [-4, +3].
template <typename T, int world_size>
struct CodecQ3 : public CodecBase
{
    static constexpr int kWorldSize = world_size;

    // Layout per quantization block (32 values = 8 threads * 4 fp16x2 lanes):
    //  - each thread owns 8 values and writes:
    //      * q2 payload : 8 * 2 bits -> uint16 (2 bytes)
    //      * q1 payload : 8 * 1 bit  -> uint8  (1 byte)
    //  - one scale is shared per 32 values and written by group leader.
    //
    // kRankTileStride is split as:
    //   [0   .. 511] : q2 payload region (256 threads * 2 bytes)
    //   [512 .. 767] : q1 payload region (256 threads * 1 byte)
    //   [768 .. 895] : scale region (32 groups * 4 bytes)
    static constexpr int kRankAtoms               = kAtoms / kWorldSize;
    static constexpr int kRankTileStride          = 896;
    static constexpr int kRankTileQ1Offset        = 512;
    static constexpr int kRankTileScaleOffset     = 768;
    static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
    static_assert(kRankTransmittedTileSize % 16 == 0,
                  "kRankTransmittedTileSize must be 16B aligned.");

    static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);

    // Total tile size for the collective communication.
    static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

    // {-1/4.0h, -1/4.0h}, f16x2_t / bf16x2_t. Sign-flipped so absmax maps
    // to -4; the sign cancels with decoding_scale on the recv side.
    static constexpr int kScaleFactor = std::is_same<T, half>::value ? 0xB400B400 : 0xBE80BE80;

    // {1e-7, 1e-7}, f16x2_t
    static constexpr int kScaleEpsilon = std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

    // {-4, -4}, f16x2_t / bf16x2_t
    static constexpr int kRangeMin = std::is_same<T, half>::value ? 0xC400C400 : 0xC080C080;

    // {+3, +3}, f16x2_t / bf16x2_t
    static constexpr int kRangeMax = std::is_same<T, half>::value ? 0x42004200 : 0x40404040;

    // {+4, +4}, int16x2_t -- shifts signed [-4, +3] to unsigned [0, 7].
    static constexpr int kRangeBias = 0x00040004;

    __quickreduce_device_inline__ CodecQ3(int thread, int rank) : CodecBase(thread, rank) {}

    __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                            const int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            int32x4_t const atom = data[k];

            // 1) Per-group dynamic scale (shared across 32 values).
            int wblockmax      = group_abs_max<T>(atom);
            int decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
            int encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
            encoding_scale     = packed_rcp<T>(encoding_scale);

            // 2) Scale + clip to signed int3 range [-4, +3].
            int32x4_t w;
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(atom[i], encoding_scale);
                w[i] = packed_max<T>(w[i], kRangeMin);
                w[i] = packed_min<T>(w[i], kRangeMax);
            }

            // 3) Round to integer and bias to unsigned domain [0, 7].
            int32x4_t q;
            {
                int16_t* qi = reinterpret_cast<int16_t*>(&q);
                T* wh       = reinterpret_cast<T*>(&w);
                for(int i = 0; i < 8; i++)
                    qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

                for(int i = 0; i < 4; i++)
                {
                    q[i] = packed_add<int16_t>(q[i], kRangeBias);
                }
            }

            // 4) Split each 3-bit unsigned value into low-2-bit and high-1-bit
            // halves, packed into one uint16 (low 2 bits per value) plus one
            // uint8 (high 1 bit per value).
            uint16_t q2w = 0;
            uint8_t q1w  = 0;
            {
                int16_t* tw = reinterpret_cast<int16_t*>(&q);
#pragma unroll
                for(int i = 0; i < 8; i++)
                {
                    uint32_t v = static_cast<uint32_t>(tw[i]) & 0x7u;
                    q2w |= static_cast<uint16_t>((v & 0x3u) << (i * 2));
                    q1w |= static_cast<uint8_t>(((v >> 2) & 0x1u) << i);
                }
            }

            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
            uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr) + thread;
            uint8_t* q1w_ptr  = reinterpret_cast<uint8_t*>(atom_ptr + kRankTileQ1Offset) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            __builtin_nontemporal_store(q2w, q2w_ptr);
            *q1w_ptr = q1w;
            if(threadIdx.x == group_leader)
            {
                __builtin_nontemporal_store(decoding_scale, qs_ptr);
            }
        }
    }

    __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                            int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
            uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr) + thread;
            uint8_t* q1w_ptr  = reinterpret_cast<uint8_t*>(atom_ptr + kRankTileQ1Offset) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            uint16_t q2w = __builtin_nontemporal_load(q2w_ptr);
            uint8_t q1w  = *q1w_ptr;
            int qs       = __builtin_nontemporal_load(qs_ptr);

            *recv_buffer += kRankBufferTileStride;

            // Unpack unsigned values [0, 7] then shift back to signed domain
            // [-4, +3] by adding kRangeMin.
            int32x4_t w;
            {
                int16_t qv[8];
#pragma unroll
                for(int i = 0; i < 8; i++)
                {
                    uint32_t low2  = (q2w >> (2 * i)) & 0x3u;
                    uint32_t high1 = (q1w >> i) & 0x1u;
                    qv[i]          = static_cast<int16_t>(low2 | (high1 << 2));
                }

#pragma unroll
                for(int i = 0; i < 4; i++)
                {
                    int qpack = packed_from_int16_pair<T>(qv[2 * i], qv[2 * i + 1]);
                    w[i]      = packed_add<T>(qpack, kRangeMin);
                }
            }

            // Apply decode scale to reconstruct fp16/bf16 lanes.
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(w[i], qs);
            }

            data[k] = w;
        }
    }
};

// Int6 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Int6 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecQ6 : public CodecBase
{
    static constexpr int kWorldSize = world_size;

    // Codec tile size process by this workgroup.
    // Each threads processes a fragment of fp16x8_t (16B),
    // into a int6x8_t (4B + 2B) and a fp16 scale shared among 32 values.
    static constexpr int kRankAtoms               = kAtoms / kWorldSize;
    static constexpr int kRankTileStride          = 1664;
    static constexpr int kRankTileQ2Offset        = 1024;
    static constexpr int kRankTileScaleOffset     = 1536;
    static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
    static_assert(kRankTransmittedTileSize % 16 == 0,
                  "kRankTransmittedTileSize must be 16B aligned.");

    static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);

    // Total tile size for the collective communication.
    static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

    // Constants configuration

    // {-1/32.0h, -1/32.0h}, fp16x2_t
    static constexpr int kScaleFactor = std::is_same<T, half>::value ? 0xA800A800 : 0xBD00BD00;

    // {1e-7, 1e-7}, fp16x2_t
    static constexpr int kScaleEpsilon = std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7;

    // {-32, -32}, fp16x2_t
    static constexpr int kRangeMin = std::is_same<T, half>::value ? 0xD000D000 : 0xC200C200;

    // {+31, +31}, fp16x2_t
    static constexpr int kRangeMax = std::is_same<T, half>::value ? 0x4FC04FC0 : 0x41F841F8;

    // {+32, +32}, int16x2_t
    static constexpr int kRangeBias = 0x00200020;

    __quickreduce_device_inline__ CodecQ6(int thread, int rank) : CodecBase(thread, rank) {}

    __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                            const int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            int32x4_t const atom = data[k];

            // Compute the absolute maximum of the atom in the thread group
            // In 2 blocks of values, upper/lower halves of the f16x2_t
            int wblockmax = group_abs_max<T>(atom);

            // Derive scales
            int decoding_scale;
            int encoding_scale;
            decoding_scale = packed_mul<T>(wblockmax, kScaleFactor);
            encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
            encoding_scale = packed_rcp<T>(encoding_scale);

            // Apply scales to get quantized values
            int32x4_t w;
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(atom[i], encoding_scale);
                w[i] = packed_max<T>(w[i], kRangeMin);
                w[i] = packed_min<T>(w[i], kRangeMax);
            }

            // Convert from f16x2_t to uint16x2_t
            int32x4_t q;
            {
                int16_t* qi = reinterpret_cast<int16_t*>(&q);
                T* wh       = reinterpret_cast<T*>(&w);
                for(int i = 0; i < 8; i++)
                    qi[i] = (int16_t)rintf(T2float_cast(wh[i]));

                for(int i = 0; i < 4; i++)
                {
                    q[i] = packed_add<int16_t>(q[i], kRangeBias);
                }
            }

            // Pack 8 x q6 into int32_t + int16_t
            uint32_t q4w;
            uint16_t q2w = 0;
            q4w = (q[0] & 0x000F000F) | ((q[1] & 0x000F000F) << 4) | ((q[2] & 0x000F000F) << 8) |
                  ((q[3] & 0x000F000F) << 12);
            {
                int16_t* tw = reinterpret_cast<int16_t*>(&q);
#pragma unroll
                for(int i = 0; i < 8; i++)
                {
                    q2w |= (tw[i] >> 4) << (i * 2);
                }
            }
            // Write quantized atom to send_buffer
            // note: only the group leader stores the scale
            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
            uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
            uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            __builtin_nontemporal_store(q4w, q4w_ptr);
            __builtin_nontemporal_store(q2w, q2w_ptr);
            if(threadIdx.x == group_leader)
            {
                __builtin_nontemporal_store(decoding_scale, qs_ptr);
            }
        }
    }

    __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                            int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            // Directly read quantized atom from recv_buffer
            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
            uint32_t* q4w_ptr = reinterpret_cast<uint32_t*>(atom_ptr) + thread;
            uint16_t* q2w_ptr = reinterpret_cast<uint16_t*>(atom_ptr + kRankTileQ2Offset) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            uint32_t q4w = __builtin_nontemporal_load(q4w_ptr);
            uint16_t q2w = __builtin_nontemporal_load(q2w_ptr);
            int qs       = __builtin_nontemporal_load(qs_ptr);

            *recv_buffer += kRankBufferTileStride;

            // Unpack q6 into fp16x8_t
            int32x4_t w;
            {
                static uint constexpr kMask000F   = 0x000F000F;
                static uint constexpr kHalf2_1024 = 0x64006400; // {1024.0, 1024.0}, fp16x2_t
                static uint constexpr kHalf2_1056 = 0xE420E420; // {-1056.0, -1056.0}, fp16x2_t

#pragma unroll
                for(int i = 0; i < 4; i++)
                {
                    int32_t q4 = q4w & kMask000F;
                    int32_t q2 = (q2w & 0x3) | ((q2w & 0xC) << 14);
                    q4w >>= 4;
                    q2w >>= 4;
                    if constexpr(std::is_same<T, half>::value)
                    {
                        int32_t q6 = q4 | (q2 << 4) | kHalf2_1024;
                        asm volatile("v_pk_add_f16 %0, %1, %2"
                                     : "=v"(w[i])
                                     : "v"(q6), "v"(kHalf2_1056));
                    }
                    else
                    {
                        int32_t int16_2 = q4 | (q2 << 4);
                        int16_t low     = static_cast<int16_t>(int16_2 & 0xFFFF);
                        int16_t high    = static_cast<int16_t>((int16_2 >> 16) & 0xFFFF);

                        __hip_bfloat16 bf_low  = __float2bfloat16(static_cast<float>(low));
                        __hip_bfloat16 bf_high = __float2bfloat16(static_cast<float>(high));
                        nv_bfloat162 bf2       = __halves2bfloat162(bf_low, bf_high);
                        int32_t packed_bf16    = *reinterpret_cast<int32_t*>(&bf2);
                        w[i]                   = packed_add<__hip_bfloat16>(packed_bf16, kRangeMin);
                    }
                }
            }

            // Apply decoding scales
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(w[i], qs);
            }

            // That's pretty much it...
            data[k] = w;
        }
    }
};

// Fp8 symmetric quantization codec.
// We quantize the FP16 data to block-scaled Fp8 in blocks of 4 *
// kThreadGroupSize.
template <typename T, int world_size>
struct CodecFP8 : public CodecBase
{
    static int constexpr kWorldSize = world_size;

    // Codec tile size process by this workgroup.
    // Each threads processes a fragment of fp16x8_t (16B),
    // into a fp8x8_t (8B) and a fp16 scale shared among 32 values.
    static constexpr int kRankAtoms               = kAtoms / kWorldSize;
    static constexpr int kRankTileStride          = 2176;
    static constexpr int kRankTileScaleOffset     = 2048;
    static constexpr int kRankTransmittedTileSize = kRankTileStride * kRankAtoms;
    static_assert(kRankTransmittedTileSize % 16 == 0, "kRankTileSize must be 16B aligned.");

    static constexpr int kRankBufferTileStride = kRankTileStride / sizeof(int32x4_t);

    // Total tile size for the collective communication.
    static constexpr int kTransmittedTileSize = kRankTransmittedTileSize * kWorldSize;

    // FP8 Maximum value (on AMD Instinct MI300X - float8_e4m3fnuz)
    static float constexpr kFP8Max = 240.0f;
    static int constexpr kScaleFactor =
        std::is_same<T, half>::value ? 0x1C441C44 : 0x3B883B88; // {1/240.0h, 1/240.0h}
    static int constexpr kScaleEpsilon =
        std::is_same<T, half>::value ? 0x00010001 : 0x33D733D7; // {1e-7, 1e-7}

    __quickreduce_device_inline__ CodecFP8(int thread, int rank) : CodecBase(thread, rank) {}

    __quickreduce_device_inline__ void send(int32x4_t* __restrict__ send_buffer,
                                            const int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            int32x4_t const atom = data[k];

            // abs(w)
            int32x4_t w;
            {
                T const* x = reinterpret_cast<T const*>(&atom);
                T* y       = reinterpret_cast<T*>(&w);
                for(int i = 0; i < 8; i++)
                {
                    y[i] = __habs(x[i]);
                }
            }

            // max(w)
            int wmax;
            {
                int a, b;
                int* dw = reinterpret_cast<int*>(&w);
                a       = packed_max<T>(dw[0], dw[1]);
                b       = packed_max<T>(dw[2], dw[3]);
                wmax    = packed_max<T>(a, b);

                // Reduce the max among a group of 8 threads
                // Note: This is basically 2 blocks of 32 values setup as the
                // upper/lower halves of the fp16x2_t
                for(int i = 1; i < 8; i <<= 1)
                {
                    int x = __shfl_down(wmax, i);
                    wmax  = packed_max<T>(wmax, x);
                }

                // Share with the cohort
                wmax = __shfl(wmax, group_leader);
            }

            // Derive scales
            int decoding_scale = packed_mul<T>(wmax, kScaleFactor);
            int encoding_scale = packed_add<T>(decoding_scale, kScaleEpsilon);
            encoding_scale     = packed_rcp<T>(encoding_scale);

            // Apply scales to get quantized values
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(atom[i], encoding_scale);
            }

            // Convert to packed FP8
            fp32x8_t wf;
            {
                if constexpr(std::is_same<T, half>::value)
                {
                    half2 const* x = reinterpret_cast<half2 const*>(&w);
                    float2* y      = reinterpret_cast<float2*>(&wf);
                    for(int i = 0; i < 4; i++)
                    {
                        y[i] = __half22float2(x[i]);
                    }
                }
                else
                {
                    nv_bfloat162 const* x = reinterpret_cast<nv_bfloat162 const*>(&w);
                    float2* y             = reinterpret_cast<float2*>(&wf);
                    for(int i = 0; i < 4; i++)
                    {
                        y[i] = __bfloat1622float2(x[i]);
                    }
                }
            }

            int32x2_t qw;
            qw[0] = __builtin_amdgcn_cvt_pk_fp8_f32(wf[0], wf[1], qw[0], 0);
            qw[0] = __builtin_amdgcn_cvt_pk_fp8_f32(wf[2], wf[3], qw[0], 1);
            qw[1] = __builtin_amdgcn_cvt_pk_fp8_f32(wf[4], wf[5], qw[1], 0);
            qw[1] = __builtin_amdgcn_cvt_pk_fp8_f32(wf[6], wf[7], qw[1], 1);

            // Write quantized atom to send_buffer
            // note: only the group leader stores the scale
            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(send_buffer + k * kRankBufferTileStride);
            int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            __builtin_nontemporal_store(qw, qw_ptr);
            if(threadIdx.x == group_leader)
            {
                __builtin_nontemporal_store(decoding_scale, qs_ptr);
            }
        }
    }

    __quickreduce_device_inline__ void recv(int32x4_t** __restrict__ recv_buffer,
                                            int32x4_t* __restrict__ data)
    {
        for(int k = 0; k < kRankAtoms; k++)
        {
            // Directly read quantized atom from recv_buffer
            uint8_t* atom_ptr = reinterpret_cast<uint8_t*>(*recv_buffer);
            int32x2_t* qw_ptr = reinterpret_cast<int32x2_t*>(atom_ptr) + thread;
            int* qs_ptr = reinterpret_cast<int*>(atom_ptr + kRankTileScaleOffset) + (thread / 8);

            int32x2_t qw = __builtin_nontemporal_load(qw_ptr);
            int qs       = __builtin_nontemporal_load(qs_ptr);

            *recv_buffer += kRankBufferTileStride;

            // Unpack FP8
            int32x4_t w;
            {
                if constexpr(std::is_same<T, half>::value)
                {
                    for(int i = 0; i < 2; i++)
                    {
                        fp32x2_t wf0 = __builtin_amdgcn_cvt_pk_f32_fp8(qw[i], 0);
                        fp32x2_t wf1 = __builtin_amdgcn_cvt_pk_f32_fp8(qw[i], 1);

                        asm volatile("v_cvt_pkrtz_f16_f32 %0, %1, %2"
                                     : "=v"(w[i * 2 + 0])
                                     : "v"(wf0[0]), "v"(wf0[1]));
                        asm volatile("v_cvt_pkrtz_f16_f32 %0, %1, %2"
                                     : "=v"(w[i * 2 + 1])
                                     : "v"(wf1[0]), "v"(wf1[1]));
                    }
                }
                else
                {
                    __hip_bfloat16* wbf = reinterpret_cast<__hip_bfloat16*>(&w);
                    for(int i = 0; i < 2; i++)
                    {
                        fp32x2_t wf0_vec = __builtin_amdgcn_cvt_pk_f32_fp8(qw[i], 0);
                        fp32x2_t wf1_vec = __builtin_amdgcn_cvt_pk_f32_fp8(qw[i], 1);
                        wbf[i * 4 + 0]   = __float2bfloat16(wf0_vec[0]);
                        wbf[i * 4 + 1]   = __float2bfloat16(wf0_vec[1]);
                        wbf[i * 4 + 2]   = __float2bfloat16(wf1_vec[0]);
                        wbf[i * 4 + 3]   = __float2bfloat16(wf1_vec[1]);
                    }
                }
            }

            // Apply decoding scales
            for(int i = 0; i < 4; i++)
            {
                w[i] = packed_mul<T>(w[i], qs);
            }

            // That's pretty much it...
            data[k] = w;
        }
    }
};

// The two-shot kernels send rank segments in a per-wave rotated order: consecutive waves start at
// consecutive ranks, so the stores of a GPU spread over all of its links rather than queueing on
// one rank's link at a time.
template <int kWorldSize>
__quickreduce_device_inline__ uint32_t two_shot_first_rank(int block, int thread)
{
    constexpr uint32_t kWavesPerBlock = kBlockSize / kWavefront;
    uint32_t const wave               = __builtin_amdgcn_readfirstlane(thread / kWavefront);
    return (static_cast<uint32_t>(block) * kWavesPerBlock + wave) % kWorldSize;
}

// Input atom held in tA[slot]. Loading in the send order keeps the tA indices of the sends static.
template <class Codec>
__quickreduce_device_inline__ uint32_t two_shot_atom(uint32_t first_rank, int slot)
{
    static_assert(Codec::kRankAtoms * Codec::kWorldSize == kAtoms);
    uint32_t const r = (first_rank + slot / Codec::kRankAtoms) % Codec::kWorldSize;
    return r * Codec::kRankAtoms + slot % Codec::kRankAtoms;
}

// Twoshot All Reduce
template <typename T, class Codec, bool cast_bf2half>
struct AllReduceTwoshot
{
    static_assert(sizeof(T) == 2);

    static constexpr int kWorldSize = Codec::kWorldSize;

    // The FP codec sends bf16 as is and sums it in f32, rounding to bf16 once.
    static constexpr bool kAccumulateInF32 =
        std::is_same<T, __hip_bfloat16>::value && is_codec_fp<Codec>::value;
    static_assert(!(kAccumulateInF32 && cast_bf2half),
                  "the fp16 cast would make the f32 accumulation read fp16 bits as bf16");

    __device__ static void run(T const* __restrict__ input,
                               T* __restrict__ output,
                               uint32_t const N,                   // number of elements
                               int const block,                    // block index
                               int const rank,                     // rank index
                               uint8_t** __restrict__ buffer_list, // communication buffers
                               uint32_t const data_offset, // offset to start of the data buffer
                               uint32_t flag_color,
                               int64_t data_size_per_phase)
    {
        // Topology
        int thread           = threadIdx.x + threadIdx.y * blockDim.x;
        uint8_t* rank_buffer = buffer_list[rank];
        Codec codec(thread, rank);
        int block_id = blockIdx.x;
        // buffer_ptr[i] is rank (first_rank + i) % kWorldSize; both phases send in this order.
        uint32_t const first_rank = two_shot_first_rank<kWorldSize>(block, thread);
        uint8_t* buffer_ptr[kWorldSize];
        for(int i = 0; i < kWorldSize; ++i)
        {
            buffer_ptr[i] = buffer_list[(first_rank + i) % kWorldSize];
        }
        // --------------------------------------------------------
        // Read input into registers in the same order, so tA[r * kRankAtoms] holds the atoms
        // sent to buffer_ptr[r].
        int32x4_t tA[kAtoms];

        BufferResource src_buffer(const_cast<T*>(input), N * sizeof(T));
        uint32_t const src_offset = block * kTileSize + thread * sizeof(int32x4_t);

        for(int i = 0; i < kAtoms; i++)
        {
            uint32_t const offset =
                src_offset + two_shot_atom<Codec>(first_rank, i) * kAtomStride * sizeof(int32x4_t);
            tA[i] = buffer_load_dwordx4(src_buffer.descriptor, offset, 0, 0);
            if constexpr(cast_bf2half)
            {
                const nv_bfloat162* bf_buf = reinterpret_cast<const nv_bfloat162*>(&tA[i]);
                half2 half_buf[4];
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    float2 f    = __bfloat1622float2(bf_buf[j]);
                    half_buf[j] = __float22half2_rn(f);
                }
                tA[i] = *reinterpret_cast<const int32x4_t*>(half_buf);
            }
        }

        // --------------------------------------------------------
        // Phase-1A: Write segment data into the communication buffer of the target
        // rank responsible for this segment.
        int64_t comm_data0_offset = data_offset + block_id * Codec::kTransmittedTileSize;
        int64_t comm_data1_offset = data_size_per_phase + comm_data0_offset;

        uint32_t comm_flags0_offset = block_id * (kWorldSize * sizeof(uint32_t));
        uint32_t comm_flags1_offset = (data_offset / 2) + comm_flags0_offset;

        for(int r = 0; r < kWorldSize; r++)
        {
            int32x4_t* send_buffer = reinterpret_cast<int32x4_t*>(
                buffer_ptr[r] + comm_data0_offset + rank * Codec::kRankTransmittedTileSize);
            codec.send(send_buffer, &tA[r * Codec::kRankAtoms]);
        }

        __syncthreads();
        if(thread < kWorldSize)
        {
            int r              = thread;
            uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(buffer_ptr[r] + comm_flags0_offset +
                                                             rank * sizeof(uint32_t));
            set_sync_flag(flag_ptr, flag_color);
        }
        // --------------------------------------------------------
        // Phase-1B: Reduce the segment data from the communication buffers.
        int32x4_t tR[Codec::kRankAtoms] = {};
        [[maybe_unused]] float acc[Codec::kRankAtoms][8] = {};
        {
            // Read the data from the communication buffer.
            int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data0_offset);
            uint32_t* flag_ptr     = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);

            for(int r = 0; r < kWorldSize; r++)
            {
                // Wait for the flags to be set.
                if(thread == 0)
                {
                    wait_sync_flag(&flag_ptr[r], flag_color);
                }
                __syncthreads();

                // note: we reuse tA as temp buffer here
                codec.recv(&recv_buffer, tA);

                if constexpr(kAccumulateInF32)
                {
                    accumulate_bf16_in_f32(acc, tA);
                }
                else
                {
                    for(int i = 0; i < Codec::kRankAtoms; i++)
                    {
                        packed_assign_add<T>(&tR[i], &tA[i]);
                    }
                }
            }
        }
        if constexpr(kAccumulateInF32)
        {
            round_f32_to_bf16(tR, acc);
        }

        // Phase-2: Write the reduced segment to every other rank
        for(int r = 0; r < kWorldSize; r++)
        {
            int32x4_t* send_buffer = reinterpret_cast<int32x4_t*>(
                buffer_ptr[r] + comm_data1_offset + rank * Codec::kRankTransmittedTileSize);
            codec.send(send_buffer, tR);
        }

        __syncthreads();
        if(thread < kWorldSize)
        {
            int r              = thread;
            uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(buffer_ptr[r] + comm_flags1_offset +
                                                             rank * sizeof(uint32_t));
            set_sync_flag(flag_ptr, flag_color);
        }

        // Phase-2: Read the gather segments from the rank's communication buffer.
        {
            // Read the data from the communication buffer.
            int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
            uint32_t* flag_ptr     = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);

            for(int r = 0; r < kWorldSize; r++)
            {
                // Wait for the flags to be set.
                if(thread == 0)
                {
                    wait_sync_flag(&flag_ptr[r], flag_color);
                }
                __syncthreads();

                // Gather all reduced and final rank segments into tA.
                codec.recv(&recv_buffer, &tA[r * Codec::kRankAtoms]);
            }
        }

        // --------------------------------------------------------
        // Write the result to output.
        BufferResource dst_buffer(output, N * sizeof(T));
        uint32_t dst_offset = block * kTileSize + thread * sizeof(int32x4_t);

        for(int i = 0; i < kAtoms; i++)
        {
            if constexpr(cast_bf2half)
            {
                const half2* half_buf = reinterpret_cast<const half2*>(&tA[i]);
                nv_bfloat162 bf16_buf[4];
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    float2 f    = __half22float2(half_buf[j]);
                    bf16_buf[j] = __float22bfloat162_rn(f);
                }
                buffer_store_dwordx4(*reinterpret_cast<const int32x4_t*>(bf16_buf),
                                     dst_buffer.descriptor,
                                     dst_offset,
                                     0,
                                     0);
            }
            else
            {
                buffer_store_dwordx4(tA[i], dst_buffer.descriptor, dst_offset, 0, 0);
            }
            dst_offset += kAtomStride * sizeof(int32x4_t);
        }
    }
};

template <typename T>
__quickreduce_device_inline__ float qr_to_float(T val);

template <>
__quickreduce_device_inline__ float qr_to_float<half>(half val)
{
    return __half2float(val);
}

template <>
__quickreduce_device_inline__ float qr_to_float<__hip_bfloat16>(__hip_bfloat16 val)
{
    return __bfloat162float(val);
}

template <typename T>
__quickreduce_device_inline__ T qr_from_float(float val);

template <>
__quickreduce_device_inline__ half qr_from_float<half>(float val)
{
    return __float2half(val);
}

template <>
__quickreduce_device_inline__ __hip_bfloat16 qr_from_float<__hip_bfloat16>(float val)
{
    return __float2bfloat16(val);
}

// Twoshot QR with an add+RMSNorm epilogue. Unlike the plain QR epilogue,
// RMSNorm is row-local, so the host launcher only dispatches this variant when
// each hidden row fits evenly inside one QR tile. For Qwen3.5 hidden_dim=4096
// bf16 rows, one 32 KiB QR tile contains four independent rows.
template <typename T, typename CommT, class Codec, bool cast_bf2half = false>
struct AllReduceTwoshotRMSNorm
{
    static_assert(sizeof(T) == 2);
    static_assert(sizeof(CommT) == 2);

    static constexpr int kWorldSize    = Codec::kWorldSize;
    static constexpr int kElemsPerAtom = sizeof(int32x4_t) / sizeof(T);

    // The FP codec sends bf16 as is and sums it in f32, rounding to bf16 once.
    static constexpr bool kAccumulateInF32 =
        std::is_same<CommT, __hip_bfloat16>::value && is_codec_fp<Codec>::value;

    __device__ static void run(T const* __restrict__ input,
                               T const* __restrict__ residual_inp,
                               T* __restrict__ residual_out,
                               T* __restrict__ output,
                               T const* __restrict__ weight,
                               float eps,
                               uint32_t const N,
                               uint32_t const hidden_dim,
                               int const block,
                               int const rank,
                               uint8_t** __restrict__ buffer_list,
                               uint32_t const data_offset,
                               uint32_t flag_color,
                               int64_t data_size_per_phase)
    {
        int thread           = threadIdx.x + threadIdx.y * blockDim.x;
        uint8_t* rank_buffer = buffer_list[rank];
        Codec codec(thread, rank);
        int block_id = blockIdx.x;
        // buffer_ptr[i] is rank (first_rank + i) % kWorldSize; both phases send in this order.
        uint32_t const first_rank = two_shot_first_rank<kWorldSize>(block, thread);
        uint8_t* buffer_ptr[kWorldSize];
        for(int i = 0; i < kWorldSize; ++i)
        {
            buffer_ptr[i] = buffer_list[(first_rank + i) % kWorldSize];
        }

        // Read input into registers in the same order, so tA[r * kRankAtoms] holds the atoms
        // sent to buffer_ptr[r].
        int32x4_t tA[kAtoms];
        BufferResource src_buffer(const_cast<T*>(input), N * sizeof(T));
        uint32_t const src_offset = block * kTileSize + thread * sizeof(int32x4_t);

        for(int i = 0; i < kAtoms; i++)
        {
            uint32_t const offset =
                src_offset + two_shot_atom<Codec>(first_rank, i) * kAtomStride * sizeof(int32x4_t);
            tA[i] = buffer_load_dwordx4(src_buffer.descriptor, offset, 0, 0);
            if constexpr(cast_bf2half)
            {
                const nv_bfloat162* bf_buf = reinterpret_cast<const nv_bfloat162*>(&tA[i]);
                half2 half_buf[4];
#pragma unroll
                for(int j = 0; j < 4; ++j)
                {
                    float2 f    = __bfloat1622float2(bf_buf[j]);
                    half_buf[j] = __float22half2_rn(f);
                }
                tA[i] = *reinterpret_cast<const int32x4_t*>(half_buf);
            }
        }

        int64_t comm_data0_offset = data_offset + block_id * Codec::kTransmittedTileSize;
        int64_t comm_data1_offset = data_size_per_phase + comm_data0_offset;

        uint32_t comm_flags0_offset = block_id * (kWorldSize * sizeof(uint32_t));
        uint32_t comm_flags1_offset = (data_offset / 2) + comm_flags0_offset;

        for(int r = 0; r < kWorldSize; r++)
        {
            int32x4_t* send_buffer = reinterpret_cast<int32x4_t*>(
                buffer_ptr[r] + comm_data0_offset + rank * Codec::kRankTransmittedTileSize);
            codec.send(send_buffer, &tA[r * Codec::kRankAtoms]);
        }

        __syncthreads();
        if(thread < kWorldSize)
        {
            int r              = thread;
            uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(buffer_ptr[r] + comm_flags0_offset +
                                                             rank * sizeof(uint32_t));
            set_sync_flag(flag_ptr, flag_color);
        }

        int32x4_t tR[Codec::kRankAtoms] = {};
        [[maybe_unused]] float acc[Codec::kRankAtoms][8] = {};
        {
            int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data0_offset);
            uint32_t* flag_ptr     = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags0_offset);

            for(int r = 0; r < kWorldSize; r++)
            {
                if(thread == 0)
                {
                    wait_sync_flag(&flag_ptr[r], flag_color);
                }
                __syncthreads();

                codec.recv(&recv_buffer, tA);

                if constexpr(kAccumulateInF32)
                {
                    accumulate_bf16_in_f32(acc, tA);
                }
                else
                {
                    for(int i = 0; i < Codec::kRankAtoms; i++)
                    {
                        packed_assign_add<CommT>(&tR[i], &tA[i]);
                    }
                }
            }
        }
        if constexpr(kAccumulateInF32)
        {
            round_f32_to_bf16(tR, acc);
        }

        for(int r = 0; r < kWorldSize; r++)
        {
            int32x4_t* send_buffer = reinterpret_cast<int32x4_t*>(
                buffer_ptr[r] + comm_data1_offset + rank * Codec::kRankTransmittedTileSize);
            codec.send(send_buffer, tR);
        }

        __syncthreads();
        if(thread < kWorldSize)
        {
            int r              = thread;
            uint32_t* flag_ptr = reinterpret_cast<uint32_t*>(buffer_ptr[r] + comm_flags1_offset +
                                                             rank * sizeof(uint32_t));
            set_sync_flag(flag_ptr, flag_color);
        }

        {
            int32x4_t* recv_buffer = reinterpret_cast<int32x4_t*>(rank_buffer + comm_data1_offset);
            uint32_t* flag_ptr     = reinterpret_cast<uint32_t*>(rank_buffer + comm_flags1_offset);

            for(int r = 0; r < kWorldSize; r++)
            {
                if(thread == 0)
                {
                    wait_sync_flag(&flag_ptr[r], flag_color);
                }
                __syncthreads();

                codec.recv(&recv_buffer, &tA[r * Codec::kRankAtoms]);
            }
        }

        BufferResource residual_buffer(const_cast<T*>(residual_inp), N * sizeof(T));
        BufferResource output_buffer(output, N * sizeof(T));
        BufferResource residual_out_buffer(residual_out, N * sizeof(T));
        BufferResource weight_buffer(const_cast<T*>(weight), hidden_dim * sizeof(T));

        uint32_t const row_bytes     = hidden_dim * sizeof(T);
        uint32_t const rows_per_tile = kTileSize / row_bytes;
        uint32_t const tile_offset   = block * kTileSize;
        uint32_t const num_rows      = N / hidden_dim;

        __shared__ float smem[kBlockSize];

        for(uint32_t row_in_tile = 0; row_in_tile < rows_per_tile; ++row_in_tile)
        {
            uint32_t const global_row = block * rows_per_tile + row_in_tile;
            bool const row_active     = global_row < num_rows;
            float thread_square_sum   = 0.0f;

            for(int i = 0; i < kAtoms; i++)
            {
                uint32_t byte_in_tile =
                    thread * sizeof(int32x4_t) + i * kAtomStride * sizeof(int32x4_t);
                if(byte_in_tile / row_bytes != row_in_tile)
                {
                    continue;
                }
                uint32_t byte_offset = tile_offset + byte_in_tile;
                int32x4_t residual_atom =
                    buffer_load_dwordx4(residual_buffer.descriptor, byte_offset, 0, 0);
                CommT* ar_vals = reinterpret_cast<CommT*>(&tA[i]);
                T* res_vals    = reinterpret_cast<T*>(&residual_atom);
#pragma unroll
                for(int j = 0; j < kElemsPerAtom; j++)
                {
                    float x = row_active
                                  ? qr_to_float<CommT>(ar_vals[j]) + qr_to_float<T>(res_vals[j])
                                  : 0.0f;
                    thread_square_sum += x * x;
                }
            }

            smem[thread] = thread_square_sum;
            __syncthreads();
            for(int stride = kBlockSize / 2; stride > 0; stride >>= 1)
            {
                if(thread < stride)
                {
                    smem[thread] += smem[thread + stride];
                }
                __syncthreads();
            }
            float denom = rsqrtf(smem[0] / hidden_dim + eps);

            if(row_active)
            {
                for(int i = 0; i < kAtoms; i++)
                {
                    uint32_t byte_in_tile =
                        thread * sizeof(int32x4_t) + i * kAtomStride * sizeof(int32x4_t);
                    if(byte_in_tile / row_bytes != row_in_tile)
                    {
                        continue;
                    }
                    uint32_t byte_offset   = tile_offset + byte_in_tile;
                    uint32_t weight_offset = byte_in_tile - row_in_tile * row_bytes;
                    int32x4_t residual_atom =
                        buffer_load_dwordx4(residual_buffer.descriptor, byte_offset, 0, 0);
                    int32x4_t weight_atom =
                        buffer_load_dwordx4(weight_buffer.descriptor, weight_offset, 0, 0);
                    CommT* ar_vals = reinterpret_cast<CommT*>(&tA[i]);
                    T* res_vals    = reinterpret_cast<T*>(&residual_atom);
                    T* weight_vals = reinterpret_cast<T*>(&weight_atom);
                    int32x4_t residual_atom_out;
                    int32x4_t output_atom;
                    T* residual_pack = reinterpret_cast<T*>(&residual_atom_out);
                    T* output_pack   = reinterpret_cast<T*>(&output_atom);
#pragma unroll
                    for(int j = 0; j < kElemsPerAtom; j++)
                    {
                        float x = qr_to_float<CommT>(ar_vals[j]) + qr_to_float<T>(res_vals[j]);
                        residual_pack[j] = qr_from_float<T>(x);
                        output_pack[j] =
                            qr_from_float<T>(x * qr_to_float<T>(weight_vals[j]) * denom);
                    }
                    buffer_store_dwordx4(
                        residual_atom_out, residual_out_buffer.descriptor, byte_offset, 0, 0);
                    buffer_store_dwordx4(output_atom, output_buffer.descriptor, byte_offset, 0, 0);
                }
            }
            __syncthreads();
        }
    }
};

// from quickreduce.h
#define HIP_CHECK(err)                                                                             \
    do                                                                                             \
    {                                                                                              \
        hipError_t err_ = (err);                                                                   \
        if(err_ != hipSuccess)                                                                     \
        {                                                                                          \
            std::printf(                                                                           \
                "HIP error %d at %s:%d. %s\n", err_, __FILE__, __LINE__, hipGetErrorString(err_)); \
            throw std::runtime_error("HIP error");                                                 \
        }                                                                                          \
    } while(0)

using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

template <typename AllReduceKernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void
allreduce_prototype_twoshot(T const* A,
                            T* B,
                            uint32_t N,
                            uint32_t num_blocks,
                            int rank,
                            uint8_t** dbuffer_list,
                            uint32_t data_offset,
                            uint32_t* d_flag_color,
                            int64_t data_size_per_phase)
{
    set_fp16_ovfl(true);

    int block = blockIdx.x;
    int grid  = gridDim.x;

    // Per-block flag color from device memory, advanced on-device so each
    // CUDA-graph replay uses a fresh color (a host scalar would be baked in).
    uint32_t flag_color = d_flag_color[blockIdx.x];

    while(block < num_blocks)
    {
        AllReduceKernel::run(
            A, B, N, block, rank, dbuffer_list, data_offset, flag_color, data_size_per_phase);
        block += grid;
        flag_color++;
    }
    if(threadIdx.x == 0 && threadIdx.y == 0)
        d_flag_color[blockIdx.x] = flag_color;
}

template <typename AllReduceKernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void
allreduce_rmsnorm_prototype_twoshot(T const* A,
                                    T const* residual_inp,
                                    T* residual_out,
                                    T* B,
                                    T const* weight,
                                    float eps,
                                    uint32_t N,
                                    uint32_t hidden_dim,
                                    uint32_t num_blocks,
                                    int rank,
                                    uint8_t** dbuffer_list,
                                    uint32_t data_offset,
                                    uint32_t* d_flag_color,
                                    int64_t data_size_per_phase)
{
    set_fp16_ovfl(true);

    int block = blockIdx.x;
    int grid  = gridDim.x;

    uint32_t flag_color = d_flag_color[blockIdx.x];

    while(block < num_blocks)
    {
        AllReduceKernel::run(A,
                             residual_inp,
                             residual_out,
                             B,
                             weight,
                             eps,
                             N,
                             hidden_dim,
                             block,
                             rank,
                             dbuffer_list,
                             data_offset,
                             flag_color,
                             data_size_per_phase);
        block += grid;
        flag_color++;
    }
    if(threadIdx.x == 0 && threadIdx.y == 0)
        d_flag_color[blockIdx.x] = flag_color;
}

#define TWOSHOT_DISPATCH(__codec)                                             \
    if(world_size == 2)                                                       \
    {                                                                         \
        using LineCodec       = __codec<T, 2>;                                \
        using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>), \
                           dim3(grid),                                        \
                           dim3(kBlockTwoShot),                               \
                           0,                                                 \
                           stream,                                            \
                           A,                                                 \
                           B,                                                 \
                           N,                                                 \
                           num_blocks,                                        \
                           rank,                                              \
                           dbuffer_list,                                      \
                           data_offset,                                       \
                           d_flag_color,                                      \
                           this->data_size_per_phase);                        \
    }                                                                         \
    else if(world_size == 4)                                                  \
    {                                                                         \
        using LineCodec       = __codec<T, 4>;                                \
        using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>), \
                           dim3(grid),                                        \
                           dim3(kBlockTwoShot),                               \
                           0,                                                 \
                           stream,                                            \
                           A,                                                 \
                           B,                                                 \
                           N,                                                 \
                           num_blocks,                                        \
                           rank,                                              \
                           dbuffer_list,                                      \
                           data_offset,                                       \
                           d_flag_color,                                      \
                           this->data_size_per_phase);                        \
    }                                                                         \
    else if(world_size == 8)                                                  \
    {                                                                         \
        using LineCodec       = __codec<T, 8>;                                \
        using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>), \
                           dim3(grid),                                        \
                           dim3(kBlockTwoShot),                               \
                           0,                                                 \
                           stream,                                            \
                           A,                                                 \
                           B,                                                 \
                           N,                                                 \
                           num_blocks,                                        \
                           rank,                                              \
                           dbuffer_list,                                      \
                           data_offset,                                       \
                           d_flag_color,                                      \
                           this->data_size_per_phase);                        \
    }

#define TWOSHOT_RMSNORM_DISPATCH(__codec)                                                   \
    if(world_size == 2)                                                                     \
    {                                                                                       \
        using LineCodec       = __codec<CommT, 2>;                                          \
        using AllReduceKernel = AllReduceTwoshotRMSNorm<T, CommT, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_rmsnorm_prototype_twoshot<AllReduceKernel, T>),       \
                           dim3(grid),                                                      \
                           dim3(kBlockTwoShot),                                             \
                           0,                                                               \
                           stream,                                                          \
                           A,                                                               \
                           residual_inp,                                                    \
                           residual_out,                                                    \
                           B,                                                               \
                           weight,                                                          \
                           eps,                                                             \
                           N,                                                               \
                           hidden_dim,                                                      \
                           num_blocks,                                                      \
                           rank,                                                            \
                           dbuffer_list,                                                    \
                           data_offset,                                                     \
                           d_flag_color,                                                    \
                           this->data_size_per_phase);                                      \
    }                                                                                       \
    else if(world_size == 4)                                                                \
    {                                                                                       \
        using LineCodec       = __codec<CommT, 4>;                                          \
        using AllReduceKernel = AllReduceTwoshotRMSNorm<T, CommT, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_rmsnorm_prototype_twoshot<AllReduceKernel, T>),       \
                           dim3(grid),                                                      \
                           dim3(kBlockTwoShot),                                             \
                           0,                                                               \
                           stream,                                                          \
                           A,                                                               \
                           residual_inp,                                                    \
                           residual_out,                                                    \
                           B,                                                               \
                           weight,                                                          \
                           eps,                                                             \
                           N,                                                               \
                           hidden_dim,                                                      \
                           num_blocks,                                                      \
                           rank,                                                            \
                           dbuffer_list,                                                    \
                           data_offset,                                                     \
                           d_flag_color,                                                    \
                           this->data_size_per_phase);                                      \
    }                                                                                       \
    else if(world_size == 8)                                                                \
    {                                                                                       \
        using LineCodec       = __codec<CommT, 8>;                                          \
        using AllReduceKernel = AllReduceTwoshotRMSNorm<T, CommT, LineCodec, cast_bf2half>; \
        hipLaunchKernelGGL((allreduce_rmsnorm_prototype_twoshot<AllReduceKernel, T>),       \
                           dim3(grid),                                                      \
                           dim3(kBlockTwoShot),                                             \
                           0,                                                               \
                           stream,                                                          \
                           A,                                                               \
                           residual_inp,                                                    \
                           residual_out,                                                    \
                           B,                                                               \
                           weight,                                                          \
                           eps,                                                             \
                           N,                                                               \
                           hidden_dim,                                                      \
                           num_blocks,                                                      \
                           rank,                                                            \
                           dbuffer_list,                                                    \
                           data_offset,                                                     \
                           d_flag_color,                                                    \
                           this->data_size_per_phase);                                      \
    }

// INT3 only retains good performance on TP2 (world_size == 2). On TP4/TP8 the
// 3-bit codec's pack/unpack overhead outweighs the reduced communication
// volume, so INT3 is restricted to a TP2-only dispatch here.
#define TWOSHOT_DISPATCH_TP2_ONLY(__codec)                                                 \
    if(world_size == 2)                                                                    \
    {                                                                                      \
        using LineCodec       = __codec<T, 2>;                                             \
        using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;              \
        hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),              \
                           dim3(grid),                                                     \
                           dim3(kBlockTwoShot),                                            \
                           0,                                                              \
                           stream,                                                         \
                           A,                                                              \
                           B,                                                              \
                           N,                                                              \
                           num_blocks,                                                     \
                           rank,                                                           \
                           dbuffer_list,                                                   \
                           data_offset,                                                    \
                           d_flag_color,                                                   \
                           this->data_size_per_phase);                                     \
    }                                                                                      \
    else                                                                                   \
    {                                                                                      \
        throw std::runtime_error("INT3 quick all-reduce is only supported for world_size " \
                                 "== 2 (TP2); use INT4/NONE for larger world sizes.");     \
    }

enum QuickReduceQuantLevel
{
    F16  = 0,
    FP8  = 1,
    INT6 = 2,
    INT4 = 3,
    INT3 = 4,
};

inline int quick_reduce_validate_quant_level(int64_t quant_level)
{
    if(quant_level < static_cast<int64_t>(QuickReduceQuantLevel::F16) ||
       quant_level > static_cast<int64_t>(QuickReduceQuantLevel::INT3))
        throw std::invalid_argument("invalid QuickReduce quantization level");
    return static_cast<int>(quant_level);
}

} // namespace aiter

#include "quick_all_reduce_gfx1250.cuh"
#include "quick_all_reduce_mesh.cuh"

namespace aiter {

struct DeviceComms
{
    // Max problem size is 2GB (in bytes) or half of uint32_t max value.
    static constexpr int64_t kAbsoluteMaxProblemSize =
        static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    int64_t kMaxProblemSize        = kAbsoluteMaxProblemSize;
    int64_t data_size_per_phase    = 0;
    int64_t pull_q4_size_per_phase = 0;

    // Max TP-8
    static int constexpr kMaxWorldSize = 8;

    bool initialized          = false;
    uint32_t* d_flag_color    = nullptr;
    uint32_t* d_pull_q4_epoch = nullptr;
    int world_size;
    int rank;

    uint8_t* dbuffer       = nullptr;
    uint8_t** dbuffer_list = nullptr;
    hipIpcMemHandle_t buffer_ipc_handle;
    std::vector<hipIpcMemHandle_t> all_buffer_ipc_handles;
    std::vector<uint8_t*> buffer_list;
    uint32_t data_offset;
    // A PullQ4 communicator is bound to INT4 and sizes its data region for the
    // PullQ4 layout only, so it rejects every legacy two-shot route.
    bool use_pull_q4 = false;
    // INT4 bf16 payloads cast to fp16 run the mesh schedule (quick_all_reduce_mesh.cuh), with
    // one inbox and one colour array per configuration in a region after the data buffer.
    // These members stay last: quick_reduce_scatter.cu reads this struct through this header.
    bool use_mesh       = false;
    int64_t mesh_offset = 0;
    std::vector<qr_mesh::Config> mesh_cfgs;

    // Calls on one DeviceComms must be submitted in identical order on one
    // stream on every rank. Concurrent streams share epochs and payload slots.
    DeviceComms() : initialized(false), world_size(1), rank(0) {}
    ~DeviceComms() noexcept { destroy(); }

    void init(int world_size,
              int rank,
              std::optional<int64_t> max_problem_size = std::nullopt,
              std::optional<int64_t> quant_level      = std::nullopt)
    {
        destroy();
        this->world_size = world_size;
        this->rank       = rank;
        kMaxProblemSize  = kAbsoluteMaxProblemSize;
        const int configured_quant_level =
            quant_level.has_value() ? quick_reduce_validate_quant_level(quant_level.value()) : -1;
        if(max_problem_size.has_value() && max_problem_size.value() > 0)
        {
            if(max_problem_size.value() > kAbsoluteMaxProblemSize)
                throw std::invalid_argument("QuickReduce max problem size exceeds 2 GiB");
            this->kMaxProblemSize = max_problem_size.value();
        }
        data_size_per_phase    = quick_reduce_data_size_per_phase(this->kMaxProblemSize);
        pull_q4_size_per_phase = quick_reduce_pull_q4_size_per_phase(this->kMaxProblemSize);
        hipDeviceProp_t prop{};
        int device = 0;
        HIP_CHECK(hipGetDevice(&device));
        HIP_CHECK(hipGetDeviceProperties(&prop, device));
        use_pull_q4 = quick_reduce_use_pull_q4(prop, world_size, configured_quant_level);
        // Legacy communicators size the data region for the worst case, the F16
        // two-stage buffer; PullQ4 communicators use the compact PullQ4 layout.
        uint32_t flags_buffer_size = 2 * world_size * kMaxNumBlocks * sizeof(uint32_t);
        int64_t data_buffer_size   = use_pull_q4
                                         ? quick_reduce_pull_q4_buffer_size(this->kMaxProblemSize)
                                         : quick_reduce_data_buffer_size(this->kMaxProblemSize);
        int64_t total_buffer_size  = flags_buffer_size + data_buffer_size;
        data_offset                = flags_buffer_size;

        // Every rank derives the same mesh grids: the persistent blocks pair by index.
        use_mesh           = !use_pull_q4 && qr_mesh::enabled_for(prop, world_size);
        int64_t mesh_bytes = 0;
        if(use_mesh)
        {
            mesh_cfgs = qr_mesh::build_configs(world_size, prop.multiProcessorCount);
            if(mesh_cfgs.empty())
            {
                std::fprintf(stderr,
                             "QuickReduce: no usable INT4 mesh ladder, using the legacy kernel\n");
                use_mesh = false;
            }
            else
                mesh_bytes = mesh_cfgs.back().region_offset +
                             divceil(mesh_cfgs.back().region_bytes, 256) * 256;
        }
        mesh_offset = divceil(total_buffer_size, 256) * 256;
        if(use_mesh)
            total_buffer_size = mesh_offset + mesh_bytes;

        HIP_CHECK(
            hipExtMallocWithFlags((void**)&dbuffer, total_buffer_size, hipDeviceMallocUncached));

        // Clear the flags buffer.
        HIP_CHECK(hipMemset(dbuffer, 0, flags_buffer_size));
        if(use_mesh)
        {
            // Colours start at 1, so a zeroed colour sector reads as unpublished.
            HIP_CHECK(hipMemset(dbuffer + mesh_offset, 0, mesh_bytes));
            for(qr_mesh::Config& c : mesh_cfgs)
            {
                std::vector<uint32_t> const ones(c.grid, 1u);
                HIP_CHECK(hipMalloc(&c.colors, c.grid * sizeof(uint32_t)));
                HIP_CHECK(hipMemcpy(
                    c.colors, ones.data(), c.grid * sizeof(uint32_t), hipMemcpyHostToDevice));
            }
        }
        if(use_pull_q4)
        {
            HIP_CHECK(hipMemset(dbuffer + data_offset +
                                    quick_reduce_pull_q4_flags_offset(this->kMaxProblemSize),
                                0,
                                2 * sizeof(uint32_t)));
            HIP_CHECK(hipMalloc(&d_pull_q4_epoch, sizeof(uint32_t)));
            HIP_CHECK(hipMemset(d_pull_q4_epoch, 0, sizeof(uint32_t)));
        }

        // Per-block flag color counter (device-side; see kernel). Init to 1,
        // since 0 would collide with the just-memset'd flags buffer.
        HIP_CHECK(hipMalloc(&d_flag_color, kMaxNumBlocks * sizeof(uint32_t)));
        {
            std::vector<uint32_t> init_color(kMaxNumBlocks, 1u);
            HIP_CHECK(hipMemcpy(d_flag_color,
                                init_color.data(),
                                kMaxNumBlocks * sizeof(uint32_t),
                                hipMemcpyHostToDevice));
        }

        // Device-side list of IPC buffers.
        buffer_list.resize(world_size);
        HIP_CHECK(hipMalloc(&dbuffer_list, world_size * sizeof(uint8_t*)));

        // Create IPC handles for rank's communication buffer.
        all_buffer_ipc_handles.resize(world_size);
        HIP_CHECK(hipIpcGetMemHandle(&buffer_ipc_handle, dbuffer));

        initialized = true;
    }

    int get_world_size() { return world_size; }
    int get_rank() { return rank; }
    bool status() { return initialized; }
    hipIpcMemHandle_t const get_handle() { return buffer_ipc_handle; }

    static void cleanup_hip(hipError_t error, const char* operation) noexcept
    {
        if(error != hipSuccess)
            std::fprintf(stderr,
                         "QuickReduce cleanup failed during %s: %s\n",
                         operation,
                         hipGetErrorString(error));
    }

    void destroy() noexcept
    {
        // Freed unconditionally: it is allocated before `initialized` is set,
        // so a HIP failure mid-init must not leak it. (Self-guarded: nullptr
        // until allocated, reset after free.)
        if(d_flag_color)
        {
            cleanup_hip(hipFree(d_flag_color), "hipFree(d_flag_color)");
            d_flag_color = nullptr;
        }
        if(d_pull_q4_epoch)
        {
            cleanup_hip(hipFree(d_pull_q4_epoch), "hipFree(d_pull_q4_epoch)");
            d_pull_q4_epoch = nullptr;
        }
        for(qr_mesh::Config& c : mesh_cfgs)
            if(c.colors)
                cleanup_hip(hipFree(c.colors), "hipFree(mesh colors)");
        mesh_cfgs.clear();
        use_mesh = false;
        if(initialized)
        {
            for(int i = 0; i < world_size; i++)
            {
                if(i != rank && i < static_cast<int>(buffer_list.size()) && buffer_list[i])
                {
                    cleanup_hip(hipIpcCloseMemHandle(buffer_list[i]), "hipIpcCloseMemHandle(peer)");
                    buffer_list[i] = nullptr;
                }
            }
        }
        if(dbuffer_list)
        {
            cleanup_hip(hipFree(dbuffer_list), "hipFree(dbuffer_list)");
            dbuffer_list = nullptr;
        }
        if(dbuffer)
            cleanup_hip(hipFree(dbuffer), "hipFree(dbuffer)");
        initialized = false;
        dbuffer     = nullptr;
        buffer_list.clear();
    }

    void open_ipc_handles(std::vector<hipIpcMemHandle_t> const& ipc_handles)
    {
        assert(ipc_handles.size() == all_buffer_ipc_handles.size());
        for(int i = 0; i < world_size; i++)
        {
            all_buffer_ipc_handles[i] = ipc_handles[i];
        }

        // Open device memory access to the IPC communication buffers.
        // Note: For our own rank, we do not need to open a handle.
        for(int i = 0; i < world_size; i++)
        {
            if(i != rank)
            {
                HIP_CHECK(hipIpcOpenMemHandle((void**)&buffer_list[i],
                                              all_buffer_ipc_handles[i],
                                              hipIpcMemLazyEnablePeerAccess));
            }
            else
            {
                buffer_list[i] = dbuffer;
            }
        }

        HIP_CHECK(hipMemcpy(dbuffer_list,
                            buffer_list.data(),
                            world_size * sizeof(uint8_t*),
                            hipMemcpyHostToDevice));
    }

    template <typename T, bool cast_bf2half>
    void allreduce(T const* A, T* B, uint32_t N, int quant_level, hipStream_t stream)
    {
        if(world_size != 2 && world_size != 4 && world_size != 8)
        {
            throw std::runtime_error("All Reduce not supported for world_size = " +
                                     std::to_string(world_size));
        }

        // Configuration.
        uint32_t msg_size   = N * sizeof(T);
        uint32_t num_blocks = divceil(msg_size, kTileSize);
        uint32_t grid       = min(kMaxNumBlocks, num_blocks);
        auto quant_level_   = static_cast<QuickReduceQuantLevel>(quant_level);
        if(use_pull_q4)
        {
            if(quant_level_ != QuickReduceQuantLevel::INT4)
                throw std::runtime_error(
                    "PullQ4 communicator cannot mix legacy QuickReduce payload routes");
            // Production routes BF16 through the FP16 codec; other input
            // combinations are not instantiated for PullQ4.
            if constexpr(std::is_same<T, half>::value && cast_bf2half)
            {
                quick_reduce_dispatch_pull_q4<T, cast_bf2half>(world_size,
                                                               A,
                                                               B,
                                                               N,
                                                               num_blocks,
                                                               grid,
                                                               rank,
                                                               dbuffer_list,
                                                               data_offset,
                                                               d_pull_q4_epoch,
                                                               pull_q4_size_per_phase,
                                                               stream);
                HIP_CHECK(hipGetLastError());
                return;
            }
            else
            {
                throw std::runtime_error(
                    "PullQ4 communicator requires BF16 input with BF16-to-FP16 casting");
            }
        }
        if constexpr(std::is_same<T, half>::value && cast_bf2half)
        {
            if(use_mesh && quant_level_ == QuickReduceQuantLevel::INT4 &&
               reinterpret_cast<uintptr_t>(A) % 16 == 0 && reinterpret_cast<uintptr_t>(B) % 16 == 0)
            {
                mesh_allreduce(A, B, msg_size, stream);
                HIP_CHECK(hipGetLastError());
                return;
            }
        }
        switch(quant_level_)
        {
        case QuickReduceQuantLevel::FP8: TWOSHOT_DISPATCH(CodecFP8) break;
        case QuickReduceQuantLevel::INT6: TWOSHOT_DISPATCH(CodecQ6) break;
        case QuickReduceQuantLevel::INT4: TWOSHOT_DISPATCH(CodecQ4) break;
        case QuickReduceQuantLevel::INT3: TWOSHOT_DISPATCH_TP2_ONLY(CodecQ3) break;
        default: TWOSHOT_DISPATCH(CodecFP) break;
        }
        HIP_CHECK(hipGetLastError());
        // flag color advances on-device now (see kernel), no host rotation.
    }

    void mesh_allreduce(void const* A, void* B, uint32_t nbytes, hipStream_t stream)
    {
        qr_mesh::Config const& c = mesh_cfgs[qr_mesh::select_config(mesh_cfgs, nbytes)];
        qr_mesh::KernelArgs a{};
        a.inp       = A;
        a.out       = B;
        a.nbytes    = nbytes;
        a.num_tiles = qr_mesh::units(c, nbytes);
        a.grid      = c.grid;
        a.colors    = c.colors;
        for(int r = 0; r < world_size; r++)
            a.inbox[r] = buffer_list[r] + mesh_offset + c.region_offset;
#ifdef QR_MESH_TRACE
        a.trace = qr_mesh::g_trace;
#endif
        uint32_t const grid_x = std::min<uint32_t>(a.num_tiles, c.grid);
        qr_mesh::launch(world_size, rank, c, a, grid_x, stream);
    }

    template <typename T, typename CommT = T, bool cast_bf2half = false>
    void allreduce_rmsnorm(T const* A,
                           T const* residual_inp,
                           T* residual_out,
                           T* B,
                           T const* weight,
                           float eps,
                           uint32_t N,
                           uint32_t hidden_dim,
                           int quant_level,
                           hipStream_t stream)
    {
        if(use_pull_q4)
            throw std::runtime_error(
                "PullQ4 communicator does not support the legacy fused RMSNorm route");
        if(world_size != 2 && world_size != 4 && world_size != 8)
        {
            throw std::runtime_error("All Reduce not supported for world_size = " +
                                     std::to_string(world_size));
        }
        uint32_t row_bytes = hidden_dim * sizeof(T);
        if(row_bytes == 0 || row_bytes > kTileSize || kTileSize % row_bytes != 0)
        {
            throw std::runtime_error(
                "QR fused RMSNorm requires hidden_dim * element_size to divide " +
                std::to_string(kTileSize));
        }
        if(N % hidden_dim != 0)
        {
            throw std::runtime_error("QR fused RMSNorm requires numel divisible by hidden_dim");
        }

        uint32_t msg_size   = N * sizeof(T);
        uint32_t num_blocks = divceil(msg_size, kTileSize);
        uint32_t grid       = min(kMaxNumBlocks, num_blocks);
        auto quant_level_   = static_cast<QuickReduceQuantLevel>(quant_level);
        if(quant_level_ == QuickReduceQuantLevel::INT3)
            throw std::runtime_error("QuickReduce fused RMSNorm does not support INT3");
        switch(quant_level_)
        {
        case QuickReduceQuantLevel::FP8: TWOSHOT_RMSNORM_DISPATCH(CodecFP8) break;
        case QuickReduceQuantLevel::INT6: TWOSHOT_RMSNORM_DISPATCH(CodecQ6) break;
        case QuickReduceQuantLevel::INT4: TWOSHOT_RMSNORM_DISPATCH(CodecQ4) break;
        default: TWOSHOT_RMSNORM_DISPATCH(CodecFP) break;
        }
        HIP_CHECK(hipGetLastError());
        // flag color advances on-device now (see kernel), no host rotation.
    }
};

} // namespace aiter
