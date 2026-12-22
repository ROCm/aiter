// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_hip_common.h"
#include "mla_decode_a8w8_flat_32mx4_64nx1.hpp"

namespace opus_mla_h96 {

using Args          = opus_mla_decode_a8w8_flat_kargs;
constexpr int heads = 96;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
using namespace opus_mla_flat;

struct Split
{
    int row, start, size, tiles, count;
};

// One query per sequence: every key of the planned range is visible.
__device__ inline Split split(const Args& a)
{
    const int b     = blockIdx.y;
    const int q0    = a.q_indptr[b];
    const int row   = a.q_indptr[b + 1] == q0 ? -1 : (q0 - a.q_indptr[0]) * heads;
    const int2 kv   = single_query_range(a, b);
    const int nt    = (kv.y + KT - 1) / KT;
    const int width = max(4, (nt + a.splits - 1) / a.splits);
    return {row, kv.x, kv.y, width, (nt + width - 1) / width};
}

// All four waves issue KV DMAs. The fourth must join the same nt-1 barriers
// as the three compute waves; the final PV does not need another refill.
__device__ __forceinline__ void compute(const Args& a,
                                        const Ctx& c,
                                        const Bufs& bf,
                                        const Item& it,
                                        const Rows& rows,
                                        const i32x8 (&q)[9])
{
    f32x16 o[16] = {};
    float m = NEG_INF, l = 0;
    wait_vmcnt_barrier<DMA_PER_WAVE>();
    if(c.w == 3)
    {
        f32x16 s[2][2];
        i32x8 pre[PF]{};
        Ring rg{slot_addr(c, 0), slot_addr(c, 1), slot_addr(c, 2), slot_addr(c, 3), {}};
        for(int i = 0; i + 1 < it.nt; ++i)
            iteration<false, true>(c, bf, it, q, s[0], s[1], o, m, l, pre, rg, i);
        return;
    }
    single_item(c, bf, it, rows, q, o, m, l);
    o_settle(o);

    const float sum = permlane32_sum(l);
    store_stripes(static_cast<u32x4*>(a.o_accum) + (rows.pslot * heads + c.w * 32) * 64 + c.lane,
                  o);
    if(c.g == 0)
        static_cast<f32x2*>(a.lse_accum)[rows.pslot * heads + c.w * 32 + c.m] = f32x2{m, sum};
}

static __global__ __launch_bounds__(256, 1) void stage(Args a)
{
    __shared__ __attribute__((aligned(1024))) uint8_t lds[LDS_BYTES];
    const float qs = readfirstlane_f32(*static_cast<const float*>(a.q_scale_ptr));
    const float ks = readfirstlane_f32(*static_cast<const float*>(a.kv_scale_ptr));
    const Split s  = split(a);
    const int p    = blockIdx.x;
    if(p == 0 && threadIdx.x == 0)
        reinterpret_cast<int2*>(a.units)[blockIdx.y] = int2{s.row, s.count};
    if(p >= s.count || s.row < 0)
        return;
    const int offset = p * s.tiles * KT;
    const int len    = min(s.size - offset, s.tiles * KT);
    const Ctx c      = make_context(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds)));
    Item it{};
    it.kv_s    = s.start + offset;
    it.len     = len;
    it.nt      = (len + KT - 1) / KT;
    it.last    = it.kv_s + len - 1;
    it.kvn0    = it.kv_s;
    it.lastn   = it.last;
    it.bound_g = len - 1 - c.g;
    it.scale   = readfirstlane_f32(a.softmax_scale * 1.44269504089f * qs * ks);
    Rows rows{int(blockIdx.y), s.row, heads, int(blockIdx.y) * a.splits + p, len / KT};

    const Bufs bf = make_buffers(a);
    // Fetch the initial page numbers directly into registers, alongside Q.
    const int token = (c.pofs - int(c.idxw)) / 4;
    int pages[3];
#pragma unroll
    for(int t = 0; t < 3; ++t)
        pages[t] = a.kv_indices[min(it.kv_s + t * KT + token, it.last)];
    __builtin_amdgcn_sched_barrier(0);
    i32x8 q[9];
    if(c.w < 3)
        load_csr_q(a, c, rows, it, q);
    issue_idx(c, bf, it, 3, slot_addr(c, 3));
    issue_idx(c, bf, it, 4, slot_addr(c, 4));
#pragma unroll
    for(int t = 0; t < 3; ++t)
    {
        const uint32_t dst = dma_dst(c, slot_addr(c, t));
        const int vo       = page_vo(c, pages[t]);
#pragma unroll
        for(int j = 0; j < DMA_PER_WAVE; ++j)
            dma_kv_rt(dst, j, vo, bf.kv_rsrc);
    }
    compute(a, c, bf, it, rows, q);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

// Each wave writes 1/G of one packed stripe. G independent subgroups load
// partials concurrently; the final reduction crosses subgroups with shuffles.
template <int G, int R>
__device__ __forceinline__ void merge_rows(const Args& a, int row0, int count)
{
    constexpr int width  = 64 / G;
    const int lane       = threadIdx.x;
    const int stripe     = blockIdx.x / G;
    const int vec        = (blockIdx.x % G) * width + lane % width;
    const int head       = (stripe & ~31) + (vec & 31);
    const int row        = row0 + head;
    const int base       = int(blockIdx.y) * a.splits;
    const int column     = (stripe & 31) * 16 + (vec >> 5) * 4;
    auto* out            = static_cast<u32x2*>(a.out_ptr) + row * 128 + column / 4;
    auto* lse            = static_cast<float*>(a.lse_ptr) + row;
    const bool lse_owner = (stripe & 31) == 0 && vec < 32;
    if(count == 0)
    {
        if(lane < width)
        {
            out[0] = {};
            out[2] = {};
            if(lse_owner)
                *lse = NEG_INF;
        }
        return;
    }

    // Issue all fragment and statistic loads before consuming the first one.
    float descale = *static_cast<const float*>(a.kv_scale_ptr);
    f32x2 ml[R];
    u32x4 raw[R];
#pragma unroll
    for(int i = 0; i < R; ++i)
    {
        const int p    = G * i + lane / width;
        const int slot = base + min(p, count - 1);
        ml[i]          = static_cast<const f32x2*>(a.lse_accum)[slot * heads + head];
        raw[i]         = static_cast<const u32x4*>(a.o_accum)[(slot * heads + stripe) * 64 + vec];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(descale));
    float l[R];
#pragma unroll
    for(int i = 0; i < R; ++i)
        l[i] = G * i + lane / width < count ? ml[i][0] : -1.0e30f;
    float m = l[0];
#pragma unroll
    for(int i = 1; i < R; ++i)
        m = fmaxf(m, l[i]);
#pragma unroll
    for(int hop = width; hop < 64; hop *= 2)
        m = fmaxf(m, __shfl_xor(m, hop));
    float acc[8] = {}, sum = 0;
#pragma unroll
    for(int i = 0; i < R; ++i)
    {
        const float w = __builtin_amdgcn_exp2f(l[i] - m);
        sum += w * ml[i][1];
#pragma unroll
        for(int j = 0; j < 4; ++j)
        {
            acc[2 * j] += __uint_as_float(raw[i][j] << 16) * w;
            acc[2 * j + 1] += __uint_as_float(raw[i][j] & 0xffff0000u) * w;
        }
    }
#pragma unroll
    for(int hop = width; hop < 64; hop *= 2)
    {
        sum += __shfl_xor(sum, hop);
#pragma unroll
        for(int j = 0; j < 8; ++j)
            acc[j] += __shfl_xor(acc[j], hop);
    }
    if(lane < width)
    {
        const float norm = descale / sum;
        u32x4 packed;
#pragma unroll
        for(int j = 0; j < 4; ++j)
            packed[j] = pk_bf16(acc[j * 2] * norm, acc[j * 2 + 1] * norm);
        out[0] = u32x2{packed[0], packed[1]};
        out[2] = u32x2{packed[2], packed[3]};
        if(lse_owner)
            *lse = (m + __builtin_log2f(sum)) * 0.69314718056f;
    }
}

template <int G, int R>
__global__ __launch_bounds__(64) void merge(Args a)
{
    const int2 unit = reinterpret_cast<const int2*>(a.units)[blockIdx.y];
    if(unit.x < 0)
        return;
    if(unit.y <= 16)
        merge_rows<G, 16 / G>(a, unit.x, unit.y);
    else
        merge_rows<G, R>(a, unit.x, unit.y);
}
#else
static __global__ void stage(Args) {}
template <int G, int R>
__global__ void merge(Args)
{
}
#endif

inline void launch(const Args& a, hipStream_t stream)
{
    const int batch = a.batch_size;
    stage<<<dim3(a.splits, batch), 256, 0, stream>>>(a);
    HIP_CALL(hipGetLastError());
    if(a.splits > 64)
        merge<8, 10><<<dim3(heads * 8, batch), 64, 0, stream>>>(a);
    else if(a.splits > 48)
        merge<8, 8><<<dim3(heads * 8, batch), 64, 0, stream>>>(a);
    else
        merge<4, 12><<<dim3(heads * 4, batch), 64, 0, stream>>>(a);
}

} // namespace opus_mla_h96
