// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// One decode token's MoE of DeepSeek-V4.1-Flash at TP4 on gfx942: 385 experts (the shared one
// last), 7 routes, hidden 5120, intermediate 576, per-channel FP8 weights in
// shuffle_weight(16, 16) layout, as the FlyDSL batch-1 kernels read them.
//
// gate-up: the bf16 token splits losslessly into two FP8 halves with one power-of-two scale S,
//   x / S = hi + lo / 16 (amax / S in (120, 240]), and both halves ride one
//   v_mfma_f32_16x16x32_fp8_fp8 (even B columns hi, odd lo). fp8 x fp8 products are exact in
//   fp32, so g and u differ from the FP8-to-bf16 path only in fp32 summation order. Epilogue as
//   FlyDSL's: act = bf16(silu(min(g, L)) * clamp(u, -L, L)). One workgroup per 16 rows of one
//   route; 4 waves take K quarters through a 16-deep register ring.
// down: one workgroup per two 16-row output tiles, wave w = route w. Each route's term is
//   rounded to bf16 as FlyDSL rounds it, then the seven terms are summed in route order in fp32
//   and rounded once. No atomics and no zero-fill: every run writes the same bits.

#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "moe_decode_v41_gfx942.h"

#include <cstdint>

namespace aiter {
namespace {

constexpr int kHidden = 5120, kInter = 576, kTopk = 7, kExperts = 385, kGateUp = 2 * kInter;
constexpr int kTiles = kHidden / 16;         // 16-row output tiles of the down
constexpr int kTilesPerWg = 2;               // of them a down workgroup
constexpr int kDownSteps = kInter / 64;      // 1 KB weight loads a down route
constexpr int kRing = 16;                    // gate-up loads in flight a wave

#if defined(__gfx942__)
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t bf16_rne(float f)
{
    const uint32_t u = __float_as_uint(f);
    if(f != f)
        return 0x7fffu;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ long pack2(uint32_t lo, uint32_t hi)
{
    return long((uint64_t(hi) << 32) | lo);
}

__device__ __forceinline__ void mfma8(f32x4& acc, const uint4 w, const uint4 x)
{
    acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(pack2(w.x, w.y), pack2(x.x, x.y), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(pack2(w.z, w.w), pack2(x.z, x.w), acc, 0, 0, 0);
}

__device__ __forceinline__ void spill(float* red, const f32x4 acc, int lane, int col)
{
    if((lane & 15) == col)
    {
#pragma unroll
        for(int q = 0; q < 4; ++q)
            red[4 * (lane >> 4) + q] = acc[q];
    }
}

template <int CTRL>
__device__ __forceinline__ float dpp_max(float x)
{
    return fmaxf(x,
                 __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), CTRL, 0xf, 0xf, true)));
}

__device__ __forceinline__ float wave_max(float x)
{
    x = dpp_max<0xb1>(x);
    x = dpp_max<0x4e>(x);
    x = dpp_max<0x124>(x);
    x = dpp_max<0x128>(x);
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x142, 0xa, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x143, 0xc, 0xf, false)));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
}

// The scale exponent s with amax / 2^s in (120, 240]: amax = m * 2^E, m in [1, 2), s = E - 7, or
// E - 6 when m > 1.875.
__device__ __forceinline__ int scale_exp(float amax)
{
    const uint32_t u = __float_as_uint(amax);
    const int e      = int((u >> 23) & 0xffu) - 127;
    return e - 7 + ((u & 0x7fffffu) > (7u << 20) ? 1 : 0);
}

__device__ __forceinline__ float pow2(int s) { return __uint_as_float(uint32_t(s + 127) << 23); }

__device__ __forceinline__ float bmax8(const uint4 v)
{
    const uint32_t q[4] = {v.x, v.y, v.z, v.w};
    float m             = 0.f;
#pragma unroll
    for(int r = 0; r < 4; ++r)
        m = fmaxf(m, fmaxf(fabsf(__uint_as_float(q[r] << 16)), fabsf(__uint_as_float(q[r] & 0xffff0000u))));
    return m;
}

// 8 bf16 of x / S -> 8 hi and 8 lo FP8 bytes, both RNE as v_cvt_pk_fp8_f32 rounds.
__device__ __forceinline__ void split8(const uint4 v, float inv, uint2& hi, uint2& lo)
{
    const uint32_t e[4] = {v.x, v.y, v.z, v.w};
    uint32_t h[2] = {0u, 0u}, l[2] = {0u, 0u};
#pragma unroll
    for(int q = 0; q < 4; ++q)
    {
        const float a = __uint_as_float(e[q] << 16) * inv, b = __uint_as_float(e[q] & 0xffff0000u) * inv;
        const uint32_t hp = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
        const float ha    = __builtin_amdgcn_cvt_f32_fp8(int(hp), 0);
        const float hb    = __builtin_amdgcn_cvt_f32_fp8(int(hp), 1);
        const uint32_t lp = __builtin_amdgcn_cvt_pk_fp8_f32((a - ha) * 16.f, (b - hb) * 16.f, 0u, false);
        h[q >> 1] |= (hp & 0xffffu) << ((q & 1) ? 16 : 0);
        l[q >> 1] |= (lp & 0xffffu) << ((q & 1) ? 16 : 0);
    }
    hi = make_uint2(h[0], h[1]);
    lo = make_uint2(l[0], l[1]);
}
#endif

// grid (kInter / 16, kTopk) x 256: rows 16 j .. 16 j + 15 of the gate and of the up of route y.
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 4))) void moe_batch1_gateup_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* w1,
    const float* __restrict__ s1,
    const int* __restrict__ ids,
    const int* __restrict__ count,
    bool has_count,
    uint16_t* __restrict__ act,
    float limit)
{
#if defined(__gfx942__)
    constexpr int KW = kHidden / 4, NS = KW / 64, NL = 2 * NS, XV = KW / 8; // 160 uint4 of x a wave
    __shared__ __attribute__((aligned(16))) uint8_t xh[kHidden];
    __shared__ __attribute__((aligned(16))) uint8_t xlo[kHidden];
    __shared__ float amax_w[4];
    __shared__ float red[2][2][4][16];

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int g = lane >> 4, j = blockIdx.x, slot = blockIdx.y;
    const int e = ids[slot];
    // an inactive token's id is unspecified: no weight address is formed from it
    if(e < 0 || e >= kExperts || (has_count && *count <= 0))
        return;
    const int k0 = wave * KW;
    // the wave's x quarter: 160 uint4, lanes take 0..63, 64..127, 128..159
    const uint4* xb = reinterpret_cast<const uint4*>(x + k0);
    const uint4 x0 = xb[lane], x1 = xb[64 + lane], x2 = xb[min(128 + lane, XV - 1)];
    const float* sc = s1 + size_t(e) * kGateUp + 16 * j;
    const float scg = sc[lane & 15], scu = sc[kInter + (lane & 15)];
    __builtin_amdgcn_sched_barrier(0);
    const uint8_t* we = w1 + size_t(e) * kGateUp * kHidden;
    const uint4* pg = reinterpret_cast<const uint4*>(we + size_t(j) * 16 * kHidden + size_t(k0) * 16) + lane;
    const uint4* pu =
        reinterpret_cast<const uint4*>(we + size_t(kInter / 16 + j) * 16 * kHidden + size_t(k0) * 16) + lane;
    uint4 ring[kRing];
#pragma unroll
    for(int i = 0; i < kRing; ++i)
    {
        ring[i] = ((i & 1) ? pu : pg)[(i >> 1) * 64];
        __builtin_amdgcn_sched_barrier(0);
    }
    // amax over the token: each wave its quarter, then the workgroup through LDS
    float m = 0.f;
    {
        const uint4 v[3] = {x0, x1, x2};
#pragma unroll
        for(int t = 0; t < 3; ++t)
        {
            if(t == 2 && lane >= XV - 128)
                break;
            m = fmaxf(m, bmax8(v[t]));
        }
    }
    m = wave_max(m);
    if(lane == 0)
        amax_w[wave] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(amax_w[0], amax_w[1]), fmaxf(amax_w[2], amax_w[3]));
    const int s      = amax > 0.f ? scale_exp(amax) : 0;
    const float S = pow2(s), inv = pow2(-s);
    {
        uint2 h, l;
        split8(x0, inv, h, l);
        *reinterpret_cast<uint2*>(xh + k0 + lane * 8)  = h;
        *reinterpret_cast<uint2*>(xlo + k0 + lane * 8) = l;
        split8(x1, inv, h, l);
        *reinterpret_cast<uint2*>(xh + k0 + (64 + lane) * 8)  = h;
        *reinterpret_cast<uint2*>(xlo + k0 + (64 + lane) * 8) = l;
        if(lane < XV - 128)
        {
            split8(x2, inv, h, l);
            *reinterpret_cast<uint2*>(xh + k0 + (128 + lane) * 8)  = h;
            *reinterpret_cast<uint2*>(xlo + k0 + (128 + lane) * 8) = l;
        }
    }
    // each wave reads back only its own quarter (LDS is in order within a wave); even lanes
    // supply B's hi columns, odd lanes its lo columns
    const uint4* hp = reinterpret_cast<const uint4*>(((lane & 1) ? xlo : xh) + k0) + g;
    uint4 ha = hp[0], hn = {};

    f32x4 acc[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for(int i = 0; i < NL; ++i)
    {
        if((i & 1) == 0 && (i >> 1) + 1 < NS)
            hn = hp[((i >> 1) + 1) * 4];
        mfma8(acc[i & 1], ring[i % kRing], ha);
        __builtin_amdgcn_sched_barrier(0);
        if(i + kRing < NL)
            ring[i % kRing] = (((i + kRing) & 1) ? pu : pg)[((i + kRing) >> 1) * 64];
        __builtin_amdgcn_sched_barrier(0);
        if(i & 1)
            ha = hn;
    }
    spill(red[0][0][wave], acc[0], lane, 0);
    spill(red[0][1][wave], acc[0], lane, 1);
    spill(red[1][0][wave], acc[1], lane, 0);
    spill(red[1][1][wave], acc[1], lane, 1);
    __syncthreads();
    if(threadIdx.x < 16)
    {
        const int r    = threadIdx.x;
        const float gh = ((red[0][0][0][r] + red[0][0][1][r]) + red[0][0][2][r]) + red[0][0][3][r];
        const float gl = ((red[0][1][0][r] + red[0][1][1][r]) + red[0][1][2][r]) + red[0][1][3][r];
        const float uh = ((red[1][0][0][r] + red[1][0][1][r]) + red[1][0][2][r]) + red[1][0][3][r];
        const float ul = ((red[1][1][0][r] + red[1][1][1][r]) + red[1][1][2][r]) + red[1][1][3][r];
        const float sg = (gh + gl * 0.0625f) * S, su = (uh + ul * 0.0625f) * S;
        const float gg  = fminf(sg * scg, limit);
        const float uu  = fmaxf(fminf(su * scu, limit), -limit);
        const float tmp = __builtin_amdgcn_exp2f(gg * -1.4426950408889634f);
        const float h   = (gg * __builtin_amdgcn_rcpf(1.0f + tmp)) * uu;
        act[slot * kInter + 16 * j + r] = uint16_t(bf16_rne(h));
    }
#endif
}

// grid kTiles / kTilesPerWg x (kTopk x 64): wave s requests route s's activations, its id, then
// all of its weights and scales, splits its own activations into LDS and computes its terms; the
// workgroup then sums each output's seven terms in route order. count gates the terms only, so
// it stays off the id -> weight-address chain.
__global__ __launch_bounds__(kTopk * 64) __attribute__((amdgpu_waves_per_eu(4, 8))) void moe_batch1_down_kernel(
    const uint16_t* __restrict__ act,
    const uint8_t* w2,
    const float* __restrict__ s2,
    const int* __restrict__ ids,
    const float* __restrict__ tw,
    const int* __restrict__ count,
    bool has_count,
    uint16_t* __restrict__ out)
{
#if defined(__gfx942__)
    __shared__ __attribute__((aligned(16))) uint8_t ah[kTopk][kInter];
    __shared__ __attribute__((aligned(16))) uint8_t al[kTopk][kInter];
    __shared__ float terms[kTilesPerWg][kTopk][16];
    const int s = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63, g = lane >> 4;
    const int t0 = blockIdx.x * kTilesPerWg;
    const int nt = has_count ? __builtin_amdgcn_readfirstlane(*count) : 1;
    // this route's 576 activations: 72 uint4 (lanes 0..63, then 0..7)
    const uint4* a8 = reinterpret_cast<const uint4*>(act + s * kInter);
    const uint4 v0 = a8[lane], v1 = lane < kInter / 8 - 64 ? a8[64 + lane] : uint4{};
    const int e         = __builtin_amdgcn_readfirstlane(ids[s]);
    const bool in_range = (e >= 0) & (e < kExperts);
    const int ee        = in_range ? e : 0;
    const uint4* pw = reinterpret_cast<const uint4*>(w2 + (size_t(ee) * kHidden + 16 * t0) * kInter) + lane;
    uint4 r[kTilesPerWg][kDownSteps];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
#pragma unroll
        for(int st = 0; st < kDownSteps; ++st)
            r[i][st] = pw[i * kDownSteps * 64 + st * 64];
    float4 sc[kTilesPerWg];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
        sc[i] = *reinterpret_cast<const float4*>(s2 + size_t(ee) * kHidden + 16 * (t0 + i) + 4 * g);
    const float tws  = tw[s];
    const bool valid = in_range & (nt > 0);
    const float amax = wave_max(fmaxf(bmax8(v0), bmax8(v1)));
    const int sx     = amax > 0.f ? scale_exp(amax) : 0;
    const float S = pow2(sx), inv = pow2(-sx);
    {
        uint2 h, l;
        split8(v0, inv, h, l);
        *reinterpret_cast<uint2*>(&ah[s][lane * 8]) = h;
        *reinterpret_cast<uint2*>(&al[s][lane * 8]) = l;
        if(lane < kInter / 8 - 64)
        {
            split8(v1, inv, h, l);
            *reinterpret_cast<uint2*>(&ah[s][(64 + lane) * 8]) = h;
            *reinterpret_cast<uint2*>(&al[s][(64 + lane) * 8]) = l;
        }
    }
    // each wave reads back only its own row of ah / al (LDS is in order within a wave)
    const uint8_t* xs = (lane & 1) ? al[s] : ah[s];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
    {
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for(int st = 0; st < kDownSteps; ++st)
            mfma8(acc, r[i][st], *reinterpret_cast<const uint4*>(xs + st * 64 + g * 16));
        f32x4 lo;
#pragma unroll
        for(int q = 0; q < 4; ++q)
            lo[q] = __shfl_down(acc[q], 1);
        if((lane & 15) == 0)
        {
            const float scq[4] = {sc[i].x, sc[i].y, sc[i].z, sc[i].w};
#pragma unroll
            for(int q = 0; q < 4; ++q)
            {
                float v = 0.f;
                if(valid)
                    v = __uint_as_float(bf16_rne((((acc[q] + lo[q] * 0.0625f) * S) * scq[q]) * tws) << 16);
                terms[i][s][4 * g + q] = v;
            }
        }
    }
    __syncthreads();
    if(threadIdx.x < 16 * kTilesPerWg)
    {
        const int i = threadIdx.x >> 4, n = threadIdx.x & 15;
        float o     = 0.f;
#pragma unroll
        for(int q = 0; q < kTopk; ++q)
            o += terms[i][q][n];
        out[16 * (t0 + i) + n] = uint16_t(bf16_rne(o));
    }
#endif
}

// 2 to 16 tokens: the arithmetic above for every token and route, with each expert's weights read
// once for up to 8 of the tokens routed to it, in four launches.
// prep: workgroup t splits token t into xs [T][2][5120] (hi, lo) and xscale[t] = S, as the
//   batch-1 gate-up does; the last workgroup groups the routes (pair p = 7 t + r) by expert into
//   items of up to 8 pairs: grp = n, expert[i], start[i], count[i], the pairs by item, and a
//   valid flag per pair. Item order and pair order within an expert do not change any result.
// gate-up: persistent workgroups, each on 64 rows of one item at a time; B's column pair
//   (2 k, 2 k + 1) carries the item's k-th token's (hi, lo), so one MFMA chain serves its 8 tokens.
// down: one workgroup per 128 output columns of one item, wave w on 32 of them; each pair's term
//   is rounded to bf16 as the batch-1 down rounds it and stored in terms [7 T][5120].
// sum: each token's seven terms, in route order, in fp32, rounded once. Every token gets the
//   batch-1 kernels' bits.
constexpr int kSbMaxTokens = 16;
constexpr int kSbMaxPairs  = kSbMaxTokens * kTopk;
constexpr int kSbItem      = 8;  // tokens an item, one MFMA chain
constexpr int kSbDepth     = 8;  // gate-up B loads in flight
constexpr int kSbCols      = 128; // down columns a workgroup

__host__ __device__ constexpr int sb_exp(int i) { return 1 + i; }
__host__ __device__ constexpr int sb_start(int i) { return 1 + kSbMaxPairs + i; }
__host__ __device__ constexpr int sb_count(int i) { return 1 + 2 * kSbMaxPairs + i; }
__host__ __device__ constexpr int sb_pair(int i) { return 1 + 3 * kSbMaxPairs + i; }
__host__ __device__ constexpr int sb_valid(int p) { return 1 + 4 * kSbMaxPairs + p; }
constexpr int kSbGroupInts = 1 + 5 * kSbMaxPairs;

// grid T + 1 x 256
__global__ __launch_bounds__(256) void moe_smallbatch_prep_kernel(const uint16_t* __restrict__ x,
                                                                  const int* __restrict__ ids,
                                                                  const int* __restrict__ count,
                                                                  bool has_count,
                                                                  int ntok,
                                                                  uint8_t* __restrict__ xs,
                                                                  float* __restrict__ xscale,
                                                                  int* __restrict__ grp)
{
#if defined(__gfx942__)
    const int nt  = has_count ? min(max(*count, 0), ntok) : ntok;
    const int tid = threadIdx.x;
    if(int(blockIdx.x) < ntok)
    {
        const int t = blockIdx.x;
        if(t >= nt)
            return;
        constexpr int XV = kHidden / 8;
        __shared__ float amax_w[4];
        const uint4* xb = reinterpret_cast<const uint4*>(x + size_t(t) * kHidden);
        uint4 v[3];
        float m = 0.f;
#pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            const int k = tid + 256 * i;
            v[i]        = k < XV ? xb[k] : uint4{0u, 0u, 0u, 0u};
            m           = fmaxf(m, bmax8(v[i]));
        }
        m = wave_max(m);
        if((tid & 63) == 0)
            amax_w[tid >> 6] = m;
        __syncthreads();
        const float amax = fmaxf(fmaxf(amax_w[0], amax_w[1]), fmaxf(amax_w[2], amax_w[3]));
        const int s      = amax > 0.f ? scale_exp(amax) : 0;
        const float inv  = pow2(-s);
        uint8_t* hi      = xs + size_t(t) * 2 * kHidden;
#pragma unroll
        for(int i = 0; i < 3; ++i)
        {
            const int k = tid + 256 * i;
            if(k < XV)
            {
                uint2 h, l;
                split8(v[i], inv, h, l);
                *reinterpret_cast<uint2*>(hi + 8 * k)           = h;
                *reinterpret_cast<uint2*>(hi + kHidden + 8 * k) = l;
            }
        }
        if(tid == 0)
            xscale[t] = pow2(s);
        return;
    }
    __shared__ int cnt[kExperts];
    __shared__ int uid[kExperts];
    __shared__ int ue[kSbMaxPairs], uc[kSbMaxPairs], ustart[kSbMaxPairs], uitem[kSbMaxPairs];
    __shared__ int nu;
    const int np = ntok * kTopk;
    for(int i = tid; i < kExperts; i += 256)
        cnt[i] = 0;
    if(tid == 0)
        nu = 0;
    __syncthreads();
    int e = -1, pos = 0;
    if(tid < np)
    {
        const int id = ids[tid];
        if(tid / kTopk < nt && id >= 0 && id < kExperts)
        {
            e   = id;
            pos = atomicAdd(&cnt[e], 1);
        }
        grp[sb_valid(tid)] = e >= 0;
    }
    __syncthreads();
    if(e >= 0 && pos == 0)
    {
        const int u = atomicAdd(&nu, 1);
        uid[e]      = u;
        ue[u]       = e;
        uc[u]       = cnt[e];
    }
    __syncthreads();
    const int n = nu;
    if(tid < n)
    {
        int s = 0, it = 0;
        for(int v = 0; v < tid; ++v)
        {
            s += uc[v];
            it += (uc[v] + kSbItem - 1) / kSbItem;
        }
        ustart[tid] = s;
        uitem[tid]  = it;
        for(int k = 0; k * kSbItem < uc[tid]; ++k)
        {
            grp[sb_exp(it + k)]   = ue[tid];
            grp[sb_start(it + k)] = s + k * kSbItem;
            grp[sb_count(it + k)] = min(kSbItem, uc[tid] - k * kSbItem);
        }
        if(tid == n - 1)
            grp[0] = it + (uc[tid] + kSbItem - 1) / kSbItem;
    }
    if(tid == 0 && n == 0)
        grp[0] = 0;
    __syncthreads();
    if(e >= 0)
        grp[sb_pair(ustart[uid[e]] + pos)] = tid;
#endif
}

// Persistent gate-up: unit u is item u / JT's gate and up rows 16 RT (u % JT) .. + 16 RT - 1, RT
// 16-row tiles. One B load (the item's tokens) feeds the RT tiles' MFMAs; each tile's chain and the
// K-quarter sum run in the batch-1 order, so every act row has the batch-1 bits.
// A template on purpose: the same body as a plain kernel measured 1.5x slower.
template <int RT, int RING, int BD>
__device__ __forceinline__ void sb_gateup(const uint8_t* __restrict__ xs,
                                            const float* __restrict__ xscale,
                                            const uint8_t* w1,
                                            const float* __restrict__ s1,
                                            const int* __restrict__ grp,
                                            uint16_t* __restrict__ act,
                                            float limit)
{
#if defined(__gfx942__)
    constexpr int KW = kHidden / 4, NS = KW / 64, LPS = 2 * RT, NL = NS * LPS, JT = kInter / (16 * RT);
    __shared__ float red[2][4][16][16];
    const int nunits = grp[0] * JT;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int g = lane >> 4, col = lane & 15, k0 = wave * KW;
    const int tid = threadIdx.x, rr = tid & 15, kk = tid >> 4;
    for(int u = blockIdx.x; u < nunits; u += gridDim.x)
    {
        const int item = u / JT, jj = u % JT;
        const int e = grp[sb_exp(item)], st = grp[sb_start(item)], n = grp[sb_count(item)];
        const uint4* pa = reinterpret_cast<const uint4*>(w1 + size_t(e) * kGateUp * kHidden +
                                                         size_t(RT * jj) * 16 * kHidden + size_t(k0) * 16) +
                          lane;
        // stream q: tile q / 2, gate (even q) or up (odd q); a 16-row tile is kHidden uint4
        auto aload = [&](int i) {
            const int s = i / LPS, q = i % LPS;
            return pa[((q >> 1) + ((q & 1) ? kInter / 16 : 0)) * kHidden + s * 64];
        };
        uint4 ring[RING];
#pragma unroll
        for(int i = 0; i < RING; ++i)
        {
            ring[i] = aload(i);
            __builtin_amdgcn_sched_barrier(0);
        }
        // column col: the item's token col / 2, its hi (even col) or lo half; a column past n reads
        // token 0's and is never stored
        const int kb    = col >> 1;
        const int t     = grp[sb_pair(st + (kb < n ? kb : 0))] / kTopk;
        const uint4* bp = reinterpret_cast<const uint4*>(xs + (size_t(t) * 2 + (col & 1)) * kHidden + k0) + g;
        uint4 bq[BD];
#pragma unroll
        for(int d = 0; d < BD; ++d)
            bq[d] = bp[d * 4];
        f32x4 acc[LPS];
#pragma unroll
        for(int q = 0; q < LPS; ++q)
            acc[q] = f32x4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for(int i = 0; i < NL; ++i)
        {
            const int s = i / LPS, q = i % LPS;
            mfma8(acc[q], ring[i % RING], bq[s % BD]);
            __builtin_amdgcn_sched_barrier(0);
            if(i + RING < NL)
                ring[i % RING] = aload(i + RING);
            __builtin_amdgcn_sched_barrier(0);
            if(q == LPS - 1 && s + BD < NS)
                bq[s % BD] = bp[(s + BD) * 4];
        }
#pragma unroll
        for(int r = 0; r < RT; ++r)
        {
#pragma unroll
            for(int a = 0; a < 2; ++a)
#pragma unroll
                for(int q = 0; q < 4; ++q)
                    red[a][wave][col][4 * g + q] = acc[2 * r + a][q];
            __syncthreads();
            if(kk < n)
            {
                const int hc = 2 * kk, lc = hc + 1, j = RT * jj + r;
                const float gh = ((red[0][0][hc][rr] + red[0][1][hc][rr]) + red[0][2][hc][rr]) + red[0][3][hc][rr];
                const float gl = ((red[0][0][lc][rr] + red[0][1][lc][rr]) + red[0][2][lc][rr]) + red[0][3][lc][rr];
                const float uh = ((red[1][0][hc][rr] + red[1][1][hc][rr]) + red[1][2][hc][rr]) + red[1][3][hc][rr];
                const float ul = ((red[1][0][lc][rr] + red[1][1][lc][rr]) + red[1][2][lc][rr]) + red[1][3][lc][rr];
                const int p     = grp[sb_pair(st + kk)];
                const float S   = xscale[p / kTopk];
                const float* sc = s1 + size_t(e) * kGateUp + 16 * j;
                const float sg = (gh + gl * 0.0625f) * S, su = (uh + ul * 0.0625f) * S;
                const float gg  = fminf(sg * sc[rr], limit);
                const float uu  = fmaxf(fminf(su * sc[kInter + rr], limit), -limit);
                const float tmp = __builtin_amdgcn_exp2f(gg * -1.4426950408889634f);
                const float hv  = (gg * __builtin_amdgcn_rcpf(1.0f + tmp)) * uu;
                act[size_t(p) * kInter + 16 * j + rr] = uint16_t(bf16_rne(hv));
            }
            __syncthreads();
        }
    }
#endif
}
// grid (CUs x 4) x 256
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3, 4))) void moe_smallbatch_gateup_kernel(
    const uint8_t* __restrict__ xs,
    const float* __restrict__ xscale,
    const uint8_t* w1,
    const float* __restrict__ s1,
    const int* __restrict__ grp,
    uint16_t* __restrict__ act,
    float limit)
{
    sb_gateup<4, 12, 4>(xs, xscale, w1, s1, grp, act, limit);
}

// grid (kHidden / 128, 7 T) x 256: output columns 128 x .. 128 x + 127 of item y's pairs, wave w
// on 32 of them; y at or past the item count returns.
__global__ __launch_bounds__(256) void moe_smallbatch_down_kernel(const uint16_t* __restrict__ act,
                                                                  const uint8_t* w2,
                                                                  const float* __restrict__ s2,
                                                                  const int* __restrict__ grp,
                                                                  const float* __restrict__ tw,
                                                                  uint16_t* __restrict__ terms)
{
#if defined(__gfx942__)
    __shared__ __attribute__((aligned(16))) uint8_t sx[kSbItem][2][kInter];
    __shared__ float sS[kSbItem];
    const int item = blockIdx.y;
    if(item >= grp[0])
        return;
    const int e = grp[sb_exp(item)], st = grp[sb_start(item)], n = grp[sb_count(item)];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const int g = lane >> 4, col = lane & 15;
    const int t0    = (blockIdx.x * kSbCols + wave * 16 * kTilesPerWg) / 16;
    const uint4* pw = reinterpret_cast<const uint4*>(w2 + (size_t(e) * kHidden + 16 * t0) * kInter) + lane;
    uint4 r[kTilesPerWg][kDownSteps];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
#pragma unroll
        for(int s = 0; s < kDownSteps; ++s)
            r[i][s] = pw[i * kDownSteps * 64 + s * 64];
    float4 sc[kTilesPerWg];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
        sc[i] = *reinterpret_cast<const float4*>(s2 + size_t(e) * kHidden + 16 * (t0 + i) + 4 * g);
    // wave w splits the item's pairs w and w + 4, as the batch-1 down splits a route's
    for(int k = wave; k < n; k += 4)
    {
        const uint4* a8  = reinterpret_cast<const uint4*>(act + size_t(grp[sb_pair(st + k)]) * kInter);
        const uint4 v0   = a8[lane];
        const uint4 v1   = lane < kInter / 8 - 64 ? a8[64 + lane] : uint4{0u, 0u, 0u, 0u};
        const float amax = wave_max(fmaxf(bmax8(v0), bmax8(v1)));
        const int sx_    = amax > 0.f ? scale_exp(amax) : 0;
        const float inv  = pow2(-sx_);
        uint2 h, l;
        split8(v0, inv, h, l);
        *reinterpret_cast<uint2*>(&sx[k][0][lane * 8]) = h;
        *reinterpret_cast<uint2*>(&sx[k][1][lane * 8]) = l;
        if(lane < kInter / 8 - 64)
        {
            split8(v1, inv, h, l);
            *reinterpret_cast<uint2*>(&sx[k][0][(64 + lane) * 8]) = h;
            *reinterpret_cast<uint2*>(&sx[k][1][(64 + lane) * 8]) = l;
        }
        if(lane == 0)
            sS[k] = pow2(sx_);
    }
    __syncthreads();
    // column col: pair col / 2, hi (even) or lo; the even column stores its terms
    const int kc       = min(col >> 1, n - 1);
    const uint8_t* src = sx[kc][col & 1];
    const bool store   = (col & 1) == 0 && (col >> 1) < n;
    const int p        = grp[sb_pair(st + kc)];
    const float S      = sS[kc];
    const float tws    = tw[p];
#pragma unroll
    for(int i = 0; i < kTilesPerWg; ++i)
    {
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for(int s = 0; s < kDownSteps; ++s)
            mfma8(acc, r[i][s], *reinterpret_cast<const uint4*>(src + s * 64 + g * 16));
        f32x4 lo;
#pragma unroll
        for(int q = 0; q < 4; ++q)
            lo[q] = __shfl_down(acc[q], 1);
        if(store)
        {
            const float scq[4] = {sc[i].x, sc[i].y, sc[i].z, sc[i].w};
            uint32_t v[4];
#pragma unroll
            for(int q = 0; q < 4; ++q)
                v[q] = bf16_rne((((acc[q] + lo[q] * 0.0625f) * S) * scq[q]) * tws);
            *reinterpret_cast<uint2*>(terms + size_t(p) * kHidden + 16 * (t0 + i) + 4 * g) =
                make_uint2(v[0] | (v[1] << 16), v[2] | (v[3] << 16));
        }
    }
#endif
}

// grid (T, kHidden / 512) x 256: each token's seven terms, in route order; a dropped route adds 0
__global__ __launch_bounds__(256) void moe_smallbatch_sum_kernel(const uint16_t* __restrict__ terms,
                                                                 const int* __restrict__ grp,
                                                                 uint16_t* __restrict__ out)
{
#if defined(__gfx942__)
    const int t = blockIdx.x, c = blockIdx.y * 512 + 2 * threadIdx.x;
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for(int r = 0; r < kTopk; ++r)
    {
        const int p    = t * kTopk + r;
        const uint32_t v = grp[sb_valid(p)] ? *reinterpret_cast<const uint32_t*>(terms + size_t(p) * kHidden + c) : 0u;
        o0 += __uint_as_float(v << 16);
        o1 += __uint_as_float(v & 0xffff0000u);
    }
    *reinterpret_cast<uint32_t*>(out + size_t(t) * kHidden + c) = bf16_rne(o0) | (bf16_rne(o1) << 16);
#endif
}

bool aligned16(const aiter_tensor_t& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

void check_shapes(const aiter_tensor_t& ids, const char* fn)
{
    AITER_CHECK(get_device_gfx() == "gfx942", fn, " runs on gfx942 only");
    AITER_CHECK(ids.dtype() == AITER_DTYPE_i32 && ids.is_contiguous() && ids.numel() == size_t(kTopk),
                fn,
                " topk_ids must be ",
                kTopk,
                " contiguous int32");
}

int64_t sb_tokens(const aiter_tensor_t& t, int64_t row, const char* fn, const char* name)
{
    AITER_CHECK(get_device_gfx() == "gfx942", fn, " runs on gfx942 only");
    AITER_CHECK(t.is_contiguous() && t.dim() == 2 && t.size(1) == row && t.size(0) >= 2 &&
                    t.size(0) <= kSbMaxTokens,
                fn,
                " ",
                name,
                " must be contiguous [T, ",
                row,
                "] with 2 <= T <= ",
                kSbMaxTokens);
    return t.size(0);
}

void sb_check(bool ok, const char* fn, const char* what) { AITER_CHECK(ok, fn, " ", what); }

} // namespace

void moe_smallbatch_gfx942_prep(aiter_tensor_t& xs,
                                aiter_tensor_t& xscale,
                                aiter_tensor_t& grp,
                                const aiter_tensor_t& x,
                                const aiter_tensor_t& topk_ids,
                                const aiter_tensor_t& count,
                                bool has_count)
{
    const int64_t T = sb_tokens(x, kHidden, __func__, "x");
    sb_check(x.dtype() == AITER_DTYPE_bf16 && aligned16(x), __func__, "x must be 16-byte aligned bf16");
    sb_check(sb_tokens(topk_ids, kTopk, __func__, "topk_ids") == T && topk_ids.dtype() == AITER_DTYPE_i32,
             __func__,
             "topk_ids must be int32 [T, 7]");
    sb_check(xs.dtype() == AITER_DTYPE_u8 && xs.is_contiguous() && xs.numel() == size_t(T) * 2 * kHidden &&
                 aligned16(xs),
             __func__,
             "xs must be a contiguous, 16-byte aligned uint8 [T, 2, 5120]");
    sb_check(xscale.dtype() == AITER_DTYPE_fp32 && xscale.is_contiguous() && xscale.numel() == size_t(T),
             __func__,
             "xscale must be a contiguous fp32 [T]");
    sb_check(grp.dtype() == AITER_DTYPE_i32 && grp.is_contiguous() && grp.numel() == size_t(kSbGroupInts),
             __func__,
             "grp must be the contiguous int32 grouping buffer");
    sb_check(!has_count || (count.dtype() == AITER_DTYPE_i32 && count.numel() >= 1), __func__, "count must hold an int32");
    HipDeviceGuard device_guard(x.device_id);
    moe_smallbatch_prep_kernel<<<dim3(T + 1), dim3(256), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint16_t*>(x.data_ptr()),
        static_cast<const int*>(topk_ids.data_ptr()),
        static_cast<const int*>(count.data_ptr()),
        has_count,
        int(T),
        static_cast<uint8_t*>(xs.data_ptr()),
        static_cast<float*>(xscale.data_ptr()),
        static_cast<int*>(grp.data_ptr()));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void moe_smallbatch_gfx942_gateup(aiter_tensor_t& act,
                                  const aiter_tensor_t& xs,
                                  const aiter_tensor_t& xscale,
                                  const aiter_tensor_t& grp,
                                  const aiter_tensor_t& w1,
                                  const aiter_tensor_t& w1_scale,
                                  double limit)
{
    sb_check(get_device_gfx() == "gfx942", __func__, "runs on gfx942 only");
    sb_check(act.dtype() == AITER_DTYPE_bf16 && act.is_contiguous() && act.dim() == 2 && act.size(1) == kInter &&
                 act.size(0) % kTopk == 0 && act.size(0) >= 2 * kTopk && act.size(0) <= kSbMaxPairs,
             __func__,
             "act must be a contiguous bf16 [7 T, 576] with 2 <= T <= 16");
    const int64_t T = act.size(0) / kTopk;
    sb_check(xs.dtype() == AITER_DTYPE_u8 && xs.numel() == size_t(T) * 2 * kHidden && aligned16(xs),
             __func__,
             "xs must be the prep's uint8 [T, 2, 5120]");
    sb_check(xscale.dtype() == AITER_DTYPE_fp32 && xscale.numel() == size_t(T), __func__, "xscale must be fp32 [T]");
    sb_check(grp.dtype() == AITER_DTYPE_i32 && grp.numel() == size_t(kSbGroupInts), __func__, "grp must be the prep's");
    sb_check(w1.dtype() == AITER_DTYPE_fp8 && w1.is_contiguous() && w1.dim() == 3 && w1.size(0) == kExperts &&
                 w1.size(1) == kGateUp && w1.size(2) == kHidden && aligned16(w1),
             __func__,
             "w1 must be a contiguous preshuffled fp8 [385, 1152, 5120]");
    sb_check(w1_scale.dtype() == AITER_DTYPE_fp32 && w1_scale.is_contiguous() &&
                 w1_scale.numel() == size_t(kExperts) * kGateUp,
             __func__,
             "w1_scale must be a contiguous fp32 per-row scale");
    HipDeviceGuard device_guard(act.device_id);
    moe_smallbatch_gateup_kernel<<<dim3(4 * get_num_cu_func()), dim3(256), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint8_t*>(xs.data_ptr()),
        static_cast<const float*>(xscale.data_ptr()),
        static_cast<const uint8_t*>(w1.data_ptr()),
        static_cast<const float*>(w1_scale.data_ptr()),
        static_cast<const int*>(grp.data_ptr()),
        static_cast<uint16_t*>(act.data_ptr()),
        static_cast<float>(limit));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void moe_smallbatch_gfx942_down(aiter_tensor_t& terms,
                                const aiter_tensor_t& act,
                                const aiter_tensor_t& grp,
                                const aiter_tensor_t& w2,
                                const aiter_tensor_t& w2_scale,
                                const aiter_tensor_t& topk_weight)
{
    const int64_t T = sb_tokens(topk_weight, kTopk, __func__, "topk_weight");
    sb_check(topk_weight.dtype() == AITER_DTYPE_fp32, __func__, "topk_weight must be fp32 [T, 7]");
    sb_check(terms.dtype() == AITER_DTYPE_bf16 && terms.is_contiguous() &&
                 terms.numel() == size_t(T) * kTopk * kHidden && aligned16(terms),
             __func__,
             "terms must be a contiguous, 16-byte aligned bf16 [7 T, 5120]");
    sb_check(act.dtype() == AITER_DTYPE_bf16 && act.is_contiguous() && act.numel() == size_t(T) * kTopk * kInter &&
                 aligned16(act),
             __func__,
             "act must be a contiguous, 16-byte aligned bf16 [7 T, 576]");
    sb_check(grp.dtype() == AITER_DTYPE_i32 && grp.numel() == size_t(kSbGroupInts), __func__, "grp must be the prep's");
    sb_check(w2.dtype() == AITER_DTYPE_fp8 && w2.is_contiguous() && w2.dim() == 3 && w2.size(0) == kExperts &&
                 w2.size(1) == kHidden && w2.size(2) == kInter && aligned16(w2),
             __func__,
             "w2 must be a contiguous preshuffled fp8 [385, 5120, 576]");
    sb_check(w2_scale.dtype() == AITER_DTYPE_fp32 && w2_scale.is_contiguous() &&
                 w2_scale.numel() == size_t(kExperts) * kHidden && aligned16(w2_scale),
             __func__,
             "w2_scale must be a contiguous, 16-byte aligned fp32 per-row scale");
    HipDeviceGuard device_guard(terms.device_id);
    moe_smallbatch_down_kernel<<<dim3(kHidden / kSbCols, T * kTopk), dim3(256), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint16_t*>(act.data_ptr()),
        static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const float*>(w2_scale.data_ptr()),
        static_cast<const int*>(grp.data_ptr()),
        static_cast<const float*>(topk_weight.data_ptr()),
        static_cast<uint16_t*>(terms.data_ptr()));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void moe_smallbatch_gfx942_sum(aiter_tensor_t& out, const aiter_tensor_t& terms, const aiter_tensor_t& grp)
{
    const int64_t T = sb_tokens(out, kHidden, __func__, "out");
    sb_check(out.dtype() == AITER_DTYPE_bf16 && aligned16(out), __func__, "out must be 16-byte aligned bf16 [T, 5120]");
    sb_check(terms.dtype() == AITER_DTYPE_bf16 && terms.is_contiguous() &&
                 terms.numel() == size_t(T) * kTopk * kHidden && aligned16(terms),
             __func__,
             "terms must be the down's bf16 [7 T, 5120]");
    sb_check(grp.dtype() == AITER_DTYPE_i32 && grp.numel() == size_t(kSbGroupInts), __func__, "grp must be the prep's");
    HipDeviceGuard device_guard(out.device_id);
    moe_smallbatch_sum_kernel<<<dim3(T, kHidden / 512), dim3(256), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint16_t*>(terms.data_ptr()),
        static_cast<const int*>(grp.data_ptr()),
        static_cast<uint16_t*>(out.data_ptr()));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void moe_batch1_gfx942_gateup(aiter_tensor_t& act,
                              const aiter_tensor_t& x,
                              const aiter_tensor_t& w1,
                              const aiter_tensor_t& w1_scale,
                              const aiter_tensor_t& topk_ids,
                              double limit,
                              const aiter_tensor_t& count,
                              bool has_count)
{
    check_shapes(topk_ids, __func__);
    AITER_CHECK(!has_count || (count.dtype() == AITER_DTYPE_i32 && count.numel() >= 1),
                __func__,
                " count must hold an int32");
    AITER_CHECK(x.dtype() == AITER_DTYPE_bf16 && x.is_contiguous() && x.numel() == size_t(kHidden) &&
                    aligned16(x),
                __func__,
                " x must be one contiguous, 16-byte aligned bf16 row of ",
                kHidden);
    AITER_CHECK(w1.dtype() == AITER_DTYPE_fp8 && w1.is_contiguous() && w1.dim() == 3 &&
                    w1.size(0) == kExperts && w1.size(1) == kGateUp && w1.size(2) == kHidden &&
                    aligned16(w1),
                __func__,
                " w1 must be a contiguous preshuffled fp8 [",
                kExperts,
                ", ",
                kGateUp,
                ", ",
                kHidden,
                "]");
    AITER_CHECK(w1_scale.dtype() == AITER_DTYPE_fp32 && w1_scale.is_contiguous() &&
                    w1_scale.numel() == size_t(kExperts) * kGateUp,
                __func__,
                " w1_scale must be a contiguous fp32 per-row scale");
    AITER_CHECK(act.dtype() == AITER_DTYPE_bf16 && act.is_contiguous() &&
                    act.numel() == size_t(kTopk) * kInter,
                __func__,
                " act must be a contiguous bf16 [",
                kTopk,
                ", ",
                kInter,
                "]");
    HipDeviceGuard device_guard(x.device_id);
    moe_batch1_gateup_kernel<<<dim3(kInter / 16, kTopk), dim3(256), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint16_t*>(x.data_ptr()),
        static_cast<const uint8_t*>(w1.data_ptr()),
        static_cast<const float*>(w1_scale.data_ptr()),
        static_cast<const int*>(topk_ids.data_ptr()),
        static_cast<const int*>(count.data_ptr()),
        has_count,
        static_cast<uint16_t*>(act.data_ptr()),
        static_cast<float>(limit));
    HIP_CALL_LAUNCH(hipGetLastError());
}

void moe_batch1_gfx942_down(aiter_tensor_t& out,
                            const aiter_tensor_t& act,
                            const aiter_tensor_t& w2,
                            const aiter_tensor_t& w2_scale,
                            const aiter_tensor_t& topk_ids,
                            const aiter_tensor_t& topk_weight,
                            const aiter_tensor_t& count,
                            bool has_count)
{
    check_shapes(topk_ids, __func__);
    AITER_CHECK(act.dtype() == AITER_DTYPE_bf16 && act.is_contiguous() &&
                    act.numel() == size_t(kTopk) * kInter && aligned16(act),
                __func__,
                " act must be a contiguous, 16-byte aligned bf16 [",
                kTopk,
                ", ",
                kInter,
                "]");
    AITER_CHECK(w2.dtype() == AITER_DTYPE_fp8 && w2.is_contiguous() && w2.dim() == 3 &&
                    w2.size(0) == kExperts && w2.size(1) == kHidden && w2.size(2) == kInter &&
                    aligned16(w2),
                __func__,
                " w2 must be a contiguous preshuffled fp8 [",
                kExperts,
                ", ",
                kHidden,
                ", ",
                kInter,
                "]");
    AITER_CHECK(w2_scale.dtype() == AITER_DTYPE_fp32 && w2_scale.is_contiguous() &&
                    w2_scale.numel() == size_t(kExperts) * kHidden && aligned16(w2_scale),
                __func__,
                " w2_scale must be a contiguous, 16-byte aligned fp32 per-row scale");
    AITER_CHECK(topk_weight.dtype() == AITER_DTYPE_fp32 && topk_weight.is_contiguous() &&
                    topk_weight.numel() == size_t(kTopk),
                __func__,
                " topk_weight must be ",
                kTopk,
                " contiguous fp32");
    AITER_CHECK(!has_count || (count.dtype() == AITER_DTYPE_i32 && count.numel() >= 1),
                __func__,
                " count must hold an int32");
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16 && out.is_contiguous() && out.numel() == size_t(kHidden),
                __func__,
                " out must be a contiguous bf16 row of ",
                kHidden);
    HipDeviceGuard device_guard(act.device_id);
    moe_batch1_down_kernel<<<dim3(kTiles / kTilesPerWg), dim3(kTopk * 64), 0, aiter::getCurrentHIPStream()>>>(
        static_cast<const uint16_t*>(act.data_ptr()),
        static_cast<const uint8_t*>(w2.data_ptr()),
        static_cast<const float*>(w2_scale.data_ptr()),
        static_cast<const int*>(topk_ids.data_ptr()),
        static_cast<const float*>(topk_weight.data_ptr()),
        static_cast<const int*>(count.data_ptr()),
        has_count,
        static_cast<uint16_t*>(out.data_ptr()));
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
