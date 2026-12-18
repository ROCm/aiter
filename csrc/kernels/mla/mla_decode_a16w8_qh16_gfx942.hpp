// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace aiter_mla_a16w8_qh16_gfx942 {

typedef short bf16x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

constexpr int kRow  = 576;
constexpr int kRS   = 656;
constexpr int kIdxN = 2048;

template <int N>
struct IC
{
    static constexpr int value = N;
};

__device__ __forceinline__ f32x2 cvt_lo(uint32_t w)
{ return __builtin_amdgcn_cvt_pk_f32_fp8(w, false); }
__device__ __forceinline__ f32x2 cvt_hi(uint32_t w)
{ return __builtin_amdgcn_cvt_pk_f32_fp8(w, true); }

__device__ __forceinline__ void bar_lds()
{ asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ __forceinline__ bf16x4 fp8x4_to_bf16x4(uint32_t w)
{
    const f32x2 lo = cvt_lo(w);
    const f32x2 hi = cvt_hi(w);
    bf16x4 r;
    r[0] = short(__float_as_uint(lo[0]) >> 16);
    r[1] = short(__float_as_uint(lo[1]) >> 16);
    r[2] = short(__float_as_uint(hi[0]) >> 16);
    r[3] = short(__float_as_uint(hi[1]) >> 16);
    return r;
}

__device__ __forceinline__ short f32_to_bf16(float x)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return short((x != x ? 0x7fff0000u : u + 0x8000u) >> 16);
}

__device__ __forceinline__ void cvt4x4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, bf16x4* o4)
{
    uint32_t f[4][4];
    const uint32_t w[4] = {a, b, c, d};
#pragma unroll
    for(int r = 0; r < 4; ++r)
    {
        const f32x2 lo = cvt_lo(w[r]);
        const f32x2 hi = cvt_hi(w[r]);
        f[r][0]        = __float_as_uint(lo[0]);
        f[r][1]        = __float_as_uint(lo[1]);
        f[r][2]        = __float_as_uint(hi[0]);
        f[r][3]        = __float_as_uint(hi[1]);
    }
#pragma unroll
    for(int b4 = 0; b4 < 4; ++b4)
    {
        bf16x4 v;
#pragma unroll
        for(int r = 0; r < 4; ++r)
            v[r] = short(f[r][b4] >> 16);
        o4[b4] = v;
    }
}

__device__ __forceinline__ int pv_dim(int i, int n)
{
    const int qq = n >> 4, wd = (n >> 2) & 3, b = n & 3;
    const int q = 2 * (i & 1) + qq;
    return 64 * (i >> 1) + (wd < 2 ? 8 * q + 4 * wd + b : 32 + 8 * q + 4 * (wd - 2) + b);
}

template <int kWk, int kStr>
__device__ __forceinline__ int2 item_kv(const int2* s_wk, const int* wi0, int k)
{
    if(k < kWk)
        return s_wk[k];
    return int2{wi0[size_t(k) * 8 * kStr + 4], wi0[size_t(k) * 8 * kStr + 5]};
}
template <int kWk, int kStr>
__device__ __forceinline__ int2 item_out(const int2* s_wl, const int* wi0, int k)
{
    if(k < kWk)
        return s_wl[k];
    return int2{wi0[size_t(k) * 8 * kStr + 1], wi0[size_t(k) * 8 * kStr + 2]};
}

struct Cur
{
    int wk, we, r, nr, ks, ke, ioff;
};
template <int kWk, int kStr>
__device__ __forceinline__ void cur_load(Cur& c, const int2* s_wk, const int* wi0)
{
    const int2 e = item_kv<kWk, kStr>(s_wk, wi0, c.wk);
    c.ks         = e.x;
    c.ke         = e.y;
    c.nr         = (c.ke - c.ks + 15) / 16;
}
template <int kWk, int kStr>
__device__ __forceinline__ void cur_adv(Cur& c, int k, const int2* s_wk, const int* wi0)
{
    c.r += k;
    while(c.wk < c.we && c.r >= c.nr)
    {
        c.r -= c.nr;
        c.ioff += c.ke - c.ks;
        ++c.wk;
        if(c.wk < c.we)
            cur_load<kWk, kStr>(c, s_wk, wi0);
    }
}

template <int kWk, int kStr, int kThr>
__device__ __forceinline__ int load_tables(
    const int* __restrict__ kv_indices, const int* wi0, int nwk, int2* s_wk, int2* s_wl, int* s_idx)
{
    if(threadIdx.x < min(nwk, kWk))
    {
        const int* wi     = wi0 + size_t(threadIdx.x) * 8 * kStr;
        s_wk[threadIdx.x] = int2{wi[4], wi[5]};
        s_wl[threadIdx.x] = int2{wi[1], wi[2]};
    }
    __syncthreads();
    int GR = 0, off = 0;
    for(int k = 0; k < nwk; ++k)
    {
        const int2 e  = item_kv<kWk, kStr>(s_wk, wi0, k);
        const int len = e.y - e.x;
        for(int b = 0; b < len && off + b < kIdxN; b += kThr * 4)
        {
            int v[4];
#pragma unroll
            for(int u = 0; u < 4; ++u)
            {
                const int i = b + threadIdx.x + kThr * u;
                v[u]        = (i < len && off + i < kIdxN) ? kv_indices[e.x + i] : 0;
            }
#pragma unroll
            for(int u = 0; u < 4; ++u)
            {
                const int i = b + threadIdx.x + kThr * u;
                if(i < len && off + i < kIdxN)
                    s_idx[off + i] = v[u];
            }
        }
        off += len;
        GR += (len + 15) / 16;
    }
    __syncthreads();
    return GR;
}

template <typename C>
__device__ __forceinline__ void kv_load(u32x4* pf,
                                        const C& cc,
                                        int nwk,
                                        const int* s_idx,
                                        const int* __restrict__ kv_indices,
                                        const uint8_t* __restrict__ kv,
                                        const int* tokc,
                                        const int* choff,
                                        int lane)
{
    const bool ok = cc.wk < nwk;
    const int lm1 = ok ? cc.ke - cc.ks - 1 : 0;
    const int b16 = ok ? 16 * cc.r : 0;
    auto rd       = [&](const int* ib) {
        const int p0 = __builtin_amdgcn_readfirstlane(ib[b16]);
        const int pl = ib[min(b16 + (lane & 15), lm1)];
        const bool cont =
            (b16 + 15 <= lm1) && __builtin_amdgcn_ballot_w64(pl != p0 + (lane & 15)) == 0;
        if(cont)
        {
            const uint8_t* bp = kv + size_t(p0) * kRow + lane * 16;
#pragma unroll
            for(int i = 0; i < 9; ++i)
                pf[i] = *reinterpret_cast<const u32x4*>(bp + 1024 * i);
        }
        else
        {
#pragma unroll
            for(int i = 0; i < 9; ++i)
            {
                const int pg = ib[min(b16 + tokc[i], lm1)];
                pf[i]        = *reinterpret_cast<const u32x4*>(kv + size_t(pg) * kRow + choff[i]);
            }
        }
    };
    if(!ok || cc.ioff + cc.ke - cc.ks <= kIdxN)
        rd(s_idx + (ok ? cc.ioff : 0));
    else
        rd(kv_indices + cc.ks);
}

constexpr int kWk1 = 64;
__global__ __launch_bounds__(512, 1) void mla_decode_a16w8_qh16_gfx942_kernel_1(
    const uint8_t* __restrict__ kv,
    const int* __restrict__ kv_indices,
    const short* __restrict__ q,
    const int* __restrict__ work_indptr,
    const int* __restrict__ work_info,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    short* __restrict__ out,
    float scalar,
    const float* __restrict__ kv_scale)
{
#pragma clang fp contract(off)
    constexpr int NP = 4;
    constexpr int NM = 8;
    __shared__ __attribute__((aligned(16))) uint8_t s_kv[NP][16 * kRS];
    __shared__ __attribute__((aligned(16))) u32x2 s_P[NP][64];
    __shared__ __attribute__((aligned(16))) float s_sc[NP][64], s_sum[NP][64], s_mn[NP][64];
    __shared__ int2 s_rf[NP];
    __shared__ int s_pseq[NP];
    __shared__ int s_pack[4];
    __shared__ float s_mm[NM][16];
    __shared__ int s_mseq[NM];
    __shared__ int s_idx[kIdxN];
    __shared__ int2 s_wk[kWk1];
    __shared__ int2 s_wl[kWk1];
    const int lane = threadIdx.x & 63;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int g = lane >> 4, c16 = lane & 15;

    const float L2E  = __builtin_bit_cast(float, 0x3fb8aa3bu);
    const float kvs  = kv_scale[0];
    const float c    = (scalar * L2E) * kvs;
    const float s64  = scalar * kvs;
    const float s63  = __builtin_amdgcn_rcpf(L2E);
    const float NEGM = __builtin_bit_cast(float, 0xff7fffffu);
    const float NINF = __builtin_bit_cast(float, 0xff800000u);

    const int wb = work_indptr[blockIdx.x], we = work_indptr[blockIdx.x + 1];
    if(wb >= we)
        return;
    const int nwk  = we - wb;
    const int* wi0 = work_info + size_t(wb) * 8;
    if(threadIdx.x < NP)
        s_pseq[threadIdx.x] = 0;
    if(threadIdx.x < NM)
        s_mseq[threadIdx.x] = 0;
    if(threadIdx.x < 4)
        s_pack[threadIdx.x] = 0;
    const int GR = load_tables<kWk1, 1, 512>(kv_indices, wi0, nwk, s_wk, s_wl, s_idx);

    Cur c0;
    c0.wk   = 0;
    c0.we   = nwk;
    c0.r    = 0;
    c0.ioff = 0;
    cur_load<kWk1, 1>(c0, s_wk, wi0);
    volatile int* vpseq = s_pseq;
    volatile int* vpack = s_pack;
    volatile int* vmseq = s_mseq;

    if(w < 4)
    {
        Cur ldc = c0, qkc = c0;
        cur_adv<kWk1, 1>(ldc, w, s_wk, wi0);
        cur_adv<kWk1, 1>(qkc, w, s_wk, wi0);
        u32x4 pf[2][9];
        int tokc[9], choff[9], lsoff[9];
#pragma unroll
        for(int i = 0; i < 9; ++i)
        {
            const int ci  = lane + 64 * i;
            const int tok = ci / 36, ch = ci % 36;
            const int j = ch >> 2, pp = ch & 3;
            const int slo = pp < 2 ? 4 * pp : 4 * pp - 7;
            tokc[i]       = tok;
            choff[i]      = ch * 16;
            lsoff[i]      = w * (16 * kRS) + tok * kRS + 64 * j + 8 * slo;
        }
        uint8_t* myslot = s_kv[w];
        uint8_t* kvbase = &s_kv[0][0];
        auto lstore     = [&](const u32x4* pfs) {
#pragma unroll
            for(int i = 0; i < 9; ++i)
            {
                uint8_t* rb                        = kvbase + lsoff[i];
                *reinterpret_cast<u32x2*>(rb)      = u32x2{pfs[i][0], pfs[i][1]};
                *reinterpret_cast<u32x2*>(rb + 16) = u32x2{pfs[i][2], pfs[i][3]};
            }
        };
        kv_load(pf[0], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk1, 1>(ldc, 4, s_wk, wi0);
        kv_load(pf[1], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk1, 1>(ldc, 4, s_wk, wi0);
        bf16x4 qr[36];
        int qrw     = -1;
        int R       = w;
        auto qround = [&](auto P) {
            constexpr int pp = decltype(P)::value;
            const int2 lo    = item_out<kWk1, 1>(s_wl, wi0, qkc.wk);
            if(lo.y != qrw)
            {
                const short* qb = q + (size_t(lo.y) * 16 + c16) * kRow;
#pragma unroll
                for(int j = 0; j < 9; ++j)
#pragma unroll
                    for(int a = 0; a < 4; ++a)
                        qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(
                            qb + 64 * j + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
                qrw = lo.y;
                __builtin_amdgcn_s_waitcnt(0x0f70);
            }
            if(R >= NP)
            {
                while(min(min(vpack[0], vpack[1]), min(vpack[2], vpack[3])) < R - NP + 1)
                    __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
            }
            lstore(pf[pp]);
            kv_load(pf[pp], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
            cur_adv<kWk1, 1>(ldc, 4, s_wk, wi0);
            u32x4 kw[9];
#pragma unroll
            for(int j = 0; j < 9; ++j)
                kw[j] = *reinterpret_cast<const u32x4*>(myslot + c16 * kRS + 64 * j + 16 * g);
            f32x4 sv = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for(int i = 0; i < 36; ++i)
                sv = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    fp8x4_to_bf16x4(kw[i >> 2][i & 3]), qr[i], sv, 0, 0, 0);
#pragma unroll
            for(int t = 0; t < 4; ++t)
                if(16 * qkc.r + 4 * g + t >= qkc.ke - qkc.ks)
                    sv[t] = NINF;
            float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
            bm       = fmaxf(bm, __shfl_xor(bm, 16));
            bm       = fmaxf(bm, __shfl_xor(bm, 32));
            float mp = NEGM;
            if(qkc.r > 0)
            {
                while(vmseq[(R - 1) & (NM - 1)] != R)
                    __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
                mp = s_mm[(R - 1) & (NM - 1)][c16];
            }
            const float mn = fmaxf(bm, mp);
            if(g == 0)
                s_mm[R & (NM - 1)][c16] = mn;
            asm volatile("" ::: "memory");
            if(lane == 0)
                vmseq[R & (NM - 1)] = R + 1;
            const float d  = (__builtin_bit_cast(uint32_t, mp) == 0xff7fffffu) ? 0.f : mp - mn;
            const float sc = __builtin_amdgcn_exp2f(c * d);
            const float mc = c * mn;
            float pv[4];
#pragma unroll
            for(int t = 0; t < 4; ++t)
                pv[t] = __builtin_amdgcn_exp2f(__builtin_fmaf(sv[t], c, -mc));
            float sum = pv[1] + pv[0];
            sum       = pv[2] + sum;
            sum       = pv[3] + sum;
            bf16x4 pa;
#pragma unroll
            for(int t = 0; t < 4; ++t)
                pa[t] = f32_to_bf16(pv[t]);
            const bool end = qkc.r + 1 == qkc.nr;
            const bool dir = lo.x < 0;
            s_P[w][lane]   = __builtin_bit_cast(u32x2, pa);
            s_sc[w][lane]  = sc;
            s_sum[w][lane] = sum;
            s_mn[w][lane]  = mn;
            if(lane == 0)
                s_rf[w] = int2{1 | (end ? 2 : 0) | (dir ? 4 : 0), dir ? lo.y : lo.x};
            asm volatile("" ::: "memory");
            if(lane == 0)
                vpseq[w] = R + 1;
            cur_adv<kWk1, 1>(qkc, 4, s_wk, wi0);
            R += 4;
        };
        const int nown = GR > w ? (GR - w + 3) / 4 : 0;
        int k          = 0;
        for(; k + 1 < nown; k += 2)
        {
            qround(IC<0>{});
            qround(IC<1>{});
        }
        if(k < nown)
            qround(IC<0>{});
    }
    else
    {
        const int pw = w - 4;
        const int qq = pw >> 1, wd0 = 2 * (pw & 1);
        f32x4 o[8];
#pragma unroll
        for(int n = 0; n < 8; ++n)
            o[n] = f32x4{0.f, 0.f, 0.f, 0.f};
        float l = 0.f;
        for(int R = 0; R < GR; ++R)
        {
            const int sl = R & (NP - 1);
            while(vpseq[sl] != R + 1)
                __builtin_amdgcn_s_sleep(1);
            asm volatile("" ::: "memory");
            const bf16x4 pa = __builtin_bit_cast(bf16x4, s_P[sl][lane]);
            const float sc  = s_sc[sl][lane];
            const float sum = s_sum[sl][lane];
            const float mn  = s_mn[sl][lane];
            const int2 rf   = s_rf[sl];
            u32x2 rv[4];
            {
                const uint8_t* vl =
                    s_kv[sl] + 64 * (c16 >> 1) + 16 * (2 * (c16 & 1) + qq) + 8 * (pw & 1);
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    rv[t] = *reinterpret_cast<const u32x2*>(vl + (4 * g + t) * kRS);
            }
            asm volatile("" ::: "memory");
            if(lane == 0)
                vpack[pw] = R + 1;
            bf16x4 v4[2][4];
#pragma unroll
            for(int e = 0; e < 2; ++e)
                cvt4x4(rv[0][e], rv[1][e], rv[2][e], rv[3][e], v4[e]);
            const float lsc = sc * l;
            l               = sum + lsc;
            if(__builtin_amdgcn_ballot_w64(sc != 1.0f) != 0)
            {
#pragma unroll
                for(int n = 0; n < 8; ++n)
                    o[n] = o[n] * sc;
            }
#pragma unroll
            for(int e = 0; e < 2; ++e)
#pragma unroll
                for(int b = 0; b < 4; ++b)
                    o[4 * e + b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        v4[e][b], pa, o[4 * e + b], 0, 0, 0);
            if(rf.x & 2)
            {
                float L = 0.f;
#pragma unroll
                for(int gg = 0; gg < 4; ++gg)
                    L = __shfl(l, c16 + 16 * gg) + L;
                const float rinv = __builtin_amdgcn_rcpf(L == 0.f ? 1.f : L);
                if(!(rf.x & 4))
                {
                    float* ob = split_out + (size_t(rf.y) * 16 + c16) * 512;
#pragma unroll
                    for(int e = 0; e < 2; ++e)
#pragma unroll
                        for(int b = 0; b < 4; ++b)
#pragma unroll
                            for(int t = 0; t < 4; ++t)
                                ob[pv_dim(4 * g + t, 16 * qq + 4 * (wd0 + e) + b)] =
                                    o[4 * e + b][t] * rinv * kvs;
                    if(pw == 0 && g == 0)
                        split_lse[size_t(rf.y) * 16 + c16] =
                            __builtin_fmaf(__builtin_amdgcn_logf(L), s63, mn * s64);
                }
                else
                {
                    short* ob = out + (size_t(rf.y) * 16 + c16) * 512;
#pragma unroll
                    for(int e = 0; e < 2; ++e)
#pragma unroll
                        for(int b = 0; b < 4; ++b)
#pragma unroll
                            for(int t = 0; t < 4; ++t)
                                ob[pv_dim(4 * g + t, 16 * qq + 4 * (wd0 + e) + b)] =
                                    f32_to_bf16(o[4 * e + b][t] * rinv * kvs);
                }
#pragma unroll
                for(int n = 0; n < 8; ++n)
                    o[n] = f32x4{0.f, 0.f, 0.f, 0.f};
                l = 0.f;
            }
        }
    }
}

constexpr int kWk2 = 32;
__global__ __launch_bounds__(256, 2) void mla_decode_a16w8_qh16_gfx942_kernel_2(
    const uint8_t* __restrict__ kv,
    const int* __restrict__ kv_indices,
    const short* __restrict__ q,
    const int* __restrict__ work_indptr,
    const int* __restrict__ work_info,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    short* __restrict__ out,
    float scalar,
    const float* __restrict__ kv_scale)
{
#pragma clang fp contract(off)
    __shared__ __attribute__((aligned(16))) uint8_t s_kv[2][16 * kRS];
    __shared__ __attribute__((aligned(16))) float s_bm[16][2];
    __shared__ __attribute__((aligned(16))) int2 s_rf[2][2];
    __shared__ __attribute__((aligned(16))) u32x2 s_P[2][64];
    __shared__ __attribute__((aligned(16))) float s_sc[2][64], s_sum[2][64], s_mn[2][64];
    __shared__ int s_idx[kIdxN];
    __shared__ int2 s_wk[kWk2];
    __shared__ int2 s_wl[kWk2];
    const int lane = threadIdx.x & 63;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int g = lane >> 4, c16 = lane & 15;

    const float L2E  = __builtin_bit_cast(float, 0x3fb8aa3bu);
    const float kvs  = kv_scale[0];
    const float c    = (scalar * L2E) * kvs;
    const float s64  = scalar * kvs;
    const float s63  = __builtin_amdgcn_rcpf(L2E);
    const float NEGM = __builtin_bit_cast(float, 0xff7fffffu);
    const float NINF = __builtin_bit_cast(float, 0xff800000u);

    const int par = blockIdx.x & 1;
    const int wb = work_indptr[blockIdx.x >> 1], we = work_indptr[(blockIdx.x >> 1) + 1];
    const int nwk = (we - wb - par + 1) >> 1;
    if(nwk <= 0)
        return;
    const int* wi0   = work_info + size_t(wb + par) * 8;
    const int GR     = load_tables<kWk2, 2, 256>(kv_indices, wi0, nwk, s_wk, s_wl, s_idx);
    const int nsteps = (GR + 1) / 2;

    Cur c0;
    c0.wk   = 0;
    c0.we   = nwk;
    c0.r    = 0;
    c0.ioff = 0;
    cur_load<kWk2, 2>(c0, s_wk, wi0);

    if(w < 2)
    {
        Cur ldc = c0, qkc = c0;
        cur_adv<kWk2, 2>(ldc, w, s_wk, wi0);
        cur_adv<kWk2, 2>(qkc, w, s_wk, wi0);
        u32x4 pf[2][9];
        int tokc[9], choff[9], lsoff[9];
#pragma unroll
        for(int i = 0; i < 9; ++i)
        {
            const int ci  = lane + 64 * i;
            const int tok = ci / 36, ch = ci % 36;
            const int j = ch >> 2, pp = ch & 3;
            const int slo = pp < 2 ? 4 * pp : 4 * pp - 7;
            tokc[i]       = tok;
            choff[i]      = ch * 16;
            lsoff[i]      = w * (16 * kRS) + tok * kRS + 64 * j + 8 * slo;
        }
        uint8_t* myslot = s_kv[w];
        uint8_t* kvbase = &s_kv[0][0];
        auto lstore     = [&](const u32x4* pfs) {
#pragma unroll
            for(int i = 0; i < 9; ++i)
            {
                uint8_t* rb                        = kvbase + lsoff[i];
                *reinterpret_cast<u32x2*>(rb)      = u32x2{pfs[i][0], pfs[i][1]};
                *reinterpret_cast<u32x2*>(rb + 16) = u32x2{pfs[i][2], pfs[i][3]};
            }
        };
        kv_load(pf[0], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk2, 2>(ldc, 2, s_wk, wi0);
        kv_load(pf[1], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk2, 2>(ldc, 2, s_wk, wi0);
        bf16x4 qr[36];
        int qrw    = -1;
        float mq   = NEGM;
        auto qstep = [&](auto P, int s) {
            constexpr int pp = decltype(P)::value;
            if(qkc.wk < nwk)
            {
                const int qrow = item_out<kWk2, 2>(s_wl, wi0, qkc.wk).y;
                if(qrow != qrw)
                {
                    const short* qb = q + (size_t(qrow) * 16 + c16) * kRow;
#pragma unroll
                    for(int j = 0; j < 9; ++j)
#pragma unroll
                        for(int a = 0; a < 4; ++a)
                            qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(
                                qb + 64 * j + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
                    qrw = qrow;
                    __builtin_amdgcn_s_waitcnt(0x0f70);
                }
            }
            lstore(pf[pp]);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
            __builtin_amdgcn_wave_barrier();
            kv_load(pf[pp], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
            cur_adv<kWk2, 2>(ldc, 2, s_wk, wi0);
            const bool myv = qkc.wk < nwk;
            f32x4 sv       = {0.f, 0.f, 0.f, 0.f};
            if(myv)
            {
                u32x4 kw[9];
#pragma unroll
                for(int j = 0; j < 9; ++j)
                    kw[j] = *reinterpret_cast<const u32x4*>(myslot + c16 * kRS + 64 * j + 16 * g);
#pragma unroll
                for(int i = 0; i < 36; ++i)
                    sv = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        fp8x4_to_bf16x4(kw[i >> 2][i & 3]), qr[i], sv, 0, 0, 0);
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    if(16 * qkc.r + 4 * g + t >= qkc.ke - qkc.ks)
                        sv[t] = NINF;
                float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
                bm       = fmaxf(bm, __shfl_xor(bm, 16));
                bm       = fmaxf(bm, __shfl_xor(bm, 32));
                if(g == 0)
                    s_bm[c16][w] = bm;
                const bool end = qkc.r + 1 == qkc.nr;
                if(lane == 0)
                {
                    const int2 lo  = item_out<kWk2, 2>(s_wl, wi0, qkc.wk);
                    const bool dir = lo.x < 0;
                    s_rf[s & 1][w] = int2{1 | (end ? 2 : 0) | (dir ? 4 : 0), dir ? lo.y : lo.x};
                }
                cur_adv<kWk2, 2>(qkc, 2, s_wk, wi0);
            }
            else if(lane == 0)
                s_rf[s & 1][w] = int2{0, 0};
            bar_lds();
            {
                const f32x2 bm2  = *reinterpret_cast<const f32x2*>(&s_bm[c16][0]);
                const int4 ra    = *reinterpret_cast<const int4*>(&s_rf[s & 1][0]);
                const int fls[2] = {ra.x, ra.z};
                float mp = mq, mn = mq;
#pragma unroll
                for(int j = 0; j < 2; ++j)
                {
                    const float mnj = fmaxf(bm2[j], mq);
                    const bool me   = j == w;
                    mp              = me ? mq : mp;
                    mn              = me ? mnj : mn;
                    const float nx  = (fls[j] & 2) ? NEGM : mnj;
                    mq              = (fls[j] & 1) ? nx : mq;
                }
                if(myv)
                {
                    const float d =
                        (__builtin_bit_cast(uint32_t, mp) == 0xff7fffffu) ? 0.f : mp - mn;
                    const float sc = __builtin_amdgcn_exp2f(c * d);
                    const float mc = c * mn;
                    float pv[4];
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        pv[t] = __builtin_amdgcn_exp2f(__builtin_fmaf(sv[t], c, -mc));
                    float sum = pv[1] + pv[0];
                    sum       = pv[2] + sum;
                    sum       = pv[3] + sum;
                    bf16x4 pa;
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        pa[t] = f32_to_bf16(pv[t]);
                    s_P[w][lane]   = __builtin_bit_cast(u32x2, pa);
                    s_sc[w][lane]  = sc;
                    s_sum[w][lane] = sum;
                    s_mn[w][lane]  = mn;
                }
            }
            bar_lds();
        };
        int s2 = 0;
        for(; s2 + 1 < nsteps; s2 += 2)
        {
            qstep(IC<0>{}, s2);
            qstep(IC<1>{}, s2 + 1);
        }
        if(s2 < nsteps)
            qstep(IC<0>{}, s2);
    }
    else
    {
        const int qq = w - 2;
        f32x4 o[2][8];
#pragma unroll
        for(int u = 0; u < 2; ++u)
#pragma unroll
            for(int n = 0; n < 8; ++n)
                o[u][n] = f32x4{0.f, 0.f, 0.f, 0.f};
        float l = 0.f;
        for(int s = 0; s < nsteps; ++s)
        {
            bar_lds();
            u32x4 rvb[2][4];
#pragma unroll
            for(int k = 0; k < 2; ++k)
            {
                const uint8_t* sl = s_kv[k] + 64 * (c16 >> 1) + 16 * (2 * (c16 & 1) + qq);
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    rvb[k][t] = *reinterpret_cast<const u32x4*>(sl + (4 * g + t) * kRS);
            }
            __builtin_amdgcn_s_waitcnt(0xc07f);
            bar_lds();
#pragma unroll
            for(int k = 0; k < 2; ++k)
            {
                const int2 rf = s_rf[s & 1][k];
                if(!(rf.x & 1))
                    break;
                const bf16x4 pa = __builtin_bit_cast(bf16x4, s_P[k][lane]);
                const float sc  = s_sc[k][lane];
                const float sum = s_sum[k][lane];
                bf16x4 v4[2][2][4];
#pragma unroll
                for(int u = 0; u < 2; ++u)
#pragma unroll
                    for(int e = 0; e < 2; ++e)
                        cvt4x4(rvb[k][0][2 * u + e],
                               rvb[k][1][2 * u + e],
                               rvb[k][2][2 * u + e],
                               rvb[k][3][2 * u + e],
                               v4[u][e]);
                const float lsc = sc * l;
                l               = sum + lsc;
                if(__builtin_amdgcn_ballot_w64(sc != 1.0f) != 0)
                {
#pragma unroll
                    for(int u = 0; u < 2; ++u)
#pragma unroll
                        for(int n = 0; n < 8; ++n)
                            o[u][n] = o[u][n] * sc;
                }
#pragma unroll
                for(int u = 0; u < 2; ++u)
#pragma unroll
                    for(int e = 0; e < 2; ++e)
#pragma unroll
                        for(int b = 0; b < 4; ++b)
                            o[u][4 * e + b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                                v4[u][e][b], pa, o[u][4 * e + b], 0, 0, 0);
                if(rf.x & 2)
                {
                    const float mn = s_mn[k][lane];
                    float L        = 0.f;
#pragma unroll
                    for(int gg = 0; gg < 4; ++gg)
                        L = __shfl(l, c16 + 16 * gg) + L;
                    const float rinv = __builtin_amdgcn_rcpf(L == 0.f ? 1.f : L);
                    if(!(rf.x & 4))
                    {
                        float* ob = split_out + (size_t(rf.y) * 16 + c16) * 512;
#pragma unroll
                        for(int u = 0; u < 2; ++u)
#pragma unroll
                            for(int e = 0; e < 2; ++e)
#pragma unroll
                                for(int b = 0; b < 4; ++b)
#pragma unroll
                                    for(int t = 0; t < 4; ++t)
                                        ob[pv_dim(4 * g + t, 16 * qq + 4 * (2 * u + e) + b)] =
                                            o[u][4 * e + b][t] * rinv * kvs;
                        if(qq == 0 && g == 0)
                            split_lse[size_t(rf.y) * 16 + c16] =
                                __builtin_fmaf(__builtin_amdgcn_logf(L), s63, mn * s64);
                    }
                    else
                    {
                        short* ob = out + (size_t(rf.y) * 16 + c16) * 512;
#pragma unroll
                        for(int u = 0; u < 2; ++u)
#pragma unroll
                            for(int e = 0; e < 2; ++e)
#pragma unroll
                                for(int b = 0; b < 4; ++b)
#pragma unroll
                                    for(int t = 0; t < 4; ++t)
                                        ob[pv_dim(4 * g + t, 16 * qq + 4 * (2 * u + e) + b)] =
                                            f32_to_bf16(o[u][4 * e + b][t] * rinv * kvs);
                    }
#pragma unroll
                    for(int u = 0; u < 2; ++u)
#pragma unroll
                        for(int n = 0; n < 8; ++n)
                            o[u][n] = f32x4{0.f, 0.f, 0.f, 0.f};
                    l = 0.f;
                }
            }
        }
    }
}

inline hipError_t launch(const void* kv,
                         const int* kv_indices,
                         const void* q,
                         const int* work_indptr,
                         const int* work_info,
                         float* split_out,
                         float* split_lse,
                         void* out,
                         float softmax_scale,
                         const float* kv_scale,
                         int num_workers,
                         int batch,
                         hipStream_t stream)
{
    const bool one = 16 * int64_t(batch) <= num_workers;
    if(one)
        hipLaunchKernelGGL(mla_decode_a16w8_qh16_gfx942_kernel_1,
                           dim3(num_workers),
                           dim3(512),
                           0,
                           stream,
                           static_cast<const uint8_t*>(kv),
                           kv_indices,
                           static_cast<const short*>(q),
                           work_indptr,
                           work_info,
                           split_out,
                           split_lse,
                           static_cast<short*>(out),
                           softmax_scale,
                           kv_scale);
    else
        hipLaunchKernelGGL(mla_decode_a16w8_qh16_gfx942_kernel_2,
                           dim3(2 * num_workers),
                           dim3(256),
                           0,
                           stream,
                           static_cast<const uint8_t*>(kv),
                           kv_indices,
                           static_cast<const short*>(q),
                           work_indptr,
                           work_info,
                           split_out,
                           split_lse,
                           static_cast<short*>(out),
                           softmax_scale,
                           kv_scale);
    return hipGetLastError();
}

} // namespace aiter_mla_a16w8_qh16_gfx942
