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

__device__ __forceinline__ int hs_ld(const int* p)
{ return __builtin_amdgcn_readfirstlane(__hip_atomic_load((int*)p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)); }
__device__ __forceinline__ void hs_st(int* p, int v)
{ __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }

__device__ __forceinline__ void bar_lds()
{ asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

template <int NW, int NPC, class Piece>
__device__ __forceinline__ void write_partial(float* __restrict__ split_out, int row, uint8_t* stage, int* s_wseq, int wid,
                                              int& wseq, int lane, Piece piece)
{
    auto meet = [&]() {
        ++wseq;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if(lane == 0)
            hs_st(&s_wseq[wid], wseq);
#pragma unroll
        for(int x = 0; x < NW; ++x)
            while(hs_ld(&s_wseq[x]) < wseq)
                __builtin_amdgcn_s_sleep(1);
        asm volatile("" ::: "memory");
    };
    float* base = split_out + size_t(row) * 16 * 512;
    meet();
#pragma unroll
    for(int t = 0; t < 4; ++t)
    {
#pragma unroll
        for(int j = 0; j < NPC; ++j)
        {
            int ln, part;
            f32x4 v;
            piece(t, j, ln, part, v);
            *reinterpret_cast<f32x4*>(stage + 64 * ln + 16 * (part ^ ((ln >> 1) & 3))) = v;
        }
        meet();
#pragma unroll
        for(int kk = 0; kk < 8 / NW; ++kk)
        {
            const int cidx = (512 / NW) * wid + 64 * kk + lane;
            const int ln = cidx >> 2, part = cidx & 3;
            const int hc = (ln >> 1) & 15, gg = ln >> 5, ty = ln & 1;
            const f32x4 x = *reinterpret_cast<const f32x4*>(stage + 64 * ln + 16 * (part ^ (hc & 3)));
            *reinterpret_cast<f32x4*>(base + hc * 512 + 64 * (2 * gg + (t >> 1)) + 16 * (t & 1) + 32 * ty + 4 * part) = x;
        }
        meet();
    }
}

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
    __shared__ int s_pack[4], s_wseq[4];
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
    {
        s_pack[threadIdx.x] = 0;
        s_wseq[threadIdx.x] = 0;
    }
    const int GR = load_tables<kWk1, 1, 512>(kv_indices, wi0, nwk, s_wk, s_wl, s_idx);

    Cur c0;
    c0.wk   = 0;
    c0.we   = nwk;
    c0.r    = 0;
    c0.ioff = 0;
    cur_load<kWk1, 1>(c0, s_wk, wi0);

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
        bf16x4 qr[36];
        int qrw = -1;
        if(qkc.wk < nwk)
        {
            const int2 lo   = item_out<kWk1, 1>(s_wl, wi0, qkc.wk);
            const short* qb = q + (size_t(lo.y) * 16 + c16) * kRow;
#pragma unroll
            for(int j = 0; j < 9; ++j)
#pragma unroll
                for(int a = 0; a < 4; ++a)
                    qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(
                        qb + 64 * j + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
            qrw = lo.y;
        }
        kv_load(pf[0], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk1, 1>(ldc, 4, s_wk, wi0);
        kv_load(pf[1], ldc, nwk, s_idx, kv_indices, kv, tokc, choff, lane);
        cur_adv<kWk1, 1>(ldc, 4, s_wk, wi0);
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
                while(min(min(hs_ld(&s_pack[0]), hs_ld(&s_pack[1])), min(hs_ld(&s_pack[2]), hs_ld(&s_pack[3]))) < R - NP + 1)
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
                while(hs_ld(&s_mseq[(R - 1) & (NM - 1)]) != R)
                    __builtin_amdgcn_s_sleep(1);
                asm volatile("" ::: "memory");
                mp = s_mm[(R - 1) & (NM - 1)][c16];
            }
            const float mn = fmaxf(bm, mp);
            if(g == 0)
                s_mm[R & (NM - 1)][c16] = mn;
            asm volatile("" ::: "memory");
            if(lane == 0)
                hs_st(&s_mseq[R & (NM - 1)], R + 1);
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
                hs_st(&s_pseq[w], R + 1);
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
        float l  = 0.f;
        int wseq = 0;
        for(int R = 0; R < GR; ++R)
        {
            const int sl = R & (NP - 1);
            while(hs_ld(&s_pseq[sl]) != R + 1)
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
            const bool wline = (rf.x & 6) == 2;
            if(lane == 0 && !wline)
                hs_st(&s_pack[pw], R + 1);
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
                    write_partial<4, 2>(split_out, rf.y, s_kv[sl], s_wseq, pw, wseq, lane,
                                        [&](int t, int e, int& ln, int& part, f32x4& v) {
                                            ln   = 32 * g + 2 * c16 + (pw & 1);
                                            part = 2 * qq + e;
                                            v    = f32x4{o[4 * e + 0][t] * rinv * kvs, o[4 * e + 1][t] * rinv * kvs,
                                                      o[4 * e + 2][t] * rinv * kvs, o[4 * e + 3][t] * rinv * kvs};
                                        });
                    if(lane == 0)
                        hs_st(&s_pack[pw], R + 1);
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

__device__ __forceinline__ void kswap(const u32x4& r, u32x2& lo, u32x2& hi, int g)
{
    const bool od = (g & 1) != 0;
    const int x0 = int(od ? r[0] : r[2]), x1 = int(od ? r[1] : r[3]);
    const int y0 = __builtin_amdgcn_ds_swizzle(x0, 0x401f);
    const int y1 = __builtin_amdgcn_ds_swizzle(x1, 0x401f);
    lo = od ? u32x2{uint32_t(y0), uint32_t(y1)} : u32x2{r[0], r[1]};
    hi = od ? u32x2{r[2], r[3]} : u32x2{uint32_t(y0), uint32_t(y1)};
}
__device__ __forceinline__ void hs_wait_ge(const int* p, int v)
{
    while(hs_ld(p) < v)
        __builtin_amdgcn_s_sleep(1);
    asm volatile("" ::: "memory");
}
__device__ __forceinline__ void hs_pub(int* p, int v, int lane)
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if(lane == 0)
        hs_st(p, v);
    asm volatile("" ::: "memory");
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
    constexpr int kD  = 4;
    constexpr int kDB = 8;
    constexpr int kVS = 528;
    __shared__ __attribute__((aligned(16))) uint8_t s_v[2][16 * kVS];
    __shared__ __attribute__((aligned(16))) u32x2 s_P[kD][64];
    __shared__ __attribute__((aligned(16))) float s_sc[kD][64], s_sum[kD][64], s_mn[kD][64];
    __shared__ __attribute__((aligned(16))) float s_bm[kDB][16];
    __shared__ int s_bf[kDB], s_bseq[kDB];
    __shared__ int2 s_rf[kD];
    __shared__ int s_pseq[kD], s_cons[2], s_wseq[2];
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
    if(threadIdx.x < kDB)
        s_bseq[threadIdx.x] = 0;
    if(threadIdx.x < kD)
        s_pseq[threadIdx.x] = 0;
    if(threadIdx.x < 2)
    {
        s_cons[threadIdx.x] = 0;
        s_wseq[threadIdx.x] = 0;
    }
    const int* wi0 = work_info + size_t(wb + par) * 8;
    const int GR   = load_tables<kWk2, 2, 256>(kv_indices, wi0, nwk, s_wk, s_wl, s_idx);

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
        u32x2 pf[2][18];
        u32x4 pr[2][9];
        const int koff = 16 * ((g >> 1) | ((g & 1) << 1));
        auto gload     = [&](u32x4* dr, const Cur& cc) {
            const bool ok = cc.wk < nwk;
            const int lm1 = ok ? cc.ke - cc.ks - 1 : 0;
            const int ti  = ok ? min(16 * cc.r + c16, lm1) : 0;
            auto rd       = [&](int pg) {
                const uint8_t* bq = kv + size_t(pg) * kRow + koff;
#pragma unroll
                for(int j = 0; j < 9; ++j)
                    dr[j] = *reinterpret_cast<const u32x4*>(bq + 64 * j);
            };
            if(!ok || cc.ioff + cc.ke - cc.ks <= kIdxN)
                rd(s_idx[(ok ? cc.ioff : 0) + ti]);
            else
                rd(kv_indices[cc.ks + ti]);
        };
        bf16x4 qr[36];
        int qwk = -1;
#pragma unroll
        for(int p = 0; p < 2; ++p)
        {
            gload(pr[p], ldc);
            cur_adv<kWk2, 2>(ldc, 2, s_wk, wi0);
        }
#pragma unroll
        for(int j = 0; j < 9; ++j)
            kswap(pr[0][j], pf[0][2 * j], pf[0][2 * j + 1], g);
        const int vro = c16 * kVS + 16 * g;
        float mq      = NEGM;
        auto qround   = [&](auto P, int r) {
            constexpr int pp = decltype(P)::value;
            const int2 lo    = item_out<kWk2, 2>(s_wl, wi0, qkc.wk);
            if(qkc.wk != qwk)
            {
                const short* qb = q + (size_t(lo.y) * 16 + c16) * kRow;
#pragma unroll
                for(int j = 0; j < 9; ++j)
#pragma unroll
                    for(int a = 0; a < 4; ++a)
                        qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(
                            qb + 64 * j + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
                qwk = qkc.wk;
            }
            f32x4 sv = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for(int i = 0; i < 36; ++i)
            {
                const int j = i >> 2, t = i & 3;
                sv = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    fp8x4_to_bf16x4(pf[pp][2 * j + (t >> 1)][t & 1]), qr[i], sv, 0, 0, 0);
            }
#pragma unroll
            for(int t = 0; t < 4; ++t)
                if(16 * qkc.r + 4 * g + t >= qkc.ke - qkc.ks)
                    sv[t] = NINF;
            float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
            bm       = fmaxf(bm, __shfl_xor(bm, 16));
            bm       = fmaxf(bm, __shfl_xor(bm, 32));
            const bool end = qkc.r + 1 == qkc.nr;
            const bool dir = lo.x < 0;
            const int eb   = r & (kDB - 1);
            if(g == 0)
                s_bm[eb][c16] = bm;
            if(lane == 0)
                s_bf[eb] = 1 | (end ? 2 : 0);
            hs_pub(&s_bseq[eb], r + 1, lane);
#pragma unroll
            for(int j = 0; j < 9; ++j)
                kswap(pr[pp ^ 1][j], pf[pp ^ 1][2 * j], pf[pp ^ 1][2 * j + 1], g);
            cur_adv<kWk2, 2>(qkc, 2, s_wk, wi0);
            if(r >= 1)
            {
                const int e1 = (r - 1) & (kDB - 1);
                hs_wait_ge(&s_bseq[e1], r);
                const float bo  = s_bm[e1][c16];
                const int fo    = s_bf[e1];
                const float mnj = fmaxf(bo, mq);
                const float nx  = (fo & 2) ? NEGM : mnj;
                mq              = (fo & 1) ? nx : mq;
            }
            const float mp = mq;
            const float mn = fmaxf(bm, mq);
            mq             = end ? NEGM : mn;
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
            if(r >= 2)
            {
                hs_wait_ge(&s_cons[0], r - 1);
                hs_wait_ge(&s_cons[1], r - 1);
            }
            const int e = r & (kD - 1);
#pragma unroll
            for(int j = 0; j < 8; ++j)
                *reinterpret_cast<u32x4*>(s_v[r & 1] + vro + 64 * j) =
                    u32x4{pf[pp][2 * j][0], pf[pp][2 * j][1], pf[pp][2 * j + 1][0], pf[pp][2 * j + 1][1]};
            s_P[e][lane]   = __builtin_bit_cast(u32x2, pa);
            s_sc[e][lane]  = sc;
            s_mn[e][lane]  = mn;
            s_sum[e][lane] = sum;
            if(lane == 0)
                s_rf[e] = int2{1 | (end ? 2 : 0) | (dir ? 4 : 0), dir ? lo.y : lo.x};
            hs_pub(&s_pseq[e], r + 1, lane);
            gload(pr[pp], ldc);
            cur_adv<kWk2, 2>(ldc, 2, s_wk, wi0);
        };
        const int nown = (GR - w + 1) / 2;
        int i          = 0;
        for(; i + 1 < nown; i += 2)
        {
            qround(IC<0>{}, w + 2 * i);
            qround(IC<1>{}, w + 2 * (i + 1));
        }
        if(i < nown)
            qround(IC<0>{}, w + 2 * i);
    }
    else
    {
        const int pw = w - 2;
        const int qq = pw & 1;
        f32x4 o[2][8];
#pragma unroll
        for(int u = 0; u < 2; ++u)
#pragma unroll
            for(int n = 0; n < 8; ++n)
                o[u][n] = f32x4{0.f, 0.f, 0.f, 0.f};
        float l        = 0.f;
        const int voff = 64 * (c16 >> 1) + 16 * (2 * (c16 & 1) + qq);
        int wseq       = 0;
        for(int r = 0; r < GR; ++r)
        {
            const int e = r & (kD - 1);
            hs_wait_ge(&s_pseq[e], r + 1);
            const int2 rf   = s_rf[e];
            const bf16x4 pa = __builtin_bit_cast(bf16x4, s_P[e][lane]);
            const float sc  = s_sc[e][lane];
            const float sum = s_sum[e][lane];
            const float mn  = s_mn[e][lane];
            u32x2 rvb[4][2];
            const uint8_t* sl = s_v[r & 1] + voff;
#pragma unroll
            for(int t = 0; t < 4; ++t)
            {
                const u32x4 x = *reinterpret_cast<const u32x4*>(sl + (4 * g + t) * kVS);
                rvb[t][0]     = u32x2{x[0], x[1]};
                rvb[t][1]     = u32x2{x[2], x[3]};
            }
            const bool wline = (rf.x & 6) == 2;
            if(!wline)
                hs_pub(&s_cons[pw], r + 1, lane);
            bf16x4 v4[2][2][4];
#pragma unroll
            for(int u = 0; u < 2; ++u)
#pragma unroll
                for(int ee = 0; ee < 2; ++ee)
                    cvt4x4(rvb[0][u][ee], rvb[1][u][ee], rvb[2][u][ee], rvb[3][u][ee], v4[u][ee]);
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
                for(int ee = 0; ee < 2; ++ee)
#pragma unroll
                    for(int b = 0; b < 4; ++b)
                        o[u][4 * ee + b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                            v4[u][ee][b], pa, o[u][4 * ee + b], 0, 0, 0);
            if(rf.x & 2)
            {
                float L = 0.f;
#pragma unroll
                for(int gg = 0; gg < 4; ++gg)
                    L = __shfl(l, c16 + 16 * gg) + L;
                const float rinv = __builtin_amdgcn_rcpf(L == 0.f ? 1.f : L);
                if(!(rf.x & 4))
                {
                    write_partial<2, 4>(split_out, rf.y, s_v[r & 1], s_wseq, pw, wseq, lane,
                                        [&](int t, int j, int& ln, int& part, f32x4& v) {
                                            const int u = j >> 1, ee = j & 1;
                                            ln   = 32 * g + 2 * c16 + u;
                                            part = 2 * qq + ee;
                                            v    = f32x4{o[u][4 * ee + 0][t] * rinv * kvs, o[u][4 * ee + 1][t] * rinv * kvs,
                                                      o[u][4 * ee + 2][t] * rinv * kvs, o[u][4 * ee + 3][t] * rinv * kvs};
                                        });
                    hs_pub(&s_cons[pw], r + 1, lane);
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
                        for(int ee = 0; ee < 2; ++ee)
#pragma unroll
                            for(int b = 0; b < 4; ++b)
#pragma unroll
                                for(int t = 0; t < 4; ++t)
                                    ob[pv_dim(4 * g + t, 16 * qq + 4 * (2 * u + ee) + b)] =
                                        f32_to_bf16(o[u][4 * ee + b][t] * rinv * kvs);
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


__device__ __forceinline__ void store_lines(float* __restrict__ split_out, int loc, const uint8_t* s_v, int t, int tid)
{
#pragma unroll
    for(int kk = 0; kk < 2; ++kk)
    {
        const int cidx = 256 * kk + tid;
        const int ln = cidx >> 2, part = cidx & 3;
        const f32x4 x = *reinterpret_cast<const f32x4*>(s_v + 80 * ln + 16 * part);
        const int hc = (ln >> 1) & 15, gg = ln >> 5, ty = ln & 1;
        *reinterpret_cast<f32x4*>(split_out + (size_t(loc) * 16 + hc) * 512 + 64 * (2 * gg + (t >> 1)) + 16 * (t & 1) + 32 * ty + 4 * part) = x;
    }
}

__global__ __launch_bounds__(256, 4) void mla_decode_a16w8_qh16_gfx942_kernel_3(
    const uint8_t* __restrict__ kv,
    const int* __restrict__ kv_indices,
    const short* __restrict__ q,
    const int* __restrict__ work_indptr,
    const int* __restrict__ work_info,
    float* __restrict__ split_out,
    float* __restrict__ split_lse,
    short* __restrict__ out,
    float scalar,
    const float* __restrict__ kv_scale,
    int num_workers)
{
#pragma clang fp contract(off)
    __shared__ __attribute__((aligned(16))) uint8_t s_v[16 * kRS];
    __shared__ __attribute__((aligned(16))) u32x2 s_P[64];
    __shared__ __attribute__((aligned(16))) float s_sc[64], s_sum[64], s_mn[64];
    const int lane = threadIdx.x & 63;
    const int tid  = threadIdx.x;
    const int w    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int g = lane >> 4, c16 = lane & 15;

    const float L2E  = __builtin_bit_cast(float, 0x3fb8aa3bu);
    const float kvs  = kv_scale[0];
    const float c    = (scalar * L2E) * kvs;
    const float s64  = scalar * kvs;
    const float s63  = __builtin_amdgcn_rcpf(L2E);
    const float NEGM = __builtin_bit_cast(float, 0xff7fffffu);
    const float NINF = __builtin_bit_cast(float, 0xff800000u);

    const int nit = __builtin_amdgcn_readfirstlane(work_indptr[num_workers]);
    if(const int k = blockIdx.x; k < nit)
    {
        const int* wi  = work_info + size_t(k) * 8;
        const int loc  = __builtin_amdgcn_readfirstlane(wi[1]);
        const int qrow = __builtin_amdgcn_readfirstlane(wi[2]);
        const int ks   = __builtin_amdgcn_readfirstlane(wi[4]);
        const int len  = __builtin_amdgcn_readfirstlane(wi[5]) - ks;
        const int nr   = (len + 15) / 16;
        if(nr <= 0)
            return;
        if(w == 0)
        {
            bf16x4 qr[36];
            {
                const short* qb = q + (size_t(qrow) * 16 + c16) * kRow;
#pragma unroll
                for(int j = 0; j < 9; ++j)
#pragma unroll
                    for(int a = 0; a < 4; ++a)
                        qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(qb + 64 * j + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
            }
            float mq           = NEGM;
            const uint8_t* krw = s_v + 576 * c16 + 16 * (c16 >> 2) + 16 * g;
            u32x4 kn           = {0u, 0u, 0u, 0u};
            for(int r = 0; r < nr; ++r)
            {
                bar_lds();
                f32x4 sv = {0.f, 0.f, 0.f, 0.f};
                kn       = *reinterpret_cast<const u32x4*>(krw);
#pragma unroll
                for(int j = 0; j < 9; ++j)
                {
                    const u32x4 kq = kn;
                    if(j < 8)
                        kn = *reinterpret_cast<const u32x4*>(krw + 64 * (j + 1));
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        sv = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(fp8x4_to_bf16x4(kq[t]), qr[4 * j + t], sv, 0, 0, 0);
                }
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    if(16 * r + 4 * g + t >= len)
                        sv[t] = NINF;
                float bm = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
                bm       = fmaxf(bm, __shfl_xor(bm, 16));
                bm       = fmaxf(bm, __shfl_xor(bm, 32));
                const bool end = r + 1 == nr;
                const float mp = mq;
                const float mn = fmaxf(bm, mq);
                mq             = end ? NEGM : mn;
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
                s_P[lane]   = __builtin_bit_cast(u32x2, pa);
                s_sc[lane]  = sc;
                s_sum[lane] = sum;
                s_mn[lane]  = mn;
                bar_lds();
            }
            if(loc >= 0)
            {
#pragma unroll
                for(int t = 0; t < 4; ++t)
                {
                    bar_lds();
                    store_lines(split_out, loc, s_v, t, tid);
                    bar_lds();
                }
            }
        }
        else
        {
            const int ng = w == 3 ? 2 : 3;
            f32x4 o[3][4];
#pragma unroll
            for(int i = 0; i < 3; ++i)
#pragma unroll
                for(int b = 0; b < 4; ++b)
                    o[i][b] = f32x4{0.f, 0.f, 0.f, 0.f};
            float l = 0.f;
            uint32_t xr[3][4];
#pragma unroll
            for(int i = 0; i < 3; ++i)
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    xr[i][t] = 0u;
            bf16x4 pa = {0, 0, 0, 0};
            float sc = 1.f, sum = 0.f, mn = 0.f;
            auto pvstep = [&]() {
#pragma clang fp contract(off)
                const float lsc = sc * l;
                l               = sum + lsc;
#pragma unroll
                for(int i = 0; i < 3; ++i)
                    if(i < ng)
                    {
                        bf16x4 v4[4];
                        cvt4x4(xr[i][0], xr[i][1], xr[i][2], xr[i][3], v4);
#pragma unroll
                        for(int b = 0; b < 4; ++b)
                            o[i][b] = o[i][b] * sc;
#pragma unroll
                        for(int b = 0; b < 4; ++b)
                            o[i][b] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v4[b], pa, o[i][b], 0, 0, 0);
                    }
            };
            uint8_t* wlo       = s_v + 576 * c16 + 16 * (c16 >> 2) + 192 * (w - 1) + 8 * (g < 2 ? 4 * g : 4 * g - 7);
            uint8_t* whi       = s_v + 576 * c16 + 16 * (c16 >> 2) + 192 * (w - 1) + 8 * (g < 2 ? 4 * g + 2 : 4 * g - 5);
            const uint8_t* vb2 = s_v + (4 * 576 + 16) * g + 64 * (c16 >> 1) + 32 * (c16 & 1) + 12 * (w - 1);
            const int goff     = 192 * (w - 1) + 16 * g;
            auto pgl           = [&](int r) -> int {
                const int ti = 16 * (r < nr ? r : nr - 1) + c16;
                return kv_indices[ks + (ti < len ? ti : len - 1)];
            };
            u32x4 d[3];
            int pgn = pgl(0);
            {
                const uint8_t* row = kv + size_t(pgn) * kRow + goff;
#pragma unroll
                for(int j = 0; j < 3; ++j)
                    d[j] = *reinterpret_cast<const u32x4*>(row + 64 * j);
            }
            pgn = pgl(1);
            for(int r = 0; r < nr; ++r)
            {
#pragma unroll
                for(int j = 0; j < 3; ++j)
                {
                    *reinterpret_cast<u32x2*>(wlo + 64 * j) = u32x2{d[j][0], d[j][1]};
                    *reinterpret_cast<u32x2*>(whi + 64 * j) = u32x2{d[j][2], d[j][3]};
                }
                bar_lds();
                if(r + 1 < nr)
                {
                    const uint8_t* row = kv + size_t(pgn) * kRow + goff;
#pragma unroll
                    for(int j = 0; j < 3; ++j)
                        d[j] = *reinterpret_cast<const u32x4*>(row + 64 * j);
                    pgn = pgl(r + 2);
                }
                if(r > 0)
                    pvstep();
#pragma unroll
                for(int i = 0; i < 3; ++i)
                    if(i < ng)
                    {
#pragma unroll
                        for(int t = 0; t < 4; ++t)
                            xr[i][t] = *reinterpret_cast<const uint32_t*>(vb2 + 576 * t + 4 * i);
                    }
                bar_lds();
                pa  = __builtin_bit_cast(bf16x4, s_P[lane]);
                sc  = s_sc[lane];
                sum = s_sum[lane];
                mn  = s_mn[lane];
            }
            pvstep();
            float L = 0.f;
#pragma unroll
            for(int gg = 0; gg < 4; ++gg)
                L = __shfl(l, c16 + 16 * gg) + L;
            const float rinv = __builtin_amdgcn_rcpf(L == 0.f ? 1.f : L);
            if(loc >= 0)
            {
                uint8_t* Fb = s_v + 80 * (2 * (16 * g + c16));
#pragma unroll
                for(int t = 0; t < 4; ++t)
                {
#pragma unroll
                    for(int i = 0; i < 3; ++i)
                        if(i < ng)
                        {
                            const int gid = 3 * (w - 1) + i;
                            const int qq = (gid >> 2) & 1, wd = gid & 3;
                            *reinterpret_cast<f32x4*>(Fb + 80 * (wd >> 1) + 32 * qq + 16 * (wd & 1)) =
                                f32x4{o[i][0][t] * rinv * kvs, o[i][1][t] * rinv * kvs, o[i][2][t] * rinv * kvs, o[i][3][t] * rinv * kvs};
                        }
                    bar_lds();
                    store_lines(split_out, loc, s_v, t, tid);
                    bar_lds();
                }
                if(w == 1 && g == 0)
                    split_lse[size_t(loc) * 16 + c16] = __builtin_fmaf(__builtin_amdgcn_logf(L), s63, mn * s64);
            }
            else
            {
                short* ob = out + (size_t(qrow) * 16 + c16) * 512;
#pragma unroll
                for(int i = 0; i < 3; ++i)
                    if(i < ng)
                    {
                        const int gid = 3 * (w - 1) + i;
#pragma unroll
                        for(int b = 0; b < 4; ++b)
#pragma unroll
                            for(int t = 0; t < 4; ++t)
                                ob[pv_dim(4 * g + t, 4 * gid + b)] = f32_to_bf16(o[i][b][t] * rinv * kvs);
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
                         hipStream_t stream,
                         int max_items)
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
        hipLaunchKernelGGL(mla_decode_a16w8_qh16_gfx942_kernel_3,
                           dim3(max_items),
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
                           kv_scale,
                           num_workers);
    return hipGetLastError();
}

} // namespace aiter_mla_a16w8_qh16_gfx942
