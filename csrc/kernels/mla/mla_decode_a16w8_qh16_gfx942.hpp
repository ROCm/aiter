#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace aiter_mla_a16w8_qh16_gfx942 {

typedef short bf16x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

constexpr int kRow = 576;
constexpr int kRS  = 656;

template <int N>
struct IC
{
    static constexpr int value = N;
};

__device__ __forceinline__ f32x2 cvt_lo(uint32_t w) { return __builtin_amdgcn_cvt_pk_f32_fp8(w, false); }
__device__ __forceinline__ f32x2 cvt_hi(uint32_t w) { return __builtin_amdgcn_cvt_pk_f32_fp8(w, true); }

__device__ __forceinline__ void bar_lds() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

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

__device__ __forceinline__ int pv_dim(int i, int n)
{
    const int qq = n >> 4, wd = (n >> 2) & 3, b = n & 3;
    const int q  = 2 * (i & 1) + qq;
    return 64 * (i >> 1) + (wd < 2 ? 8 * q + 4 * wd + b : 32 + 8 * q + 4 * (wd - 2) + b);
}

__global__ __launch_bounds__(256, 4) void mla_decode_a16w8_qh16_gfx942_kernel(const uint8_t* __restrict__ kv,
                                                                               const int* __restrict__ kv_indices,
                                                                               const short* __restrict__ q,
                                                                               const int* __restrict__ work_indptr,
                                                                               const int* __restrict__ work_info,
                                                                               float* __restrict__ logits,
                                                                               float* __restrict__ lse_out,
                                                                               short* __restrict__ out,
                                                                               float scalar,
                                                                               const float* __restrict__ kv_scale,
                                                                               int num_workers)
{
#pragma clang fp contract(off)
    __shared__ __attribute__((aligned(16))) uint8_t s_v[16 * kRS];
    __shared__ __attribute__((aligned(16))) u32x4 s_pq[128];
    __shared__ __attribute__((aligned(16))) f32x4 s_h[128];
    __shared__ __attribute__((aligned(16))) float s_mn[64];
    __shared__ __attribute__((aligned(16))) uint32_t s_fl[4];
    const int lane   = threadIdx.x & 63;
    const int tid    = threadIdx.x;
    const int w      = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6) & 3;
    const int g      = lane >> 4, c16 = lane & 15;
    const float L2E  = __builtin_bit_cast(float, 0x3fb8aa3bu);
    const float kvs  = kv_scale[0];
    const float c    = (scalar * L2E) * kvs;
    const float s64  = scalar * kvs;
    const float s63  = __builtin_amdgcn_rcpf(L2E);
    const float NEGM = __builtin_bit_cast(float, 0xff7fffffu);
    const float NINF = __builtin_bit_cast(float, 0xff800000u);
    if(int(blockIdx.x) >= __builtin_amdgcn_readfirstlane(work_indptr[num_workers]))
        return;
    const int* wi  = work_info + size_t(blockIdx.x) * 8;
    const int loc  = __builtin_amdgcn_readfirstlane(wi[1]);
    const int qrow = __builtin_amdgcn_readfirstlane(wi[2]);
    const int ks   = __builtin_amdgcn_readfirstlane(wi[4]);
    const int ke   = __builtin_amdgcn_readfirstlane(wi[5]);
    const int len  = ke - ks;
    const int nr   = (len + 15) / 16;
    if(nr <= 0)
        return;

    auto wr_lines = [&](int t) {
        int tq = tid;
        asm volatile("" : "+v"(tq));
#pragma unroll
        for(int kk = 0; kk < 2; ++kk)
        {
            const int cidx = 256 * kk + tq;
            const int Ln = cidx >> 2, part = cidx & 3;
            const f32x4 x = *reinterpret_cast<const f32x4*>(s_v + 80 * Ln + 16 * part);
            const int hc = (Ln >> 1) & 15, gg = Ln >> 5, ty = Ln & 1;
            float* dst = logits + (size_t(loc) * 16 + hc) * 512 + 64 * (2 * gg + (t >> 1)) + 16 * (t & 1) + 32 * ty + 4 * part;
            *reinterpret_cast<f32x4*>(dst) = x;
        }
    };
    auto wait_fl = [&](int kk) {
        for(;;)
        {
            asm volatile("" ::: "memory");
            const u32x4 f     = *reinterpret_cast<const u32x4*>(s_fl);
            const uint32_t m0 = __builtin_amdgcn_readfirstlane(f[0]), m1 = __builtin_amdgcn_readfirstlane(f[1]);
            const uint32_t m2 = __builtin_amdgcn_readfirstlane(f[2]), m3 = __builtin_amdgcn_readfirstlane(f[3]);
            const uint32_t ma = m0 < m1 ? m0 : m1, mb = m2 < m3 ? m2 : m3;
            if((ma < mb ? ma : mb) > uint32_t(kk))
                break;
        }
    };
    auto pgl = [&](int r) -> int {
        const int rr = r < nr ? r : nr - 1;
        const int ti = 16 * rr + c16;
        return kv_indices[ks + (ti < len ? ti : len - 1)];
    };

    auto qkw = [&](auto WT) {
#pragma clang fp contract(off)
        constexpr int W  = decltype(WT)::value;
        constexpr int jb = W == 0 ? 0 : 5;
        constexpr int nj = W == 0 ? 5 : 4;
        constexpr int cb = W == 0 ? 0 : 5;
        constexpr int cn = W == 0 ? 5 : 4;
        bf16x4 qr[36];
        const float cl = c;
        {
            const short* qb = q + (size_t(qrow) * 16 + c16) * kRow;
#pragma unroll
            for(int j = 0; j < 9; ++j)
                if(j < cn)
                {
#pragma unroll
                    for(int a = 0; a < 4; ++a)
                        qr[4 * j + a] = *reinterpret_cast<const bf16x4*>(qb + 64 * (cb + j) + 32 * (a >> 1) + 4 * (a & 1) + 8 * g);
                }
                else
                {
#pragma unroll
                    for(int a = 0; a < 4; ++a)
                        qr[4 * j + a] = bf16x4{0, 0, 0, 0};
                }
        }
#pragma unroll
        for(int i = 0; i < 36; ++i)
            if(i < 4 * cn)
            {
                const u32x2 t2 = __builtin_bit_cast(u32x2, qr[i]);
                uint32_t a0 = t2[0], a1 = t2[1];
                asm volatile("" ::"v"(a0), "v"(a1));
            }
        const uint8_t* krw = s_v + 576 * c16 + 16 * (c16 >> 2) + 64 * cb + 16 * g;
        uint8_t* wlo       = s_v + 576 * c16 + 16 * (c16 >> 2) + 64 * jb + 8 * (g < 2 ? 4 * g : 4 * g - 7);
        uint8_t* whi       = s_v + 576 * c16 + 16 * (c16 >> 2) + 64 * jb + 8 * (g < 2 ? 4 * g + 2 : 4 * g - 5);
        const int goff     = 64 * jb + 16 * g;
        u32x4 d[9];
#pragma unroll
        for(int j = 0; j < 9; ++j)
            d[j] = u32x4{0u, 0u, 0u, 0u};
        int pgn = pgl(0);
        {
            const uint8_t* row = kv + size_t(pgn) * kRow + goff;
#pragma unroll
            for(int j = 0; j < 9; ++j)
                if(j < nj)
                    d[j] = *reinterpret_cast<const u32x4*>(row + 64 * j);
            pgn = pgl(1);
        }
        auto issue = [&](int kk) {
            if(kk + 1 < nr)
            {
                const uint32_t ro = uint32_t(pgn) * uint32_t(kRow) + uint32_t(goff);
                const uint8_t* row = kv + size_t(ro);
#pragma unroll
                for(int j = 0; j < 9; ++j)
                    if(j < nj)
                        d[j] = *reinterpret_cast<const u32x4*>(row + 64 * j);
                const int r2      = kk + 2 < nr ? kk + 2 : nr - 1;
                const int ti      = 16 * r2 + c16;
                const uint32_t ix = uint32_t(ks + (ti < len ? ti : len - 1)) * 4u;
                pgn = *reinterpret_cast<const int*>(reinterpret_cast<const uint8_t*>(kv_indices) + size_t(ix));
            }
        };
        auto wslot = [&]() {
#pragma unroll
            for(int j = 0; j < 9; ++j)
                if(j < nj)
                {
                    *reinterpret_cast<u32x2*>(wlo + 64 * j) = u32x2{d[j][0], d[j][1]};
                    *reinterpret_cast<u32x2*>(whi + 64 * j) = u32x2{d[j][2], d[j][3]};
                }
        };
        auto chain = [&](f32x4 sv, const u32x4* kk) -> f32x4 {
#pragma unroll
            for(int j = 0; j < 9; ++j)
                if(j < cn)
                {
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        sv = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(fp8x4_to_bf16x4(kk[j][t]), qr[4 * j + t], sv, 0, 0, 0);
                }
            return sv;
        };
        if(lane == 0)
            s_fl[W] = 0u;
        wslot();
        if constexpr(W == 0)
        {
            for(int kk = 0; kk < nr; ++kk)
            {
                bar_lds();
                u32x4 kq[8];
                issue(kk);
#pragma unroll
                for(int j = 0; j < cn; ++j)
                    kq[j] = *reinterpret_cast<const u32x4*>(krw + 64 * j);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if(lane == 0)
                    s_fl[0] = uint32_t(kk + 1);
                const f32x4 sv = chain(f32x4{0.f, 0.f, 0.f, 0.f}, kq);
                s_h[64 * (kk & 1) + lane] = sv;
                if(kk + 1 < nr)
                {
                    wait_fl(kk);
                    wslot();
                }
            }
            bar_lds();
            bar_lds();
        }
        else
        {
            float mq = NEGM;
            u32x4 ko[5], kn[5];
#pragma unroll
            for(int j = 0; j < cn; ++j)
                ko[j] = kn[j] = u32x4{0u, 0u, 0u, 0u};
            auto rnd = [&](int kk, u32x4 (&ko)[5], u32x4 (&kn)[5]) {
                bar_lds();
                issue(kk);
#pragma unroll
                for(int j = 0; j < cn; ++j)
                    kn[j] = ko[j];
                if(kk < nr)
                {
#pragma unroll
                    for(int j = 0; j < cn; ++j)
                        kn[j] = *reinterpret_cast<const u32x4*>(krw + 64 * j);
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    if(lane == 0)
                        s_fl[1] = uint32_t(kk + 1);
                }
                if(kk >= 1)
                {
                    const int r = kk - 1;
                    f32x4 sv    = chain(s_h[64 * (r & 1) + lane], ko);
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
                    const float dd = (__builtin_bit_cast(uint32_t, mp) == 0xff7fffffu) ? 0.f : mp - mn;
                    const float sc = __builtin_amdgcn_exp2f(cl * dd);
                    const float mc = cl * mn;
                    float pv[4];
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        pv[t] = __builtin_amdgcn_exp2f(__builtin_fmaf(sv[t], cl, -mc));
                    float sum = pv[1] + pv[0];
                    sum       = pv[2] + sum;
                    sum       = pv[3] + sum;
                    bf16x4 pa;
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        pa[t] = f32_to_bf16(pv[t]);
                    const u32x2 pw = __builtin_bit_cast(u32x2, pa);
                    s_pq[64 * (r & 1) + lane] = u32x4{pw[0], pw[1], __float_as_uint(sc), __float_as_uint(sum)};
                    if(end)
                        s_mn[lane] = mn;
                }
#pragma unroll
                for(int j = 0; j < cn; ++j)
                    ko[j] = kn[j];
                if(kk + 1 < nr)
                {
                    wait_fl(kk);
                    wslot();
                }
            };
            for(int kk = 0; kk <= nr; ++kk)
                rnd(kk, ko, kn);
            bar_lds();
        }
        if(loc >= 0)
        {
#pragma unroll
            for(int t = 0; t < 4; ++t)
            {
                bar_lds();
                wr_lines(t);
                bar_lds();
            }
        }
    };

    if(w == 0)
        qkw(IC<0>{});
    else if(w == 1)
        qkw(IC<1>{});
    else
    {
        const int qq = w - 2;
        f32x4 o[4][4];
#pragma unroll
        for(int i = 0; i < 4; ++i)
#pragma unroll
            for(int b = 0; b < 4; ++b)
                o[i][b] = f32x4{0.f, 0.f, 0.f, 0.f};
        float l = 0.f;
        u32x4 xv[2][4];
#pragma unroll
        for(int p = 0; p < 2; ++p)
#pragma unroll
            for(int t = 0; t < 4; ++t)
                xv[p][t] = u32x4{0u, 0u, 0u, 0u};
        bf16x4 pa = {0, 0, 0, 0};
        float sc = 1.f, sum = 0.f;
        const uint8_t* vbq = s_v + (4 * 576 + 16) * g + 64 * (c16 >> 1) + 32 * (c16 & 1) + 16 * qq;
        auto pvstep = [&](const u32x4* x) {
#pragma clang fp contract(off)
            const float lsc = sc * l;
            l               = sum + lsc;
            if(__builtin_amdgcn_ballot_w64(sc != 1.0f) != 0ull)
            {
#pragma unroll
                for(int i = 0; i < 4; ++i)
#pragma unroll
                    for(int b = 0; b < 4; ++b)
                        o[i][b] = o[i][b] * sc;
            }
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
#pragma unroll
                for(int h = 0; h < 2; ++h)
                {
                    f32x2 f[4];
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        f[t] = h ? cvt_hi(x[t][i]) : cvt_lo(x[t][i]);
#pragma unroll
                    for(int e = 0; e < 2; ++e)
                    {
                        bf16x4 v;
#pragma unroll
                        for(int t = 0; t < 4; ++t)
                            v[t] = short(__float_as_uint(f[t][e]) >> 16);
                        o[i][2 * h + e] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v, pa, o[i][2 * h + e], 0, 0, 0);
                    }
                }
            }
        };
        if(lane == 0)
            s_fl[w] = 0u;
        auto beat = [&](auto P, int kk) {
            constexpr int p = decltype(P)::value;
            bar_lds();
            if(kk >= 2)
            {
                const u32x4 pq = s_pq[64 * p + lane];
                pa             = __builtin_bit_cast(bf16x4, u32x2{pq[0], pq[1]});
                sc             = __builtin_bit_cast(float, uint32_t(pq[2]));
                sum            = __builtin_bit_cast(float, uint32_t(pq[3]));
                pvstep(xv[p]);
            }
            if(kk < nr)
            {
#pragma unroll
                for(int t = 0; t < 4; ++t)
                    xv[p][t] = *reinterpret_cast<const u32x4*>(vbq + 576 * t);
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                if(lane == 0)
                    s_fl[w] = uint32_t(kk + 1);
            }
        };
        int kk = 0;
        for(; kk + 1 <= nr + 1; kk += 2)
        {
            beat(IC<0>{}, kk);
            beat(IC<1>{}, kk + 1);
        }
        if(kk <= nr + 1)
            beat(IC<0>{}, kk);
        const float mn = s_mn[lane];
        float L        = 0.f;
#pragma unroll
        for(int gg = 0; gg < 4; ++gg)
            L = __shfl(l, c16 + 16 * gg) + L;
        const float rinv = __builtin_amdgcn_rcpf(L == 0.f ? 1.f : L);
        if(loc < 0)
        {
            int cq = c16, gq = g;
            asm volatile("" : "+v"(cq), "+v"(gq));
            short* od = out + (size_t(qrow) * 16 + cq) * 512;
#pragma unroll
            for(int i = 0; i < 4; ++i)
            {
                const int gid = 4 * qq + i;
#pragma unroll
                for(int b = 0; b < 4; ++b)
#pragma unroll
                    for(int t = 0; t < 4; ++t)
                        od[pv_dim(4 * gq + t, 4 * gid + b)] = f32_to_bf16(o[i][b][t] * rinv * kvs);
            }
            return;
        }
        int cq = c16, gq = g;
        asm volatile("" : "+v"(cq), "+v"(gq));
        uint8_t* Fb = s_v + 80 * (2 * (16 * gq + cq));
#pragma unroll
        for(int t = 0; t < 4; ++t)
        {
#pragma unroll
            for(int i = 0; i < 4; ++i)
                *reinterpret_cast<f32x4*>(Fb + 80 * (i >> 1) + 32 * qq + 16 * (i & 1)) =
                    f32x4{o[i][0][t] * rinv * kvs, o[i][1][t] * rinv * kvs, o[i][2][t] * rinv * kvs, o[i][3][t] * rinv * kvs};
            bar_lds();
            wr_lines(t);
            bar_lds();
        }
        if(w == 2 && gq == 0)
            lse_out[size_t(loc) * 16 + cq] = __builtin_fmaf(__builtin_amdgcn_logf(L), s63, mn * s64);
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
                         hipStream_t stream,
                         int max_items)
{
    hipLaunchKernelGGL(mla_decode_a16w8_qh16_gfx942_kernel,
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
