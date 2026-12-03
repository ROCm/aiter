// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Head-dim-32 bf16 flash-attention forward for gfx942 (MI300X).
//
// Design
//  * S^T = K Q^T with v_mfma_f32_32x32x8_bf16, so the accumulator layout of P is already the
//  B-operand layout of
//    O^T = V^T P^T: P never goes through LDS.
//  * A wave owns 32 queries (lane % 32 = query, lane / 32 = h); a block is 8 waves = 256 queries
//  sharing every 64-token
//    K/V tile, so each K/V byte is re-read from L2 half as often as with 128-query tiles.
//  * The reduction orders over d and over kv inside a 32-token block are permuted (consistently for
//  Q/K and for P/V) so
//    that every LDS fragment is one contiguous 32 B read per lane. V is stored transposed in LDS.
//  * Online softmax in the log2 domain; the O rescale is skipped when no row maximum changed; P is
//  converted to bf16 by
//    truncation (v_perm only; set AITER_FMHA_HD32_ROUND_P=1 for round-to-nearest).
//  * Split-KV: blockIdx.z selects a contiguous range of kv tiles; partial (O, lse) go to fp32
//  scratch and a small merge
//    kernel combines them. The caller picks the split count (aiter/ops/mha_hd32.py).
//  * Optional fused RoPE for Q (once per block, ~free). Fusing it for K as well is supported
//  (rope_k > 0) but loses to a
//    standalone pass because every q-block would rotate the same K again; prefer fmha_hd32_rope_k.
#include "aiter_stream.h"
#include "fmha_fwd_hd32.h"
#include <cmath>
#include <cstdlib>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

// P is converted to bf16 by truncation (v_perm only) by default. Round-to-nearest (RNE-like,
// +0x8000 before truncation) is selected at run time with the environment variable
// AITER_FMHA_HD32_ROUND_P=1; both variants are always compiled.

namespace {

#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define FMHA_HD32_HAS_MFMA 1
#else
#define FMHA_HD32_HAS_MFMA 0
#endif

typedef short short4_t __attribute__((ext_vector_type(4)));
typedef float float16_t __attribute__((ext_vector_type(16)));
typedef float float2v __attribute__((ext_vector_type(2)));

constexpr int D        = 32;
constexpr int BN       = 64; // kv tokens per tile
constexpr int BM_WAVES = 8;
constexpr int NT       = BM_WAVES * 64;
constexpr int BM       = BM_WAVES * 32; // queries per block
constexpr int KSTR     = 40; // bf16 elements per K row in LDS (padding against bank conflicts)
constexpr int VSTR     = 80; // bf16 elements per V^T row in LDS

template <bool ROUND_P>
__device__ __forceinline__ uint32_t pack_bf16(float a, float b)
{
    constexpr uint32_t rnd = ROUND_P ? 0x8000u : 0u;
    const uint32_t ua = __float_as_uint(a) + rnd, ub = __float_as_uint(b) + rnd;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u); // high halves of (a, b)
}

__device__ __forceinline__ uint32_t rot_pair(uint32_t w, float c, float s)
{
    const float x0 = __uint_as_float(w << 16), x1 = __uint_as_float(w & 0xffff0000u);
    __hip_bfloat16 a = __float2bfloat16(x0 * c - x1 * s), b = __float2bfloat16(x0 * s + x1 * c);
    return (uint32_t)(*(uint16_t*)&a) | ((uint32_t)(*(uint16_t*)&b) << 16);
}

// rotate 4 adjacent (even, odd) pairs, i.e. 8 bf16 held in a uint4, with 4 (cos, sin) pairs
__device__ __forceinline__ void rot4(uint4& x, const float4* tp)
{
    const float4 t0 = tp[0], t1 = tp[1];
    x.x = rot_pair(x.x, t0.x, t0.y);
    x.y = rot_pair(x.y, t0.z, t0.w);
    x.z = rot_pair(x.z, t1.x, t1.y);
    x.w = rot_pair(x.w, t1.z, t1.w);
}

struct Params
{
    const uint16_t *q, *k, *v;
    uint16_t* o;
    long q_sb, q_sh, q_sn, k_sb, k_sh, k_sn, o_sb, o_sh, o_sn;
    const float* rtab; // [rope_L, 16, 2] or nullptr
    int rope_k, rope_L;
    float rope_invL;
    int H, NQ, NK, tps, nsplit;
    float* opart;
    float* lpart;
    long rows;
    const float* kmax; // [B*H, kmax_n] per-block partial max_k |k|_2 (fp32) for the static softmax
                       // reference, or nullptr (online max)
    int kmax_n;
    int xcd_remap; // 1: remap workgroup ids so each of the 8 XCDs gets contiguous workgroups (same
                   // head -> shared L2)
    float c;       // softmax_scale * log2(e)
};

template <bool ROUND_P>
__global__ void __launch_bounds__(NT, 2) fmha_fwd_hd32_kernel(Params p)
{
#if FMHA_HD32_HAS_MFMA
    __shared__ __align__(16) uint16_t Ks[2][BN * KSTR];
    __shared__ __align__(16) uint16_t Vt[2][D * VSTR];
    const int tid = threadIdx.x, w = tid >> 6, l = tid & 63, lq = l & 31, h = l >> 5;
    int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    if(p.xcd_remap)
    {
        // Workgroups are dispatched round-robin to the 8 XCDs: give each XCD a contiguous range of
        // the linear id so that the q-blocks of one head (which stream the same K / V) run on the
        // same XCD and share its L2.
        const int total = gridDim.x * gridDim.y * gridDim.z;
        const int L     = bx + gridDim.x * (by + gridDim.y * bz);
        const int xcd = L % 8, j = L / 8, per = total / 8, rem = total % 8;
        const int N = (xcd < rem ? xcd * (per + 1) : rem * (per + 1) + (xcd - rem) * per) + j;
        bx          = N % gridDim.x;
        by          = (N / gridDim.x) % gridDim.y;
        bz          = N / (gridDim.x * gridDim.y);
    }
    const int bh = by, b = bh / p.H, hh = bh % p.H;
    const uint16_t* Kp = p.k + b * p.k_sb + hh * p.k_sh;
    const uint16_t* Vp = p.v + b * p.k_sb + hh * p.k_sh;
    const int qrow     = bx * BM + w * 32 + lq;
    const int qld      = qrow < p.NQ ? qrow : p.NQ - 1;

    // Q^T B-operand fragments: d = 16h + 4c + j
    short4_t qf[4];
    float Mb = 0.f; // static softmax reference (log2 domain): c * |q| * max_k |k|  >=  max_k c*s
                    // (Cauchy-Schwarz)
    {
        const uint4* qp =
            (const uint4*)(p.q + b * p.q_sb + hh * p.q_sh + (long)qld * p.q_sn + 16 * h);
        uint4 q0 = qp[0], q1 = qp[1];
        if(p.rtab)
        {
            const float4* tp = (const float4*)(p.rtab + ((long)qld * 16 + 8 * h) * 2);
            rot4(q0, tp);
            rot4(q1, tp + 2);
        }
        if(p.kmax)
        {
            float ss           = 0.f;
            const uint32_t* w0 = (const uint32_t*)&q0;
            const uint32_t* w1 = (const uint32_t*)&q1;
#pragma unroll
            for(int i = 0; i < 4; i++)
            {
                const float a0 = __uint_as_float(w0[i] << 16),
                            a1 = __uint_as_float(w0[i] & 0xffff0000u);
                const float b0 = __uint_as_float(w1[i] << 16),
                            b1 = __uint_as_float(w1[i] & 0xffff0000u);
                ss += a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
            }
            ss += __shfl_xor(ss, 32);
            float km = 0.f; // reduce the per-block partial maxima of this (batch, head)
            for(int j = l; j < p.kmax_n; j += 64)
                km = fmaxf(km, p.kmax[(long)bh * p.kmax_n + j]);
#pragma unroll
            for(int off = 32; off > 0; off >>= 1)
                km = fmaxf(km, __shfl_xor(km, off));
            Mb = p.c * __builtin_sqrtf(ss) * km * 1.001f + 1e-6f;
        }
        qf[0] = *(short4_t*)&q0.x;
        qf[1] = *(short4_t*)&q0.z;
        qf[2] = *(short4_t*)&q1.x;
        qf[3] = *(short4_t*)&q1.z;
    }
    // global -> LDS staging: the first 256 threads each move one 16 B chunk of one K row and one V
    // row per tile
    const int srow = (tid >> 2) & 63, schunk = tid & 3;
    const bool loader = tid < 256;
    // K A-operand row of this lane: rho = lq = 8g' + 4hh + jj  ->  kv offset 16*hh + 4*g' + jj
    const int kv_off = 16 * ((lq >> 2) & 1) + 4 * (lq >> 3) + (lq & 3);

    float m2 = -1e30f,
          lsum =
              0.f; // m2: softmax reference in the log2 domain (running max, or Mb in static mode)
    bool static_mode = false;  // wave-uniform, decided on the first tile
    float16_t o = {}, o1 = {}; // two accumulators halve the dependent MFMA chain
    const int ntiles = (p.NK + BN - 1) / BN;
    const int split = bz, t0 = split * p.tps, t1 = min(ntiles, t0 + p.tps);

    auto gload = [&](int t, uint4& kr, uint4& vr) {
        int r = t * BN + srow;
        r     = r < p.NK ? r : p.NK - 1;
        if(loader)
        {
            kr = *(const uint4*)(Kp + (long)r * p.k_sn + 8 * schunk);
            vr = *(const uint4*)(Vp + (long)r * p.k_sn + 8 * schunk);
            if(p.rtab && r < p.rope_k)
            {
                int rl = r - (int)((float)r * p.rope_invL) *
                                 p.rope_L; // r % rope_L without an integer divide
                rl += (rl < 0 ? p.rope_L : 0);
                rl -= (rl >= p.rope_L ? p.rope_L : 0);
                rot4(kr, (const float4*)(p.rtab + ((long)rl * 16 + 4 * schunk) * 2));
            }
        }
    };
    auto sstore = [&](int buf, const uint4& kr, const uint4& vr) {
        if(!loader)
            return;
        *(uint4*)(&Ks[buf][srow * KSTR + 8 * schunk]) = kr;
        const uint16_t* ve                            = (const uint16_t*)&vr;
#pragma unroll
        for(int i = 0; i < 8; i++)
            Vt[buf][(8 * schunk + i) * VSTR + srow] = ve[i];
    };

    uint4 kr, vr;
    gload(t0, kr, vr);
    sstore(0, kr, vr);
    __syncthreads();
    int cur = 0;
    for(int t = t0; t < t1; t++)
    {
        const bool have_next = t + 1 < t1;
        if(have_next)
            gload(t + 1, kr, vr);

        // S^T = K Q^T : two blocks of 32 kv
        float16_t sacc[2] = {};
#pragma unroll
        for(int bb = 0; bb < 2; bb++)
        {
            const uint4* kp = (const uint4*)(&Ks[cur][(32 * bb + kv_off) * KSTR + 16 * h]);
            uint4 k0 = kp[0], k1 = kp[1];
            short4_t ka[4] = {
                *(short4_t*)&k0.x, *(short4_t*)&k0.z, *(short4_t*)&k1.x, *(short4_t*)&k1.z};
#pragma unroll
            for(int c = 0; c < 4; c++)
                sacc[bb] =
                    __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(ka[c], qf[c], sacc[bb], 0, 0, 0);
        }
        float s[2][16];
#pragma unroll
        for(int bb = 0; bb < 2; bb++)
#pragma unroll
            for(int i = 0; i < 16; i++)
                s[bb][i] = sacc[bb][i];
        if(t == ntiles - 1 && (p.NK % BN) != 0) // ragged last tile: mask tokens >= NK
        {
            const int kvbase = t * BN;
#pragma unroll
            for(int bb = 0; bb < 2; bb++)
#pragma unroll
                for(int i = 0; i < 16; i++)
                    if(kvbase + 32 * bb + 16 * h + i >= p.NK)
                        s[bb][i] = -1e30f;
        }
        float alpha = 1.f;
        auto tile_max2 =
            [&]() { // max of this tile's logits per query (both lane halves), log2 domain
                float mx = s[0][0];
#pragma unroll
                for(int bb = 0; bb < 2; bb++)
#pragma unroll
                    for(int i = 0; i < 16; i++)
                        mx = fmaxf(mx, s[bb][i]);
                mx = fmaxf(mx, __shfl_xor(mx, 32));
                return mx * p.c;
            };
        if(t == t0)
        {
            const float mx2 = tile_max2();
            // static mode needs a K-norm bound and a tight enough first tile: the true max stays
            // within 2^-96 of the reference
            static_mode =
                p.kmax != nullptr && __builtin_amdgcn_ballot_w64(Mb - mx2 < 96.f) == ~0ull;
            m2 = static_mode ? Mb : mx2; // o and lsum are still zero: nothing to rescale
        }
        else if(!static_mode)
        {
            const float mn2 = fmaxf(m2, tile_max2());
            if(__builtin_amdgcn_ballot_w64(mn2 > m2)) // rescale only when some row's max grew
            {
                alpha = __builtin_amdgcn_exp2f(m2 - mn2);
#pragma unroll
                for(int i = 0; i < 16; i++)
                {
                    o[i] *= alpha;
                    o1[i] *= alpha;
                }
            }
            m2 = mn2;
        }
        const float mc   = m2;
        float2v ps2      = {0.f, 0.f};
        const float2v c2 = {p.c, p.c}, mc2 = {-mc, -mc};
        // Streamed: each 4-value chunk goes exp -> bf16 -> PV MFMA at once, so no packed-P array is
        // live across the tile and the exp work of one chunk overlaps the MFMA of the previous one
        // (the fp32 sum is accumulated in the same order as chunk by chunk).
#pragma unroll
        for(int bb = 0; bb < 2; bb++)
        {
            const uint4* vp = (const uint4*)(&Vt[cur][lq * VSTR + 32 * bb + 16 * h]);
            uint4 v0 = vp[0], v1 = vp[1];
            short4_t va[4] = {
                *(short4_t*)&v0.x, *(short4_t*)&v0.z, *(short4_t*)&v1.x, *(short4_t*)&v1.z};
#pragma unroll
            for(int g = 0; g < 4; g++)
            {
                float2v x0 = float2v{s[bb][4 * g], s[bb][4 * g + 1]} * c2 + mc2;
                float2v x1 = float2v{s[bb][4 * g + 2], s[bb][4 * g + 3]} * c2 + mc2;
                float2v e0 = {__builtin_amdgcn_exp2f(x0.x), __builtin_amdgcn_exp2f(x0.y)};
                float2v e1 = {__builtin_amdgcn_exp2f(x1.x), __builtin_amdgcn_exp2f(x1.y)};
                ps2 += e0;
                ps2 += e1;
                uint2 pp =
                    make_uint2(pack_bf16<ROUND_P>(e0.x, e0.y), pack_bf16<ROUND_P>(e1.x, e1.y));
                if(g & 1)
                    o1 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(
                        va[g], *(short4_t*)&pp, o1, 0, 0, 0);
                else
                    o = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(
                        va[g], *(short4_t*)&pp, o, 0, 0, 0);
            }
        }
        lsum = lsum * alpha + (ps2.x + ps2.y);
        if(have_next)
            sstore(cur ^ 1, kr, vr);
        __syncthreads();
        cur ^= 1;
    }
    lsum += __shfl_xor(lsum, 32);
    const float inv = 1.f / lsum;
    if(p.nsplit > 1)
    {
        if(qrow < p.NQ)
        {
            const long rid = (long)bh * p.NQ + qrow;
            float* po      = p.opart + ((long)split * p.rows + rid) * 32;
#pragma unroll
            for(int g = 0; g < 4; g++)
            {
                float4 r;
                r.x                            = (o[4 * g] + o1[4 * g]) * inv;
                r.y                            = (o[4 * g + 1] + o1[4 * g + 1]) * inv;
                r.z                            = (o[4 * g + 2] + o1[4 * g + 2]) * inv;
                r.w                            = (o[4 * g + 3] + o1[4 * g + 3]) * inv;
                *(float4*)(po + 8 * g + 4 * h) = r;
            }
            if(h == 0) // log2-domain lse (__builtin_amdgcn_logf is log2)
                p.lpart[(long)split * p.rows + rid] = m2 + __builtin_amdgcn_logf(lsum);
        }
        return;
    }
    if(qrow < p.NQ)
    {
        uint16_t* op = p.o + b * p.o_sb + hh * p.o_sh + (long)qrow * p.o_sn;
#pragma unroll
        for(int g = 0; g < 4; g++)
        {
            __hip_bfloat16 r[4];
#pragma unroll
            for(int j = 0; j < 4; j++)
                r[j] = __float2bfloat16((o[4 * g + j] + o1[4 * g + j]) * inv);
            *(uint2*)(op + 8 * g + 4 * h) = *(uint2*)r;
        }
    }
#endif
}

__global__ void fmha_fwd_hd32_merge_kernel(Params p)
{
    const long rid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if(rid >= p.rows)
        return;
    float M = -1e30f;
    for(int s = 0; s < p.nsplit; s++)
        M = fmaxf(M, p.lpart[(long)s * p.rows + rid]);
    float acc[32];
    for(int d = 0; d < 32; d++)
        acc[d] = 0.f;
    float den = 0.f;
    for(int s = 0; s < p.nsplit; s++)
    {
        const float wgt = __builtin_amdgcn_exp2f(p.lpart[(long)s * p.rows + rid] - M);
        den += wgt;
        const float4* po = (const float4*)(p.opart + ((long)s * p.rows + rid) * 32);
        for(int i = 0; i < 8; i++)
        {
            float4 x = po[i];
            acc[4 * i] += wgt * x.x;
            acc[4 * i + 1] += wgt * x.y;
            acc[4 * i + 2] += wgt * x.z;
            acc[4 * i + 3] += wgt * x.w;
        }
    }
    const float inv = 1.f / den;
    const int bh = (int)(rid / p.NQ), q = (int)(rid % p.NQ), b = bh / p.H, hh = bh % p.H;
    uint16_t* op = p.o + b * p.o_sb + hh * p.o_sh + (long)q * p.o_sn;
    for(int i = 0; i < 8; i++)
    {
        __hip_bfloat16 r[4];
        for(int j = 0; j < 4; j++)
            r[j] = __float2bfloat16(acc[4 * i + j] * inv);
        *(uint2*)(op + 4 * i) = *(uint2*)r;
    }
}

__global__ void fmha_hd32_rope_rows_kernel(const uint16_t* __restrict__ k,
                                           uint16_t* __restrict__ out,
                                           const float* __restrict__ tab,
                                           long sb,
                                           long sl,
                                           long sh,
                                           long osb,
                                           long osl,
                                           long osh,
                                           int B,
                                           int L,
                                           int H,
                                           int n_rope,
                                           int rope_L)
{
    const long idx   = (long)blockIdx.x * blockDim.x + threadIdx.x; // (b, l, h, 16 B chunk)
    const long total = (long)B * L * H * 4;
    if(idx >= total)
        return;
    const int ch = idx & 3;
    long r       = idx >> 2;
    const int h  = r % H;
    r /= H;
    const int l = r % L;
    const int b = r / L;
    uint4 x     = *(const uint4*)(k + b * sb + (long)l * sl + h * sh + 8 * ch);
    if(l < n_rope)
        rot4(x, (const float4*)(tab + ((long)(l % rope_L) * 16 + 4 * ch) * 2));
    *(uint4*)(out + b * osb + (long)l * osl + h * osh + 8 * ch) = x;
}

// per (batch, head, 256-token block): max over the block's tokens of the L2 norm of the key row
// (fp32 sqrt of the sum of squares of the bf16 values), written to kmax[bh * gridDim.x +
// blockIdx.x]; the main kernel reduces the partials (no zero fill, no atomics)
__global__ void fmha_hd32_kmax_kernel(const uint16_t* __restrict__ k,
                                      float* __restrict__ kmax,
                                      long sb,
                                      long sl,
                                      long sh,
                                      int H,
                                      int L)
{
    const int bh = blockIdx.y, b = bh / H, hh = bh % H;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    float nrm2   = 0.f;
    if(t < L)
    {
        const uint4* kp = (const uint4*)(k + b * sb + hh * sh + t * sl);
#pragma unroll
        for(int i = 0; i < 4; i++)
        {
            const uint4 x       = kp[i];
            const uint32_t w[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for(int j = 0; j < 4; j++)
            {
                const float a = __uint_as_float(w[j] << 16),
                            c = __uint_as_float(w[j] & 0xffff0000u);
                nrm2 += a * a + c * c;
            }
        }
    }
    float v = nrm2;
#pragma unroll
    for(int off = 32; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off));
    __shared__ float red[4];
    if((threadIdx.x & 63) == 0)
        red[threadIdx.x >> 6] = v;
    __syncthreads();
    if(threadIdx.x == 0)
        kmax[(long)bh * gridDim.x + blockIdx.x] =
            __builtin_sqrtf(fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3])));
}

} // namespace

namespace aiter {

void fmha_fwd_hd32(aiter_tensor_t& q,
                   aiter_tensor_t& k,
                   aiter_tensor_t& v,
                   aiter_tensor_t& o,
                   aiter_tensor_t& scratch_o,
                   aiter_tensor_t& scratch_lse,
                   aiter_tensor_t& rope_tab,
                   aiter_tensor_t& kmax,
                   double softmax_scale,
                   int64_t num_splits,
                   int64_t rope_k)
{
    AITER_CHECK(q.is_gpu() && k.is_gpu() && v.is_gpu() && o.is_gpu(),
                "q/k/v/o must be HIP tensors");
    AITER_CHECK(q.dtype() == AITER_DTYPE_bf16 && k.dtype() == AITER_DTYPE_bf16 &&
                    v.dtype() == AITER_DTYPE_bf16 && o.dtype() == AITER_DTYPE_bf16,
                "q/k/v/o must be bf16");
    AITER_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && o.dim() == 4,
                "q/k/v/o must be [B, S, H, D]");
    AITER_CHECK(q.size(3) == D && k.size(3) == D && v.size(3) == D && o.size(3) == D,
                "head dim must be 32");
    AITER_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && o.stride(3) == 1,
                "last dim must be contiguous");
    AITER_CHECK(k.size(0) == q.size(0) && k.size(2) == q.size(2) && v.size(0) == k.size(0) &&
                    v.size(1) == k.size(1) && v.size(2) == k.size(2),
                "q/k/v batch / head mismatch (MQA/GQA not supported)");
    AITER_CHECK(o.size(0) == q.size(0) && o.size(1) == q.size(1) && o.size(2) == q.size(2),
                "o shape mismatch");
    AITER_CHECK(
        (k.size(0) == 1 || k.stride(0) == v.stride(0)) &&
            (k.size(1) == 1 || k.stride(1) == v.stride(1)) &&
            (k.size(2) == 1 || k.stride(2) == v.stride(2)),
        "k and v must have identical strides (the stride of a size-1 dimension does not matter)");
    AITER_CHECK((q.stride(1) * 2) % 16 == 0 && (q.stride(2) * 2) % 16 == 0 &&
                    (q.stride(0) * 2) % 16 == 0 && (k.stride(1) * 2) % 16 == 0 &&
                    (k.stride(2) * 2) % 16 == 0 && (k.stride(0) * 2) % 16 == 0 &&
                    (reinterpret_cast<uintptr_t>(q.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<uintptr_t>(k.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<uintptr_t>(v.data_ptr()) % 16) == 0,
                "q/k/v strides and base pointers must be 16-byte aligned");
    AITER_CHECK(num_splits >= 1, "num_splits must be >= 1");
    // The log2-domain softmax (max taken on c * s, -1e30 masking of the ragged tail, static
    // reference c * |q| * max|k|) is only valid for a positive scale; scale <= 0 gives NaN /
    // unmasked tokens.
    AITER_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0,
                "softmax_scale must be finite and > 0");
    AITER_CHECK(k.size(1) >= 1, "kv length must be >= 1 (softmax over an empty set is undefined)");
    AITER_CHECK(rope_k >= 0, "rope_k must be >= 0");
    // the epilogue stores 8 B (uint2) per lane
    AITER_CHECK((o.stride(0) * 2) % 8 == 0 && (o.stride(1) * 2) % 8 == 0 &&
                    (o.stride(2) * 2) % 8 == 0 &&
                    (reinterpret_cast<uintptr_t>(o.data_ptr()) % 8) == 0,
                "o strides and base pointer must be 8-byte aligned");
    if(q.numel() == 0)
        return; // nothing to compute (an empty grid is an invalid launch)

    Params p;
    p.q = (const uint16_t*)q.data_ptr();
    p.k = (const uint16_t*)k.data_ptr();
    p.v = (const uint16_t*)v.data_ptr();
    p.o = (uint16_t*)o.data_ptr();
    // aiter layout is [B, S, H, D]; the kernel indexes (batch, head, token)
    p.q_sb = q.stride(0);
    p.q_sn = q.stride(1);
    p.q_sh = q.stride(2);
    p.k_sb = k.stride(0);
    p.k_sn = k.stride(1);
    p.k_sh = k.stride(2);
    p.o_sb = o.stride(0);
    p.o_sn = o.stride(1);
    p.o_sh = o.stride(2);
    p.H    = (int)q.size(2);
    p.NQ   = (int)q.size(1);
    p.NK   = (int)k.size(1);
    p.c    = 1.4426950408889634f * (float)softmax_scale;

    p.kmax                     = nullptr;
    p.kmax_n                   = 0;
    static const int xcd_remap = [] {
        const char* e = std::getenv(
            "AITER_FMHA_HD32_XCD"); // on by default; AITER_FMHA_HD32_XCD=0 disables the remap
        return (e != nullptr && e[0] == '0') ? 0 : 1;
    }();
    p.xcd_remap = xcd_remap;
    if(kmax.numel() > 0)
    {
        const size_t bh_n = (size_t)(q.size(0) * q.size(2));
        AITER_CHECK(kmax.dtype() == AITER_DTYPE_fp32 && kmax.numel() % bh_n == 0 &&
                        kmax.numel() >= bh_n,
                    "kmax must be fp32 [B*H, n_blocks] (see fmha_hd32_kmax)");
        p.kmax_n = (int)(kmax.numel() / bh_n);
        AITER_CHECK(p.kmax_n == (int)((k.size(1) + 255) / 256),
                    "kmax must have exactly ceil(Sk/256) blocks per (batch, head): the kernel "
                    "indexes it as [B*H, ceil(Sk/256)]");
        AITER_CHECK(
            rope_k == 0,
            "static softmax bound is computed on the unrotated K: not usable with rope_k > 0");
        p.kmax = (const float*)kmax.data_ptr();
    }
    p.rtab      = nullptr;
    p.rope_k    = 0;
    p.rope_L    = 1;
    p.rope_invL = 1.f;
    if(rope_tab.numel() > 0)
    {
        AITER_CHECK(rope_tab.dtype() == AITER_DTYPE_fp32 && rope_tab.is_contiguous() &&
                        rope_tab.dim() == 3 && rope_tab.size(1) == 16 && rope_tab.size(2) == 2 &&
                        rope_tab.size(0) >= q.size(1),
                    "rope_tab must be fp32 contiguous [L >= Sq, 16, 2]");
        AITER_CHECK(rope_k >= 0 && rope_k <= k.size(1), "rope_k out of range");
        p.rtab      = (const float*)rope_tab.data_ptr();
        p.rope_k    = (int)rope_k;
        p.rope_L    = (int)rope_tab.size(0);
        p.rope_invL = 1.f / (float)p.rope_L;
    }
    else
    {
        AITER_CHECK(rope_k == 0, "rope_k > 0 needs a rope table");
    }

    const int qblocks = (p.NQ + BM - 1) / BM, bhn = (int)(q.size(0) * q.size(2)),
              ntiles = (p.NK + BN - 1) / BN;
    p.tps            = (ntiles + (int)num_splits - 1) / (int)num_splits;
    p.nsplit         = (ntiles + p.tps - 1) / p.tps; // drop empty trailing splits
    p.rows           = (long)bhn * p.NQ;
    p.opart          = nullptr;
    p.lpart          = nullptr;
    if(p.nsplit > 1)
    {
        AITER_CHECK(scratch_o.dtype() == AITER_DTYPE_fp32 &&
                        scratch_lse.dtype() == AITER_DTYPE_fp32 &&
                        scratch_o.numel() >= (size_t)p.nsplit * p.rows * 32 &&
                        scratch_lse.numel() >= (size_t)p.nsplit * p.rows,
                    "scratch buffers too small for num_splits");
        p.opart = (float*)scratch_o.data_ptr();
        p.lpart = (float*)scratch_lse.data_ptr();
    }
    hipStream_t stream = aiter::getCurrentHIPStream();
    dim3 grid(qblocks, bhn, p.nsplit);
    static const bool round_p = [] {
        const char* e = std::getenv("AITER_FMHA_HD32_ROUND_P");
        return e != nullptr && e[0] == '1';
    }();
    if(round_p)
        hipLaunchKernelGGL((fmha_fwd_hd32_kernel<true>), grid, dim3(NT), 0, stream, p);
    else
        hipLaunchKernelGGL((fmha_fwd_hd32_kernel<false>), grid, dim3(NT), 0, stream, p);
    if(p.nsplit > 1)
        hipLaunchKernelGGL(
            fmha_fwd_hd32_merge_kernel, dim3((p.rows + 255) / 256), dim3(256), 0, stream, p);
}

void fmha_hd32_kmax(aiter_tensor_t& k, aiter_tensor_t& kmax)
{
    AITER_CHECK(k.is_gpu() && kmax.is_gpu(), "tensors must be HIP tensors");
    AITER_CHECK(k.dtype() == AITER_DTYPE_bf16 && k.dim() == 4 && k.size(3) == D && k.stride(3) == 1,
                "k must be bf16 [B, L, H, 32]");
    const long nblk = (k.size(1) + 255) / 256;
    AITER_CHECK(kmax.dtype() == AITER_DTYPE_fp32 &&
                    kmax.numel() >= (size_t)(k.size(0) * k.size(2) * nblk),
                "kmax must be fp32 [B*H, ceil(L/256)]");
    AITER_CHECK((k.stride(0) * 2) % 16 == 0 && (k.stride(1) * 2) % 16 == 0 &&
                    (k.stride(2) * 2) % 16 == 0 &&
                    (reinterpret_cast<uintptr_t>(k.data_ptr()) % 16) == 0,
                "k strides and base pointer must be 16-byte aligned");
    if(k.size(1) == 0)
        return;
    hipLaunchKernelGGL(fmha_hd32_kmax_kernel,
                       dim3((k.size(1) + 255) / 256, k.size(0) * k.size(2)),
                       dim3(256),
                       0,
                       aiter::getCurrentHIPStream(),
                       (const uint16_t*)k.data_ptr(),
                       (float*)kmax.data_ptr(),
                       k.stride(0),
                       k.stride(1),
                       k.stride(2),
                       (int)k.size(2),
                       (int)k.size(1));
}

void fmha_hd32_rope_k(aiter_tensor_t& k,
                      aiter_tensor_t& out,
                      aiter_tensor_t& rope_tab,
                      int64_t n_rope)
{
    AITER_CHECK(k.is_gpu() && out.is_gpu() && rope_tab.is_gpu(), "tensors must be HIP tensors");
    AITER_CHECK(k.dtype() == AITER_DTYPE_bf16 && out.dtype() == AITER_DTYPE_bf16,
                "k/out must be bf16");
    AITER_CHECK(k.dim() == 4 && out.dim() == 4 && k.size(3) == D && out.size(3) == D,
                "k/out must be [B, L, H, 32]");
    AITER_CHECK(k.stride(3) == 1 && out.stride(3) == 1, "last dim must be contiguous");
    AITER_CHECK(out.size(0) == k.size(0) && out.size(1) == k.size(1) && out.size(2) == k.size(2),
                "out shape mismatch");
    AITER_CHECK(rope_tab.dtype() == AITER_DTYPE_fp32 && rope_tab.is_contiguous() &&
                    rope_tab.dim() == 3 && rope_tab.size(1) == 16 && rope_tab.size(2) == 2,
                "rope_tab must be fp32 contiguous [L, 16, 2]");
    AITER_CHECK((k.stride(0) * 2) % 16 == 0 && (k.stride(1) * 2) % 16 == 0 &&
                    (k.stride(2) * 2) % 16 == 0 && (out.stride(0) * 2) % 16 == 0 &&
                    (out.stride(1) * 2) % 16 == 0 && (out.stride(2) * 2) % 16 == 0 &&
                    (reinterpret_cast<uintptr_t>(k.data_ptr()) % 16) == 0 &&
                    (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) == 0,
                "strides and base pointers must be 16-byte aligned");
    const long total = (long)k.size(0) * k.size(1) * k.size(2) * 4;
    if(total == 0)
        return;
    hipLaunchKernelGGL(fmha_hd32_rope_rows_kernel,
                       dim3((total + 255) / 256),
                       dim3(256),
                       0,
                       aiter::getCurrentHIPStream(),
                       (const uint16_t*)k.data_ptr(),
                       (uint16_t*)out.data_ptr(),
                       (const float*)rope_tab.data_ptr(),
                       k.stride(0),
                       k.stride(1),
                       k.stride(2),
                       out.stride(0),
                       out.stride(1),
                       out.stride(2),
                       (int)k.size(0),
                       (int)k.size(1),
                       (int)k.size(2),
                       (int)n_rope,
                       (int)rope_tab.size(0));
}

} // namespace aiter
