// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Paged causal prefill attention for gfx1201 (RDNA4, wave32, WMMA bf16).
// S^T = K Q^T and O^T = V^T P^T, so each lane owns one query row: softmax is lane-local
// except one exchange between the two 16-lane halves, and P^T feeds PV straight from the S^T
// accumulator layout. V^T fragments come from global_load_tr_b128.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace pp_gfx1201 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef short i16x8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

constexpr int D      = 128;
constexpr int KT     = 32;      // keys per LDS tile
constexpr int NI     = KT / 16; // 16-key blocks per tile
constexpr int NW     = 8;       // waves per workgroup (16 query rows each)
constexpr int BM     = NW * 16; // query rows per workgroup
constexpr int FRAG   = 512;     // bytes of one 16x16 bf16 fragment
constexpr int KBYTES = KT * D * 2;
constexpr int STAGE  = 2 * KBYTES; // K + V of one tile
constexpr float TAU  = 0.0f;       // rescale threshold in log2 units: exact running max

struct Params
{
    const void* q;
    const void* k;
    const void* v;
    void* out;
    const void* cu_seqlens_q;
    const int* seqused_k;
    const int* block_table;
    long long q_stride_tok, q_stride_head;
    long long o_stride_tok, o_stride_head;
    long long k_stride_blk, k_stride_tok, k_stride_head;
    long long v_stride_blk, v_stride_tok, v_stride_head;
    int bt_stride;
    int num_seqs;
    int num_heads_q;
    int num_heads_kv;
    int page_shift; // log2(page size), page size a power of two >= KT
    int num_q_blocks;
    float scale_log2; // softmax_scale * log2(e)
    float q_scale;    // INT8 q only
};

struct DequantParams
{
    const int8_t* src[2];
    const float* scale[2];
    __bf16* dst[2];
    long long stride_blk[2], stride_tok[2], stride_head[2];
    long long dst_stride_tok[2], dst_stride_head[2];
    int page_shift;
    int num_heads_kv;
};

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ unsigned bf16_rne_bits(float f)
{
    unsigned b = __builtin_bit_cast(unsigned, f);
    return b + 0x7fffu + ((b >> 16) & 1u); // finite inputs only
}

__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi)
{
    // v_perm_b32 picks the high halves of the two rounded words
    return __builtin_amdgcn_perm(bf16_rne_bits(hi), bf16_rne_bits(lo), 0x07060302u);
}

__device__ __forceinline__ bf16x8 pack8(const f32x8& p)
{
    u32x4 r;
    r[0] = pack_bf16x2(p[0], p[1]);
    r[1] = pack_bf16x2(p[2], p[3]);
    r[2] = pack_bf16x2(p[4], p[5]);
    r[3] = pack_bf16x2(p[6], p[7]);
    return __builtin_bit_cast(bf16x8, r);
}

// P in [0, 2^TAU]: round half away from zero (differs from RNE only on exact ties)
__device__ __forceinline__ bf16x8 pack8_p(const f32x8& p)
{
    u32x4 r;
#pragma unroll
    for(int j = 0; j < 4; j++)
    {
        // bit_cast straight from an ext-vector element reads element 0 with this compiler; copy
        // first
        const float x0 = p[2 * j], x1 = p[2 * j + 1];
        r[j] = __builtin_amdgcn_perm(__builtin_bit_cast(unsigned, x1) + 0x8000u,
                                     __builtin_bit_cast(unsigned, x0) + 0x8000u,
                                     0x07060302u);
    }
    return __builtin_bit_cast(bf16x8, r);
}

__device__ __forceinline__ float xhalf(float x)
{
    int r = __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, x),
                                         __builtin_bit_cast(int, x),
                                         0x76543210,
                                         0xfedcba98,
                                         false,
                                         false);
    return __builtin_bit_cast(float, r);
}

// Workgroup barrier ordering LDS only: the K/V tiles are exchanged through LDS, so the barrier
// needs neither a wait for outstanding global loads nor the vector-cache invalidate of a full
// __syncthreads().
__device__ __forceinline__ void lds_barrier()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ u32x4 ld_global16(const void* p)
{ return *reinterpret_cast<const u32x4*>(p); }

__device__ __forceinline__ u32x4 ld_global_tr16(const void* p)
{
    i16x8 r =
        __builtin_amdgcn_global_load_tr_b128_v8i16((__attribute__((address_space(1))) i16x8*)(p));
    return __builtin_bit_cast(u32x4, r);
}

template <bool Q_INT8>
__device__ __forceinline__ bf16x8
load_q_frag(const Params& P, long long row_off, int dc, int half, bool valid)
{
    if(!valid)
        return __builtin_bit_cast(bf16x8, u32x4{0, 0, 0, 0});
    if constexpr(!Q_INT8)
    {
        const __bf16* q = reinterpret_cast<const __bf16*>(P.q) + row_off + dc * 16 + half * 8;
        return __builtin_bit_cast(bf16x8, ld_global16(q));
    }
    else
    {
        const int8_t* q = reinterpret_cast<const int8_t*>(P.q) + row_off + dc * 16 + half * 8;
        u32x2 raw       = *reinterpret_cast<const u32x2*>(q);
        f32x8 f;
#pragma unroll
        for(int i = 0; i < 8; i++)
        {
            int byte = (int)(signed char)((raw[i / 4] >> (8 * (i % 4))) & 0xff);
            f[i]     = (float)byte * P.q_scale;
        }
        return pack8(f);
    }
}

template <bool Q_INT8, typename QOffset>
__device__ __forceinline__ void fwd_body(const Params& P)
{
    __shared__ __attribute__((aligned(16))) char smem[2 * STAGE];
    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int half = lane >> 4;
    const int G    = P.num_heads_q / P.num_heads_kv;

    int wg       = blockIdx.x;
    const int hg = wg % G;
    wg /= G;
    const int qb_glob = P.num_q_blocks - 1 - (wg % P.num_q_blocks); // heavy query blocks first
    const int kvh     = wg / P.num_q_blocks;
    const int h       = kvh * G + hg;

    // sequence owning this query block: largest s with cu_q[s] / BM + s <= qb_glob
    const auto* cu_q = static_cast<const QOffset*>(P.cu_seqlens_q);
    int lo = 0, hi = P.num_seqs;
    while(hi - lo > 1)
    {
        int mid = (lo + hi) >> 1;
        if(cu_q[mid] / BM + mid <= qb_glob)
            lo = mid;
        else
            hi = mid;
    }
    const int s           = lo;
    const QOffset q_start = cu_q[s];
    const int qlen        = static_cast<int>(cu_q[s + 1] - q_start);
    const int qb          = qb_glob - (static_cast<int>(q_start / BM) + s);
    if(qb < 0 || qb * BM >= qlen)
        return;
    const int kv_len     = P.seqused_k[s];
    const int ctx        = kv_len - qlen;
    const int p0         = qb * BM;
    const int rows_valid = min(BM, qlen - p0);
    const int key_end    = min(kv_len, ctx + p0 + rows_valid);
    const int ntiles     = (key_end + KT - 1) / KT;

    const int wrow0          = p0 + w * 16; // first row of this wave
    const bool wave_has_rows = wrow0 < qlen;
    const int wkey_end       = wave_has_rows ? min(kv_len, ctx + min(wrow0 + 16, qlen)) : 0;
    const int r              = wrow0 + (lane & 15);
    const bool row_valid     = r < qlen;

    // No visible keys in this entire block: don't prefetch page zero or normalize an empty sum.
    if(key_end <= 0)
    {
        if(row_valid)
        {
            auto* op = reinterpret_cast<__bf16*>(P.out) +
                       (long long)(q_start + r) * P.o_stride_tok + (long long)h * P.o_stride_head +
                       half * 8;
#pragma unroll
            for(int db = 0; db < 8; ++db)
                *reinterpret_cast<bf16x8*>(op + db * 16) = bf16x8{};
        }
        return;
    }

    // Q fragments (B operand of S^T = K Q^T): lane = query, 8 consecutive dims
    bf16x8 qf[8];
    const long long q_row_off =
        (long long)(q_start + r) * P.q_stride_tok + (long long)h * P.q_stride_head;
#pragma unroll
    for(int dc = 0; dc < 8; dc++)
        qf[dc] = load_q_frag<Q_INT8>(P, q_row_off, dc, half, row_valid);

    f32x8 o[8];
#pragma unroll
    for(int db = 0; db < 8; db++)
        o[db] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_used = -__builtin_inff(); // scaled (log2) running max used for exponentiation
    float l_run  = 0.f;

    const char* kbase = reinterpret_cast<const char*>(P.k) + (long long)kvh * P.k_stride_head * 2;
    const char* vbase = reinterpret_cast<const char*>(P.v) + (long long)kvh * P.v_stride_head * 2;
    const int* bt     = P.block_table + (long long)s * P.bt_stride;

    // copy roles: wave w copies K fragments (kb=0..1, dc=cw) and V^T fragments (db=cw, kc=0..1).
    // Waves w and w+4 share a SIMD and SIMDs 0-1 / 2-3 form the two CUs of the WGP, so waves
    // {0,1,4,5} copy dims 0-63 (bytes 0-127 of a row) and waves {2,3,6,7} dims 64-127: each CU
    // reads one 128 B line per K/V row
    const int cw    = (w & 1) | (((w >> 2) & 1) << 1) | (((w >> 1) & 1) << 2);
    const int k_tok = lane & 15;
    const int k_dim = cw * 16 + half * 8;
    const int v_tok = (lane >> 4) * 8 + (lane & 7);
    const int v_dim = cw * 16 + ((lane >> 3) & 1) * 8;

    u32x4 kreg[NI] = {}, vreg[NI] = {};
    // per-lane byte offsets inside a tile are the same for every tile; only the scalar tile base
    // moves
    unsigned koff[NI], voff[NI];
#pragma unroll
    for(int i = 0; i < NI; i++)
    {
        koff[i] = (unsigned)(((long long)(k_tok + i * 16) * P.k_stride_tok + k_dim) * 2);
        voff[i] = (unsigned)(((long long)(v_tok + i * 16) * P.v_stride_tok + v_dim) * 2);
    }
    const int pshift = P.page_shift;
    const int pmask  = (1 << pshift) - 1;
    // per-lane 32-bit byte offset, re-materialized per tile so instruction selection sees
    // scalar base + zext(offset) and uses the SGPR-base global load form (no 64-bit VALU address
    // add); the asm has no side effects, its tile operand only keeps it from being hoisted out of
    // the loop
    auto lane_off = [](unsigned o, int kt0) {
        asm("" : "+v"(o) : "s"(kt0));
        return o;
    };
    auto issue_k = [&](int t, int page) {
        const int kt0 = t * KT;
        const char* kp =
            kbase +
            ((long long)page * P.k_stride_blk + (long long)(kt0 & pmask) * P.k_stride_tok) * 2;
#pragma unroll
        for(int i = 0; i < NI; i++)
            kreg[i] = ld_global16(kp + lane_off(koff[i], kt0));
        if(kt0 + KT > kv_len)
        { // stale page contents past the sequence must not reach PV (0 * NaN)
#pragma unroll
            for(int i = 0; i < NI; i++)
                if(kt0 + i * 16 + k_tok >= kv_len)
                    kreg[i] = u32x4{0, 0, 0, 0};
        }
    };
    auto issue_v = [&](int t, int page) {
        const int kt0 = t * KT;
        const char* vp =
            vbase +
            ((long long)page * P.v_stride_blk + (long long)(kt0 & pmask) * P.v_stride_tok) * 2;
#pragma unroll
        for(int i = 0; i < NI; i++)
            vreg[i] = ld_global_tr16(vp + lane_off(voff[i], kt0));
        if(kt0 + KT > kv_len)
        {
#pragma unroll
            for(int i = 0; i < NI; i++)
            {
                // after the transposed load this lane holds keys vk0..vk0+7 of one dim
                const int vk0 = kt0 + i * 16 + half * 8;
                i16x8 e       = __builtin_bit_cast(i16x8, vreg[i]);
#pragma unroll
                for(int j = 0; j < 8; j++)
                    if(vk0 + j >= kv_len)
                        e[j] = 0;
                vreg[i] = __builtin_bit_cast(u32x4, e);
            }
        }
    };
    auto store_k = [&](int buf) {
        char* sb = smem + buf * STAGE;
#pragma unroll
        for(int i = 0; i < NI; i++)
            *reinterpret_cast<u32x4*>(sb + (i * 8 + cw) * FRAG + lane * 16) = kreg[i];
    };
    auto store_v = [&](int buf) {
        char* sb = smem + buf * STAGE + KBYTES;
#pragma unroll
        for(int i = 0; i < NI; i++)
            *reinterpret_cast<u32x4*>(sb + (cw * NI + i) * FRAG + lane * 16) = vreg[i];
    };
    auto page_of = [&](int t) { return t < ntiles ? bt[(t * KT) >> pshift] : 0; };
    auto ldfrag  = [&](const char* p) { return *reinterpret_cast<const bf16x8*>(p + lane * 16); };

    // QK and softmax update for key blocks 2*hk, 2*hk+1 of the resident tile; returns P^T in bf16
    auto qk_softmax =
        [&](const char* sb, int kt0, int hk, bf16x8& pb0, bf16x8& pb1, auto masked_tag) {
            constexpr bool MASKED = decltype(masked_tag)::value;
            f32x8 s0 = f32x8{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
            const char* kf = sb + (2 * hk) * 8 * FRAG;
            bf16x8 a0 = ldfrag(kf), a1 = ldfrag(kf + 8 * FRAG);
#pragma unroll
            for(int dc = 0; dc < 8; dc++)
            {
                bf16x8 n0 = a0, n1 = a1;
                if(dc < 7)
                {
                    n0 = ldfrag(kf + (dc + 1) * FRAG);
                    n1 = ldfrag(kf + (8 + dc + 1) * FRAG);
                }
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, qf[dc], s0);
                s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, qf[dc], s1);
                a0 = n0;
                a1 = n1;
            }
            if constexpr(MASKED)
            {
                // causal mask: key kt0 + 32*hk + j*16 + half*8 + i is visible to row r iff key <=
                // ctx + r
                const int lim = ctx + r - (kt0 + 32 * hk + half * 8);
#pragma unroll
                for(int i = 0; i < 8; i++)
                {
                    if(i > lim)
                        s0[i] = -__builtin_inff();
                    if(16 + i > lim)
                        s1[i] = -__builtin_inff();
                }
            }
            float mx = __builtin_fmaxf(s0[0], s1[0]);
#pragma unroll
            for(int i = 1; i < 8; i++)
                mx = __builtin_fmaxf(mx, __builtin_fmaxf(s0[i], s1[i]));
            mx              = __builtin_fmaxf(mx, xhalf(mx));
            const float ms  = mx * P.scale_log2;
            const bool need = ms > m_used + TAU;
            if(__builtin_amdgcn_ballot_w32(need))
            {
                const float mnew  = need ? ms : m_used;
                const float alpha = need ? __builtin_amdgcn_exp2f(m_used - mnew) : 1.0f;
                l_run *= alpha;
#pragma unroll
                for(int db = 0; db < 8; db++)
                    o[db] *= alpha;
                m_used = mnew;
            }
            f32x8 p0, p1;
            float ls[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for(int i = 0; i < 8; i++)
            {
                p0[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s0[i], P.scale_log2, -m_used));
                p1[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s1[i], P.scale_log2, -m_used));
                ls[i & 1] += p0[i];
                ls[2 + (i & 1)] += p1[i];
            }
            l_run += (ls[0] + ls[1]) + (ls[2] + ls[3]);
            pb0 = pack8_p(p0);
            pb1 = pack8_p(p1);
        };

    // tile t: store the register-held tile t+1 into the free buffer, issue the global loads of tile
    // t+2, then compute on tile t, so a global load has a whole tile of time before its LDS store
    auto tile_step = [&](int t, int& page_next, auto masked_tag) {
        constexpr bool MASKED = decltype(masked_tag)::value;
        const int buf         = t & 1;
        const int kt0         = t * KT;
        const char* sb        = smem + buf * STAGE;
        if(t + 1 < ntiles)
        {
            store_k(buf ^ 1);
            store_v(buf ^ 1);
        }
        if(t + 2 < ntiles)
        {
            issue_k(t + 2, page_next);
            issue_v(t + 2, page_next);
        }
        page_next         = page_of(t + 3);
        const bool active = !MASKED || kt0 < wkey_end;
        // signal once this wave's LDS reads of tile t and stores of tile t+1 are complete; the PV
        // WMMAs then overlap the other waves' arrival, and the wait comes only before the next
        // tile's reads
        bf16x8 pb0, pb1;
        bf16x8 vfr[16];
        if(active)
        {
            qk_softmax(sb, kt0, 0, pb0, pb1, masked_tag);
            const char* vf = sb + KBYTES;
#pragma unroll
            for(int i = 0; i < 16; i++)
                vfr[i] = ldfrag(vf + i * FRAG);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_sched_barrier(0); // keep the PV WMMAs after the signal
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_sched_barrier(0);
        if(active)
        {
#pragma unroll
            for(int db = 0; db < 8; db++)
            {
                o[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vfr[2 * db], pb0, o[db]);
                o[db] =
                    __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(vfr[2 * db + 1], pb1, o[db]);
            }
        }
        __builtin_amdgcn_s_barrier_wait(-1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };

    int page_next = page_of(2);
    issue_k(0, page_of(0));
    issue_v(0, page_of(0));
    store_k(0);
    store_v(0);
    if(ntiles > 1)
    {
        issue_k(1, page_of(1));
        issue_v(1, page_of(1));
    }
    lds_barrier();

    // tiles before n_plain need no mask for any row of the workgroup (and lie inside kv_len)
    const int n_plain = min(ntiles, (ctx + p0 + 1) / KT);
    int t             = 0;
    for(; t < n_plain; t++)
        tile_step(t, page_next, std::false_type{});
    for(; t < ntiles; t++)
        tile_step(t, page_next, std::true_type{});

    if(!row_valid)
        return;
    const float l_tot = l_run + xhalf(l_run);
    const float inv   = 1.0f / l_tot;
    __bf16* op = reinterpret_cast<__bf16*>(P.out) + (long long)(q_start + r) * P.o_stride_tok +
                 (long long)h * P.o_stride_head + half * 8;
#pragma unroll
    for(int db = 0; db < 8; db++)
    {
        f32x8 x                                  = o[db] * inv;
        *reinterpret_cast<bf16x8*>(op + db * 16) = pack8(x);
    }
}

template <bool STRIDED>
__device__ __forceinline__ void dequant_body(const DequantParams& P)
{
    const int which      = blockIdx.y;
    const int d0         = (threadIdx.x * 16) % D;
    const long long elem = (static_cast<long long>(blockIdx.x) * 256 + threadIdx.x) * 16;
    const long long row  = elem / D;
    long long src_offset = elem;
    long long dst_offset = elem;
    int head;
    if constexpr(STRIDED)
    {
        const int token            = row & ((1 << P.page_shift) - 1);
        const long long block_head = row >> P.page_shift;
        head                       = block_head % P.num_heads_kv;
        const long long block      = block_head / P.num_heads_kv;
        src_offset                 = block * P.stride_blk[which] + token * P.stride_tok[which] +
                                     head * P.stride_head[which] + d0;
        dst_offset = ((block * P.num_heads_kv) << P.page_shift) * D +
                     token * P.dst_stride_tok[which] + head * P.dst_stride_head[which] + d0;
    }
    else
    {
        const int shift = P.stride_head[which] == D ? 0 : P.page_shift;
        head            = (row >> shift) % P.num_heads_kv;
    }
    u32x4 raw;
    __builtin_memcpy(&raw, P.src[which] + src_offset, sizeof(raw));
    const float* sc = P.scale[which] + head * D + d0;
    u32x4 out[2];
#pragma unroll
    for(int i = 0; i < 16; i += 2)
    {
        float a = (float)(int)(signed char)((raw[i / 4] >> (8 * (i % 4))) & 0xff) * sc[i];
        float b =
            (float)(int)(signed char)((raw[(i + 1) / 4] >> (8 * ((i + 1) % 4))) & 0xff) * sc[i + 1];
        out[i / 8][(i % 8) / 2] = pack_bf16x2(a, b);
    }
    u32x4* dp = reinterpret_cast<u32x4*>(P.dst[which] + dst_offset);
    dp[0]     = out[0];
    dp[1]     = out[1];
}

#endif // __gfx1201__ or host pass

} // namespace pp_gfx1201
