// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Packed variable-length flash-attention forward for gfx1201 (RDNA4, wave32, WMMA bf16), head
// size 128, causal (aligned to the bottom right of every sequence) or not.
// S^T = K Q^T and O^T = V^T P^T, so each lane owns one query row: softmax is lane-local except
// one exchange between the two 16-lane halves, and P^T feeds PV straight from the S^T accumulator
// layout. V^T fragments come from global_load_tr_b128.
// The rows of one (sequence, KV head) are its tokens times the query heads of that KV head,
// token-major, so the query heads that share K/V also share the workgroups that read them.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace mha_varlen_gfx1201 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef short i16x8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

constexpr int D      = 128;
constexpr int KT     = 32;      // keys per LDS tile
constexpr int NI     = KT / 16; // 16-key blocks per tile
constexpr int FRAG   = 512;     // bytes of one 16x16 bf16 fragment
constexpr int KBYTES = KT * D * 2;
constexpr int STAGE  = 2 * KBYTES; // K + V of one tile

struct Params
{
    const int* cu_q; // [batch + 1] token offsets of the sequences in q / out
    const int* cu_k; // [batch + 1] token offsets of the sequences in k / v
    int heads_q;
    int heads_kv;
    int group;        // heads_q / heads_kv
    float scale_log2; // softmax_scale * log2(e)
    const void* q;    // [total_q, heads_q, 128] bf16
    const void* k;    // [total_k, heads_kv, 128] bf16
    const void* v;    // [total_k, heads_kv, 128] bf16
    void* out;        // [total_q, heads_q, 128] bf16
};

// scale_log2 of the default softmax scale 128^-0.5; kernels specialized on it use it as a literal
constexpr float kDefaultScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
// lazy rescale: the running max used for P is raised only when a score exceeds it by more than
// this (log2 units), so P stays below 2^kLazyLog2
constexpr float kLazyLog2 = 8.0f;
// running max of a state that has seen no key yet: finite, so a fully masked step gives P = 0
constexpr float kNoKeyLog2 = -1.0e30f;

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

// P in [0, 2^kLazyLog2]: truncated to BF16 (the row sum is taken from the same truncated values,
// so the normalization matches what PV consumes)
__device__ __forceinline__ bf16x8 pack8_p(const f32x8& p)
{
    u32x4 r;
#pragma unroll
    for(int j = 0; j < 4; j++)
    {
        // bit_cast straight from an ext-vector element reads element 0 with this compiler; copy
        // first
        const float x0 = p[2 * j], x1 = p[2 * j + 1];
        r[j] = __builtin_amdgcn_perm(
            __builtin_bit_cast(unsigned, x1), __builtin_bit_cast(unsigned, x0), 0x07060302u);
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
{ return *(const __attribute__((address_space(1))) u32x4*)(p); }

__device__ __forceinline__ u32x4 ld_global_tr16(const void* p)
{
    i16x8 r =
        __builtin_amdgcn_global_load_tr_b128_v8i16((__attribute__((address_space(1))) i16x8*)(p));
    return __builtin_bit_cast(u32x4, r);
}

__device__ __forceinline__ int uniform_i32(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Reads the data pointers from the kernel argument buffer here, together with the arguments the
// offset loads need, instead of in a later round trip to memory after the first branch.
__device__ __forceinline__ void load_args_now(const Params& P)
{
    const unsigned long long q = reinterpret_cast<unsigned long long>(P.q);
    const unsigned long long k = reinterpret_cast<unsigned long long>(P.k);
    const unsigned long long v = reinterpret_cast<unsigned long long>(P.v);
    const unsigned long long o = reinterpret_cast<unsigned long long>(P.out);
    const unsigned q0 = (unsigned)q, q1 = (unsigned)(q >> 32), k0 = (unsigned)k, k1 = (unsigned)(k >> 32);
    const unsigned v0 = (unsigned)v, v1 = (unsigned)(v >> 32), o0 = (unsigned)o, o1 = (unsigned)(o >> 32);
    asm volatile("" : : "s"(q0), "s"(q1), "s"(k0), "s"(k1), "s"(v0), "s"(v1), "s"(o0), "s"(o1));
}

// Online-softmax update with the S^T blocks s0, s1 of one lane's query row (keys half*8..+7 of
// two 16-key blocks); lim is the last visible key minus the lane's first key. Returns P^T in
// BF16 and adds the row sum of exactly those BF16 values to the two partials l_run, l_run2.
// m_thr is the row's rescale threshold in raw score units, (m_used + kLazyLog2) / scale.
template <bool MASKED, bool DEFAULT_SCALE>
__device__ __forceinline__ void softmax_step(f32x8& s0,
                                             f32x8& s1,
                                             int lim,
                                             float scale_log2,
                                             float& m_used,
                                             float& m_thr,
                                             float& l_run,
                                             float& l_run2,
                                             f32x8 (&o)[8],
                                             bf16x8& pb0,
                                             bf16x8& pb1)
{
    if constexpr(MASKED)
    {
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
    const float sc = DEFAULT_SCALE ? kDefaultScaleLog2 : scale_log2;
    // lazy rescale: the lane's own max is tested against the threshold; the row max over both
    // lane halves and the rescale run only when a lane of the wave exceeds it
    if(__builtin_amdgcn_ballot_w32(mx > m_thr))
    {
        const float ms    = __builtin_fmaxf(mx, xhalf(mx)) * sc;
        const bool need   = ms > m_used;
        const float mnew  = need ? ms : m_used;
        const float alpha = need ? __builtin_amdgcn_exp2f(m_used - mnew) : 1.0f;
        l_run *= alpha;
        l_run2 *= alpha;
#pragma unroll
        for(int db = 0; db < 8; db++)
            o[db] *= alpha;
        m_used = mnew;
        m_thr  = (mnew + kLazyLog2) * (1.0f / sc);
    }
    f32x8 p0, p1;
    float negm = -m_used;
    // an opaque register keeps the negation out of the FMA source modifiers, so the FMAs take the
    // VOPD-pairable v_fmamk_f32 form with the literal scale
    asm("" : "+v"(negm));
#pragma unroll
    for(int i = 0; i < 8; i++)
    {
        p0[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s0[i], sc, negm));
        p1[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s1[i], sc, negm));
    }
    pb0 = pack8_p(p0);
    pb1 = pack8_p(p1);
    // row sum of the BF16 P that PV consumes: one v_dot2_f32_bf16 against (1, 1) per pair
    const bf16x2 one2 = {(__bf16)1.0f, (__bf16)1.0f};
    const u32x4 r0 = __builtin_bit_cast(u32x4, pb0), r1 = __builtin_bit_cast(u32x4, pb1);
    // the two dot2 chains accumulate straight into the running partials
    float la = l_run, lb = l_run2;
#pragma unroll
    for(int j = 0; j < 4; j++)
    {
        // copy the elements first: a bit_cast straight from an ext-vector element reads element 0
        // with this compiler
        const unsigned w0 = r0[j], w1 = r1[j];
        la = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, w0), one2, la, false);
        lb = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, w1), one2, lb, false);
    }
    l_run  = la;
    l_run2 = lb;
}

// One workgroup of NW waves owns NW * 16 rows of one (sequence, KV head); the grid is
// (row blocks of the longest sequence, KV heads, sequences) and blocks past a shorter sequence
// return at once. K/V tiles are shared through double-buffered LDS in fragment order.
template <int NW, bool CAUSAL, bool DEFAULT_SCALE>
__device__ __forceinline__ void fwd_body(const Params& P)
{
    constexpr int BM  = NW * 16; // rows per workgroup
    constexpr int FPW = 16 / NW; // K and V^T fragments each wave copies per tile
    __shared__ __attribute__((aligned(16))) char smem[2 * STAGE];
    const int lane = threadIdx.x & 31;
    // scalar wave index: the per-wave activity tests below become uniform branches
    const int w    = uniform_i32(threadIdx.x >> 5);
    const int half = lane >> 4;
    const int G    = P.group;
    const int b    = blockIdx.z;
    const int kvh  = blockIdx.y;
    const int qbi  = blockIdx.x;

    load_args_now(P);
    const int q0     = uniform_i32(P.cu_q[b]);
    const int q1     = uniform_i32(P.cu_q[b + 1]);
    const int k0     = uniform_i32(P.cu_k[b]);
    const int kv_len = uniform_i32(P.cu_k[b + 1]) - k0;
    const int qlen   = q1 - q0;
    const int rows   = qlen * G;
    const int nblk   = (rows + BM - 1) / BM;
    if(qbi >= nblk)
        return;
    // causal runs the heavy blocks first
    const int qb  = CAUSAL ? nblk - 1 - qbi : qbi;
    const int ctx = kv_len - qlen; // causal mask aligned to the bottom right
    // causal: a partial row block is the first one (it then needs only its few diagonal keys);
    // otherwise it is the last one
    const int shift   = CAUSAL ? (BM - rows % BM) % BM : 0;
    const int p0      = max(0, qb * BM - shift);
    const int qend    = min(rows, (qb + 1) * BM - shift); // end of this block's rows
    const int key_end = CAUSAL ? min(kv_len, max(0, ctx + (qend - 1) / G + 1)) : kv_len;
    const int ntiles  = (key_end + KT - 1) / KT;

    const int wrow0          = p0 + w * 16; // first row of this wave
    const bool wave_has_rows = wrow0 < qend;
    const int wkey_end =
        !wave_has_rows
            ? 0
            : (CAUSAL ? min(kv_len, max(0, ctx + (min(wrow0 + 16, qend) - 1) / G + 1)) : kv_len);
    const int r          = wrow0 + (lane & 15);
    const bool row_valid = r < qend;
    const int tok        = r / G; // token of this row inside the sequence
    // row index in q / out; only this and the causal limit stay live per lane across the tiles
    const int ridx     = row_valid ? (q0 + tok) * P.heads_q + kvh * G + (r - tok * G) : -1;
    // last visible key; negative for a row that sees no key (it then follows key 0 so that its
    // arithmetic stays finite, and writes zeros)
    const int last_raw = CAUSAL ? min(ctx + tok, kv_len - 1) : kv_len - 1;

    // Q fragments (B operand of S^T = K Q^T): lane = query row, 8 consecutive dims
    bf16x8 qf[8];
    {
        const __bf16* qp = reinterpret_cast<const __bf16*>(P.q) + (long long)ridx * D + half * 8;
#pragma unroll
        for(int dc = 0; dc < 8; dc++)
            qf[dc] = row_valid ? __builtin_bit_cast(bf16x8, ld_global16(qp + dc * 16))
                               : __builtin_bit_cast(bf16x8, u32x4{0, 0, 0, 0});
    }

    f32x8 o[8];
#pragma unroll
    for(int db = 0; db < 8; db++)
        o[db] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_used = -__builtin_inff(); // scaled (log2) running max
    float m_thr  = -__builtin_inff(); // rescale threshold in raw score units
    float l_run  = 0.f;
    float l_run2 = 0.f; // second row-sum partial

    const long long kstride = (long long)P.heads_kv * D; // elements between two tokens
    const long long kv_off  = ((long long)k0 * P.heads_kv + kvh) * D * 2;
    const char* kbase       = reinterpret_cast<const char*>(P.k) + kv_off;
    const char* vbase       = reinterpret_cast<const char*>(P.v) + kv_off;

    // copy roles: wave w copies the K fragments f = cw*FPW + i (key block f % 2, dims f / 2) and
    // the V^T fragments of the same index (keys f % 2, dims f / 2). With eight waves, waves w and
    // w+4 share a SIMD and SIMDs 0-1 / 2-3 form the two CUs of the WGP, so the waves of one CU
    // copy dims 0-63 (bytes 0-127 of a row) and those of the other CU dims 64-127: each CU reads
    // one 128 B line per row
    const int cw = NW == 8 ? ((((w >> 1) & 1) * (NW / 2)) | ((w >> 2) << 1) | (w & 1)) : w;
    int k_tok[FPW], k_dim[FPW], v_tok[FPW], v_dim[FPW], kslot[FPW], vslot[FPW];
#pragma unroll
    for(int i = 0; i < FPW; i++)
    {
        const int f  = cw * FPW + i;
        const int kb = f % NI, dc = f / NI;
        k_tok[i] = kb * 16 + (lane & 15);
        k_dim[i] = dc * 16 + half * 8;
        v_tok[i] = kb * 16 + (lane >> 4) * 8 + (lane & 7);
        v_dim[i] = dc * 16 + ((lane >> 3) & 1) * 8;
        kslot[i] = kb * 8 + dc;  // LDS fragment index read by QK
        vslot[i] = dc * NI + kb; // LDS fragment index read by PV
    }

    u32x4 kreg[FPW] = {}, vreg[FPW] = {};
    // per-lane byte offsets inside a tile are the same for every tile; only the scalar tile base
    // moves
    unsigned koff[FPW], voff[FPW];
#pragma unroll
    for(int i = 0; i < FPW; i++)
    {
        koff[i] = (unsigned)(((long long)k_tok[i] * kstride + k_dim[i]) * 2);
        voff[i] = (unsigned)(((long long)v_tok[i] * kstride + v_dim[i]) * 2);
    }
    // per-lane 32-bit byte offset, re-materialized per tile so instruction selection sees
    // scalar base + zext(offset) and uses the SGPR-base global load form (no 64-bit VALU address
    // add); the asm has no side effects, its tile operand only keeps it from being hoisted out of
    // the loop
    auto lane_off = [](unsigned off, int kt0) {
        asm("" : "+v"(off) : "s"(kt0));
        return off;
    };
    auto issue_k = [&](int t, auto full_tag) {
        constexpr bool FULL = decltype(full_tag)::value;
        const int kt0       = t * KT;
        const char* kp      = kbase + (long long)kt0 * kstride * 2;
        if constexpr(FULL)
        {
#pragma unroll
            for(int i = 0; i < FPW; i++)
                kreg[i] = ld_global16(kp + lane_off(koff[i], kt0));
        }
        else
        { // keys past the sequence are neither read nor allowed to reach PV
#pragma unroll
            for(int i = 0; i < FPW; i++)
                kreg[i] = kt0 + k_tok[i] < kv_len ? ld_global16(kp + koff[i]) : u32x4{0, 0, 0, 0};
        }
    };
    auto issue_v = [&](int t, auto full_tag) {
        constexpr bool FULL = decltype(full_tag)::value;
        const int kt0       = t * KT;
        const char* vp      = vbase + (long long)kt0 * kstride * 2;
        if constexpr(FULL)
        {
#pragma unroll
            for(int i = 0; i < FPW; i++)
                vreg[i] = ld_global_tr16(vp + lane_off(voff[i], kt0));
        }
        else
        {
#pragma unroll
            for(int i = 0; i < FPW; i++)
            {
                // rows past the sequence load the last row instead and are zeroed below
                const int vt = min(kt0 + v_tok[i], kv_len - 1) - kt0;
                vreg[i] = ld_global_tr16(vp + (long long)(((long long)vt * kstride + v_dim[i]) * 2));
                // after the transposed load this lane holds keys vk0..vk0+7 of one dim
                const int vk0 = kt0 + (vslot[i] % NI) * 16 + half * 8;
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
        for(int i = 0; i < FPW; i++)
            *reinterpret_cast<u32x4*>(sb + kslot[i] * FRAG + lane * 16) = kreg[i];
    };
    auto store_v = [&](int buf) {
        char* sb = smem + buf * STAGE + KBYTES;
#pragma unroll
        for(int i = 0; i < FPW; i++)
            *reinterpret_cast<u32x4*>(sb + vslot[i] * FRAG + lane * 16) = vreg[i];
    };
    auto ldfrag = [&](const char* p) { return *reinterpret_cast<const bf16x8*>(p + lane * 16); };
    const int n_full = kv_len / KT; // tiles entirely inside the sequence
    auto issue_kv    = [&](int t) {
        if(t < n_full)
        {
            issue_k(t, std::true_type{});
            issue_v(t, std::true_type{});
        }
        else
        {
            issue_k(t, std::false_type{});
            issue_v(t, std::false_type{});
        }
    };

    // QK and softmax update for the two 16-key blocks of the resident tile; returns P^T in bf16
    auto qk_softmax = [&](const char* sb, int kt0, bf16x8& pb0, bf16x8& pb1, auto masked_tag) {
        constexpr bool MASKED = decltype(masked_tag)::value;
        f32x8 s0 = f32x8{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
        bf16x8 a0 = ldfrag(sb), a1 = ldfrag(sb + 8 * FRAG);
#pragma unroll
        for(int dc = 0; dc < 8; dc++)
        {
            bf16x8 n0 = a0, n1 = a1;
            if(dc < 7)
            {
                n0 = ldfrag(sb + (dc + 1) * FRAG);
                n1 = ldfrag(sb + (8 + dc + 1) * FRAG);
            }
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, qf[dc], s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, qf[dc], s1);
            a0 = n0;
            a1 = n1;
        }
        softmax_step<MASKED, DEFAULT_SCALE>(s0,
                                            s1,
                                            max(last_raw, 0) - (kt0 + half * 8),
                                            P.scale_log2,
                                            m_used,
                                            m_thr,
                                            l_run,
                                            l_run2,
                                            o,
                                            pb0,
                                            pb1);
    };

    // tile t: issue the global loads of tile t+1, compute QK and the softmax of tile t, then store
    // tile t+1 into the free buffer; the copy registers are dead again before the PV phase, which
    // holds the most registers
    auto tile_step = [&](int t, auto masked_tag) {
        constexpr bool MASKED = decltype(masked_tag)::value;
        const int buf         = t & 1;
        const int kt0         = t * KT;
        const char* sb        = smem + buf * STAGE;
        if(t + 1 < ntiles)
            issue_kv(t + 1);
        const bool active = MASKED ? kt0 < wkey_end : wave_has_rows;
        bf16x8 pb0, pb1;
        if(active)
            qk_softmax(sb, kt0, pb0, pb1, masked_tag);
        // V^T fragment loads stay behind the softmax (issued among the exps they were slower)
        __builtin_amdgcn_sched_barrier(0);
        if(t + 1 < ntiles)
        {
            store_k(buf ^ 1);
            store_v(buf ^ 1);
        }
        // V^T fragments in two halves through the same eight registers (the VGPR peak stays below
        // the 192 of eight waves per SIMD without spills): the first PV half runs before the
        // signal, which follows this wave's last LDS read of tile t and store of tile t+1; the
        // second half overlaps the other waves' arrival, and the wait comes only before the next
        // tile's reads
        bf16x8 va[8];
        if(active)
        {
            const char* vf = sb + KBYTES;
#pragma unroll
            for(int i = 0; i < 8; i++)
                va[i] = ldfrag(vf + i * FRAG);
#pragma unroll
            for(int db = 0; db < 4; db++)
            {
                o[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va[2 * db], pb0, o[db]);
                o[db] =
                    __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va[2 * db + 1], pb1, o[db]);
            }
#pragma unroll
            for(int i = 0; i < 8; i++)
                va[i] = ldfrag(vf + (8 + i) * FRAG);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_sched_barrier(0); // keep the second PV half after the signal
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_sched_barrier(0);
        if(active)
        {
#pragma unroll
            for(int db = 4; db < 8; db++)
            {
                o[db] =
                    __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va[2 * (db - 4)], pb0, o[db]);
                o[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    va[2 * (db - 4) + 1], pb1, o[db]);
            }
        }
        __builtin_amdgcn_s_barrier_wait(-1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };

    if(ntiles > 0)
    {
        issue_kv(0);
        store_k(0);
        store_v(0);
        lds_barrier();
    }

    // tiles before n_plain need no mask for any row of the workgroup (and lie inside kv_len)
    const int n_plain = CAUSAL ? min(ntiles, max(0, ctx + p0 / G + 1) / KT) : kv_len / KT;
    int t             = 0;
    for(; t < n_plain; t++)
        tile_step(t, std::false_type{});
    for(; t < ntiles; t++)
        tile_step(t, std::true_type{});

    if(ridx < 0)
        return;
    l_run += l_run2;
    const float l_tot = l_run + xhalf(l_run);
    const float inv   = (last_raw < 0 || !(l_tot > 0.f)) ? 0.f : 1.0f / l_tot;
    __bf16* op        = reinterpret_cast<__bf16*>(P.out) + (long long)ridx * D + half * 8;
#pragma unroll
    for(int db = 0; db < 8; db++)
    {
        f32x8 x                                  = o[db] * inv;
        *reinterpret_cast<bf16x8*>(op + db * 16) = pack8(x);
    }
}

// Online-softmax update with one S^T block (keys half*8..+7 of a 16-key block), as softmax_step.
template <bool MASKED, bool DEFAULT_SCALE>
__device__ __forceinline__ void softmax_step1(f32x8& s,
                                              int lim,
                                              float scale_log2,
                                              float& m_used,
                                              float& m_thr,
                                              float& l_run,
                                              f32x8 (&o)[8],
                                              bf16x8& pb)
{
    if constexpr(MASKED)
    {
#pragma unroll
        for(int i = 0; i < 8; i++)
            if(i > lim)
                s[i] = -__builtin_inff();
    }
    float mx = s[0];
#pragma unroll
    for(int i = 1; i < 8; i++)
        mx = __builtin_fmaxf(mx, s[i]);
    const float sc = DEFAULT_SCALE ? kDefaultScaleLog2 : scale_log2;
    if(__builtin_amdgcn_ballot_w32(mx > m_thr))
    {
        const float ms    = __builtin_fmaxf(mx, xhalf(mx)) * sc;
        const bool need   = ms > m_used;
        const float mnew  = need ? ms : m_used;
        const float alpha = need ? __builtin_amdgcn_exp2f(m_used - mnew) : 1.0f;
        l_run *= alpha;
#pragma unroll
        for(int db = 0; db < 8; db++)
            o[db] *= alpha;
        m_used = mnew;
        m_thr  = (mnew + kLazyLog2) * (1.0f / sc);
    }
    f32x8 p;
    float negm = -m_used;
    asm("" : "+v"(negm));
#pragma unroll
    for(int i = 0; i < 8; i++)
        p[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(s[i], sc, negm));
    pb = pack8_p(p);
    const bf16x2 one2 = {(__bf16)1.0f, (__bf16)1.0f};
    const u32x4 r     = __builtin_bit_cast(u32x4, pb);
    float la          = l_run;
#pragma unroll
    for(int j = 0; j < 4; j++)
    {
        const unsigned w0 = r[j];
        la = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, w0), one2, la, false);
    }
    l_run = la;
}

// One workgroup owns 16 rows of one (sequence, KV head). Its NS waves split the key range: each
// reads the K and V^T fragments of its keys straight from global memory, 16 keys per step, and
// keeps its own online-softmax state; with NS > 1 the states are merged through LDS once at the
// end. A lone wave is bound by the latency of its own loads, so splitting the keys multiplies the
// loads in flight. For row spaces that do not fill the machine with eight-wave workgroups; the
// grid is (16-row blocks of the longest sequence, KV heads, sequences).
constexpr int SPLIT_O    = 8 * 32 * 32;        // bytes of one wave's output accumulators
constexpr int SPLIT_SLOT = SPLIT_O + 2 * 128;  // plus its running max and row sum

template <int NS, bool CAUSAL, bool DEFAULT_SCALE>
__device__ __forceinline__ void fwd_body_split(const Params& P)
{
    constexpr int KB = 16; // keys per step
    const int lane   = threadIdx.x & 31;
    const int w      = uniform_i32(threadIdx.x >> 5);
    const int half   = lane >> 4;
    const int G      = P.group;
    const int b      = blockIdx.z;
    const int kvh    = blockIdx.y;
    const int p0     = blockIdx.x * 16;

    // all four offsets are requested before the first branch needs one of them
    load_args_now(P);
    const int q0     = uniform_i32(P.cu_q[b]);
    const int q1     = uniform_i32(P.cu_q[b + 1]);
    const int k0     = uniform_i32(P.cu_k[b]);
    const int kv_len = uniform_i32(P.cu_k[b + 1]) - k0;
    const int qlen   = q1 - q0;
    const int rows   = qlen * G;
    if(p0 >= rows)
        return;
    const int qend    = min(rows, p0 + 16);
    const int ctx     = kv_len - qlen; // causal mask aligned to the bottom right
    const int key_end = CAUSAL ? min(kv_len, max(0, ctx + (qend - 1) / G + 1)) : kv_len;
    const int nblk    = (key_end + KB - 1) / KB;
    // steps before n_plain need no mask for any row of the workgroup; steps before n_full lie
    // inside the sequence
    const int n_plain = CAUSAL ? min(nblk, max(0, ctx + p0 / G + 1) / KB) : kv_len / KB;
    const int n_full  = kv_len / KB;
    // key steps of this wave
    const int t_begin = NS == 1 ? 0 : (int)((long long)nblk * w / NS);
    const int t_end   = NS == 1 ? nblk : (int)((long long)nblk * (w + 1) / NS);

    const int r          = p0 + (lane & 15);
    const bool row_valid = r < qend;
    const int tok        = r / G;
    const int ridx       = row_valid ? (q0 + tok) * P.heads_q + kvh * G + (r - tok * G) : -1;
    const int last_raw   = CAUSAL ? min(ctx + tok, kv_len - 1) : kv_len - 1;

    bf16x8 qf[8];
    {
        const __bf16* qp = reinterpret_cast<const __bf16*>(P.q) + (long long)ridx * D + half * 8;
#pragma unroll
        for(int dc = 0; dc < 8; dc++)
            qf[dc] = row_valid ? __builtin_bit_cast(bf16x8, ld_global16(qp + dc * 16))
                               : __builtin_bit_cast(bf16x8, u32x4{0, 0, 0, 0});
    }

    f32x8 o[8];
#pragma unroll
    for(int db = 0; db < 8; db++)
        o[db] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_used = kNoKeyLog2;
    float m_thr  = -__builtin_inff();
    float l_run  = 0.f;

    const long long kstride = (long long)P.heads_kv * D;
    const long long kv_off  = ((long long)k0 * P.heads_kv + kvh) * D * 2;
    const char* kbase       = reinterpret_cast<const char*>(P.k) + kv_off;
    const char* vbase       = reinterpret_cast<const char*>(P.v) + kv_off;
    // K fragment dc: key (lane & 15), dims dc*16 + half*8; V^T fragment dc (transposed load): key
    // (lane >> 4)*8 + (lane & 7), dims dc*16 + ((lane >> 3) & 1)*8. Consecutive fragments are
    // 32 bytes apart, so one per-lane offset serves all eight
    const int v_tok     = (lane >> 4) * 8 + (lane & 7);
    const int v_dim     = ((lane >> 3) & 1) * 8;
    const unsigned koff = (unsigned)(((long long)(lane & 15) * kstride + half * 8) * 2);
    const unsigned voff = (unsigned)(((long long)v_tok * kstride + v_dim) * 2);
    auto lane_off       = [](unsigned off, int kt0) {
        asm("" : "+v"(off) : "s"(kt0));
        return off;
    };

    u32x4 kreg[8] = {}, vreg[8] = {};
    auto issue_k = [&](int t) {
        const int kt0  = t * KB;
        const char* kp = kbase + (long long)kt0 * kstride * 2;
        if(t < n_full)
        {
            const unsigned off = lane_off(koff, kt0);
#pragma unroll
            for(int dc = 0; dc < 8; dc++)
                kreg[dc] = ld_global16(kp + off + dc * 32);
        }
        else
        { // keys past the sequence are neither read nor allowed to reach PV
#pragma unroll
            for(int dc = 0; dc < 8; dc++)
                kreg[dc] = kt0 + (lane & 15) < kv_len ? ld_global16(kp + koff + dc * 32)
                                                      : u32x4{0, 0, 0, 0};
        }
    };
    auto issue_v = [&](int t) {
        const int kt0  = t * KB;
        const char* vp = vbase + (long long)kt0 * kstride * 2;
        if(t < n_full)
        {
            const unsigned off = lane_off(voff, kt0);
#pragma unroll
            for(int dc = 0; dc < 8; dc++)
                vreg[dc] = ld_global_tr16(vp + off + dc * 32);
        }
        else
        {
            // rows past the sequence load the last row instead and are zeroed below; after the
            // transposed load this lane holds keys kt0 + half*8 .. +7 of one dim
            const int vt       = min(kt0 + v_tok, kv_len - 1) - kt0;
            const long long vo = ((long long)vt * kstride + v_dim) * 2;
#pragma unroll
            for(int dc = 0; dc < 8; dc++)
            {
                i16x8 e = __builtin_bit_cast(i16x8, ld_global_tr16(vp + vo + dc * 32));
#pragma unroll
                for(int j = 0; j < 8; j++)
                    if(kt0 + half * 8 + j >= kv_len)
                        e[j] = 0;
                vreg[dc] = __builtin_bit_cast(u32x4, e);
            }
        }
    };

    // step t: QK of the resident K fragments, K of step t+1 on its way during the softmax, PV of
    // the resident V^T fragments, V^T of step t+1 on its way during the next QK
    auto step = [&](int t, auto masked_tag) {
        constexpr bool MASKED = decltype(masked_tag)::value;
        const int kt0         = t * KB;
        f32x8 s               = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for(int dc = 0; dc < 8; dc++)
            s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                __builtin_bit_cast(bf16x8, kreg[dc]), qf[dc], s);
        if(t + 1 < t_end)
            issue_k(t + 1);
        bf16x8 pb;
        softmax_step1<MASKED, DEFAULT_SCALE>(
            s, max(last_raw, 0) - (kt0 + half * 8), P.scale_log2, m_used, m_thr, l_run, o, pb);
#pragma unroll
        for(int db = 0; db < 8; db++)
            o[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                __builtin_bit_cast(bf16x8, vreg[db]), pb, o[db]);
        if(t + 1 < t_end)
            issue_v(t + 1);
    };

    if(t_begin < t_end)
    {
        issue_k(t_begin);
        issue_v(t_begin);
    }
    int t              = t_begin;
    const int t_plain = min(t_end, n_plain);
    for(; t < t_plain; t++)
        step(t, std::false_type{});
    for(; t < t_end; t++)
        step(t, std::true_type{});

    if constexpr(NS > 1)
    {
        // waves 1.. hand their state to wave 0, which merges: each state is its sums times
        // 2^m_used, so two states combine under the larger m_used
        __shared__ __attribute__((aligned(32))) char smem[(NS - 1) * SPLIT_SLOT];
        if(w > 0)
        {
            char* sb = smem + (w - 1) * SPLIT_SLOT;
#pragma unroll
            for(int db = 0; db < 8; db++)
                *reinterpret_cast<f32x8*>(sb + db * 1024 + lane * 32) = o[db];
            *reinterpret_cast<float*>(sb + SPLIT_O + lane * 4)       = m_used;
            *reinterpret_cast<float*>(sb + SPLIT_O + 128 + lane * 4) = l_run;
        }
        lds_barrier();
        if(w > 0)
            return;
#pragma unroll
        for(int i = 0; i < NS - 1; i++)
        {
            const char* sb   = smem + i * SPLIT_SLOT;
            const float m_s  = *reinterpret_cast<const float*>(sb + SPLIT_O + lane * 4);
            const float l_s  = *reinterpret_cast<const float*>(sb + SPLIT_O + 128 + lane * 4);
            const float mnew = __builtin_fmaxf(m_used, m_s);
            // equal maxima (also two states without a key) keep the sums as they are
            const float a0 = m_used == mnew ? 1.0f : __builtin_amdgcn_exp2f(m_used - mnew);
            const float a1 = m_s == mnew ? 1.0f : __builtin_amdgcn_exp2f(m_s - mnew);
            l_run          = l_run * a0 + l_s * a1;
#pragma unroll
            for(int db = 0; db < 8; db++)
            {
                const f32x8 x = *reinterpret_cast<const f32x8*>(sb + db * 1024 + lane * 32);
                o[db]         = o[db] * a0 + x * a1;
            }
            m_used = mnew;
        }
    }

    if(ridx < 0)
        return;
    const float l_tot = l_run + xhalf(l_run);
    const float inv   = (last_raw < 0 || !(l_tot > 0.f)) ? 0.f : 1.0f / l_tot;
    __bf16* op        = reinterpret_cast<__bf16*>(P.out) + (long long)ridx * D + half * 8;
#pragma unroll
    for(int db = 0; db < 8; db++)
    {
        f32x8 x                                  = o[db] * inv;
        *reinterpret_cast<bf16x8*>(op + db * 16) = pack8(x);
    }
}

#endif // __gfx1201__ or host pass

} // namespace mha_varlen_gfx1201
