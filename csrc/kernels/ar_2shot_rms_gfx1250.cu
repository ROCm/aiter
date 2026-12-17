// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1250 large-message all-reduce + residual add + RMSNorm (bf16, TP2/TP4),
// for prefill-sized inputs (tens of MiB) where the Lamport kernels run out of
// inbox and the route is otherwise the 2-stage fused kernel or RCCL + a
// separate RMSNorm.
//
//   phase 1  reduce-scatter, pushed: the rows are ngpus contiguous chunks of
//            R = ceil(rows / ngpus); every rank stores the rows of chunk c into
//            its slot of rank c's RS ring (remote stores, the faster direction
//            on MI455X: ~1.4 TB/s egress per GPU against ~1.15 TB/s ingress for
//            peer loads, all four GPUs at once).
//   phase 2  the owner sums its chunk in fp32 in rank order (the bits of the
//            Lamport kernels), rounds to bf16 once, pushes the sum into its
//            slot of every peer's AG ring, and adds the residual and
//            normalizes its own rows.
//   phase 3  every rank adds the residual and normalizes the peers' rows from
//            its AG ring.
//
// Sync: block b owns rows b, b + G, ... of every chunk on every rank, so it
// only waits for block b of its peers: a flag per (phase, sender, block),
// 128 B apart, in cached IPC memory, written with a system-scope store once
// the block's remote data stores have completed (s_wait_storecnt; a
// system-scope release fence is a full L2 writeback on gfx1250 and costs
// milliseconds), polled with system-scope loads. Data is stored and loaded
// with system-scope 128-bit accesses, so no cache maintenance is needed.
// Epochs are a per-block counter in the rank's own flag region; every call of
// a given size launches the same grid on every rank, so the counters of block
// b agree across ranks even when the grid changes between calls.
//
// Inboxes are a fixed ring, not sized by the input: a rank's buffer is
// [flags | RS ring | AG ring], a ring has one slot per peer (none for the rank
// itself: its own share is read from `in` and normalized in place), and a
// slot holds L rows a block: row m of block b sits in ring row
// (m % L) * G + b. A block runs its rows in steps of st rows (step i: rows
// i * st ...), so a ring row is reused every L / st steps. The flags the
// phases already wait on are the credits:
//   - AG ring: an owner stores step s of its sums only after it saw every
//     peer's RS flag of step s, sent once the peer has normalized its AG step
//     s - 2 (phase 3 of step s - 2 runs in iteration s, before the flag), so
//     steps s - 1 and s are the only ones in flight: L >= 2 st.
//   - RS ring: a sender stores step i in iteration i, after phase 3 of step
//     i - 3, i.e. after every owner's AG flag of step i - 3, sent once the owner
//     had summed its RS step i - 3: steps i - 2 ... i in flight, L >= 3 st. With
//     L < 3 st (but >= 2 st) the sender waits for the owners' AG flag of step
//     i - 2 before it stores step i.
//
// Reuse across calls: a rank enters call k+1 only after its call k finished,
// and its phase 3 waited for every owner's phase-2 flag, sent after that owner
// had read its RS ring; an AG ring is written in call k+1 only after the
// writer saw the reader's call k+1 phase-1 flag. So no barrier is needed at
// either end, eager or in a CUDA graph.
//
// out / residual_out follow ar_rmsnorm_gfx1250 and the Lamport fused kernel
// step by step (round the sum to bf16, add the residual in fp32, 32-lane
// butterfly then a serial sum over the waves of the row, x * (rsqrt * w)).
#include "ar_2shot_rms_gfx1250.h"
#include "aiter_stream.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace aiter {
namespace ar2s {

constexpr int kMaxBlocks = 1024;
constexpr int kMaxRanks  = 4;
// loads a flag poll may take before it gives up: the launch then traps (no hang, no silent output)
constexpr int kMaxPolls = 20000000;
constexpr int kFlagPad   = 32; // uint32 a flag: 128 B apart

// The flag region at the start of a rank's buffer, in uint32 for W ranks and a
// grid of at most gmax blocks: rs[W][gmax][kFlagPad], ag[W][gmax][kFlagPad]
// (indexed by the sender), counter[gmax] (the rank's own block epochs), err
// (polls of this rank that gave up, then trapped).
__host__ __device__ constexpr uint32_t flag_ag_off(int W, int gmax)
{
    return (uint32_t)W * gmax * kFlagPad;
}
__host__ __device__ constexpr uint32_t flag_counter_off(int W, int gmax)
{
    return 2 * flag_ag_off(W, gmax);
}
inline int64_t flags_bytes(int W, int gmax)
{
    return ((int64_t)(flag_counter_off(W, gmax) + gmax + 1) * 4 + 4095) / 4096 * 4096;
}

struct __align__(16) Peers
{
    char* data[kMaxRanks];      // the rings (past the flag region)
    uint32_t* flags[kMaxRanks]; // the flag regions
};

using u32x4      = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;
using u32x4_gptr = __attribute__((address_space(1))) u32x4*;

#if defined(__gfx1250__) || defined(__gfx1250_strict__)
// System-scope 16 B store / load. Upstream LLVM has only the av builtins (a
// memory-scope argument); ROCm's compiler also has the global pair, which it
// plans to remove (ROCm/llvm-project#4184). Same instructions either way. Only
// the gfx1250 kernel uses them, so no other pass parses them.
__device__ __forceinline__ void st_sys(void* p, u32x4 v)
{
#if __has_builtin(__builtin_amdgcn_av_store_b128)
    __builtin_amdgcn_av_store_b128((u32x4_gptr)p, v, __MEMORY_SCOPE_SYSTEM);
#else
    __builtin_amdgcn_global_store_b128((u32x4_gptr)p, v, "");
#endif
}
__device__ __forceinline__ u32x4 ld_sys(const void* p)
{
#if __has_builtin(__builtin_amdgcn_av_load_b128)
    return __builtin_amdgcn_av_load_b128((u32x4_gptr)p, __MEMORY_SCOPE_SYSTEM);
#else
    return __builtin_amdgcn_global_load_b128((u32x4_gptr)p, "");
#endif
}
#endif // defined(__gfx1250__) || defined(__gfx1250_strict__)
// gfx1250 asynchronous global -> LDS copy, 16 B a lane (counted by ASYNCcnt; SYS: system scope)
typedef int i32x4v __attribute__((vector_size(16)));
template <bool SYS>
__device__ __forceinline__ void ld_async(const void* g, void* l)
{
    __builtin_amdgcn_global_load_async_to_lds_b128((__attribute__((address_space(1))) i32x4v*)g,
                                                   (__attribute__((address_space(3))) i32x4v*)l, 0, SYS ? 24 : 0);
}
__device__ __forceinline__ uint32_t f2bf(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return (u >> 16) | 0x40u; // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}
__device__ __forceinline__ void unpack(u32x4 v, float* x)
{
#pragma unroll
    for(int j = 0; j < 4; ++j)
    {
        x[2 * j]     = __uint_as_float(v[j] << 16);
        x[2 * j + 1] = __uint_as_float(v[j] & 0xffff0000u);
    }
}
__device__ __forceinline__ u32x4 pack(const float* x)
{
    u32x4 v;
#pragma unroll
    for(int j = 0; j < 4; ++j)
        v[j] = f2bf(x[2 * j]) | (f2bf(x[2 * j + 1]) << 16);
    return v;
}
__device__ __forceinline__ bool epoch_before(uint32_t observed, uint32_t target)
{
    return static_cast<int32_t>(observed - target) < 0;
}
__device__ __forceinline__ void signal_flag(uint32_t* p, uint32_t v)
{
    __scoped_atomic_store_n(p, v, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}



// ---------------------------------------------------------------------------------------------
// The kernel (gfx1250 ISA notes):
//   - __syncthreads() is a workgroup release fence and compiles to s_wait_storecnt 0 before
//     s_barrier, which would make every row wait for its own remote stores to be acked: the
//     row-local norm-sum barrier is LDS-only, and the only store drains are the ones
//     before a flag;
//   - loads are straight-line (no per-chunk `if` around each load);
//   - pipeline: iteration i pushes step i's RS rows, reduces + AG-pushes step i - 1 once every
//     peer flagged it, copies step i - 2 once its owner flagged it, then drains its stores and
//     flags RS step i and AG step i - 1. A step is st rows of a block (the host picks st from
//     the ring depth L; st = the whole share when it fits the ring). A flag value counts steps,
//     not calls: block b's counter advances by its step count S_b a call (the same on every
//     rank: it depends on b, R, G and st only). A rank's RS ring rows of a step are read before
//     its AG flag of that step; an AG ring row is written only after the writer saw the
//     reader's RS flag of that step in the same call (see the ring credits at the top);
//   - flag polls are bounded (maxit loads); a poll that gives up counts in the err word and traps:
//     the launch fails instead of hanging or returning output read from an unfinished ring;
//   - <= 64 VGPRs (__launch_bounds__(1024, 16)): two 768-thread blocks a CU are resident only
//     then (80 VGPRs measured one block a CU: half the grid started ~150-190 us late);
//   - phase 2 is bound by its loads' latency, ~12-16 us a row; the next row's NG + 1 packs are
//     copied into LDS asynchronously (global_load_async_to_lds_b128, system scope for the
//     ring, s_wait_asynccnt) during this row's arithmetic, without holding VGPRs.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void lds_barrier()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
__device__ __forceinline__ void wait_flag_bounded(const uint32_t* p, uint32_t target, int maxit, uint32_t* err)
{
    for(int it = 0; it < maxit; ++it)
        if(!epoch_before(__scoped_atomic_load_n(p, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM), target))
            return;
    atomicAdd(err, 1u);
    // The peer never arrived: its ring data is not there, so any output would be wrong and the
    // next call's ring reuse would no longer hold. Fail the launch.
    __builtin_trap();
}
// block_sum with an LDS-only barrier; the serial sum over the waves keeps block_sum's order
__device__ __forceinline__ float block_sum2(float v, float (*partial)[32], int& buf)
{
    for(int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off);
    // wave index in an SGPR: no VGPR address kept live (or spilled) across the row
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    if(__lane_id() == 0)
        partial[buf][wid] = v;
    lds_barrier();
    const int nw    = blockDim.x / 32;
    const float4* p = reinterpret_cast<const float4*>(partial[buf]);
    float r         = 0.f;
#pragma unroll
    for(int h = 0; h < 2; ++h) // two batches of 4 float4 (16 VGPRs), the waves in order
    {
        if(16 * h >= nw)
            break;
        float4 q[4];
#pragma unroll
        for(int i = 0; i < 4; ++i)
            q[i] = p[4 * h + i];
#pragma unroll
        for(int i = 0; i < 4; ++i)
        {
            const int w0 = 16 * h + 4 * i;
            if(w0 == 0)
                r = q[i].x;
            else if(w0 < nw)
                r += q[i].x;
            if(w0 + 1 < nw)
                r += q[i].y;
            if(w0 + 2 < nw)
                r += q[i].z;
            if(w0 + 3 < nw)
                r += q[i].w;
        }
    }
    buf ^= 1;
    return r;
}
// w: the weight pack, unpacked (and the Gemma 1 added) here
__device__ __forceinline__ void norm_packs2(
    const float* x, u32x4 wpk, float wadd, float eps, int hidden, float (*partial)[32], int& buf,
    u32x4& res_pack, u32x4& out_pack)
{
    float sq = 0.f;
#pragma unroll
    for(int j = 0; j < 8; ++j)
        sq += x[j] * x[j];
    const float inv_rms = rsqrtf(block_sum2(sq, partial, buf) / hidden + eps);
    res_pack            = pack(x);
    float w[8];
    unpack(wpk, w);
#pragma unroll
    for(int j = 0; j < 8; ++j)
        w[j] += wadd;
    float o[8];
#pragma unroll
    for(int j = 0; j < 8; ++j)
        o[j] = x[j] * (inv_rms * w[j]);
    out_pack = pack(o);
}

// s_wait_asynccnt takes an immediate: at most n async loads left in flight (n < 10, else 0)
__device__ __forceinline__ void wait_async_le(int n)
{
    switch(n)
    {
#define AR2S_WAIT_CASE(N) \
    case N: __builtin_amdgcn_s_wait_asynccnt(N); break;
        AR2S_WAIT_CASE(1)
        AR2S_WAIT_CASE(2)
        AR2S_WAIT_CASE(3)
        AR2S_WAIT_CASE(4)
        AR2S_WAIT_CASE(5)
        AR2S_WAIT_CASE(6)
        AR2S_WAIT_CASE(7)
        AR2S_WAIT_CASE(8)
        AR2S_WAIT_CASE(9)
#undef AR2S_WAIT_CASE
    default: __builtin_amdgcn_s_wait_asynccnt(0); break;
    }
}
// LDS barrier after a flag poll; the compiler barriers keep the ring loads below the poll
__device__ __forceinline__ void poll_barrier()
{
    asm volatile("" ::: "memory");
    lds_barrier();
    asm volatile("" ::: "memory");
}
// Every per-thread address is a uniform base plus a 32-bit pack index (SGPR base + scaled VGPR
// offset), which keeps the 64-bit address arithmetic out of the VGPRs.
// Phase 2 (stage B) reads its rows through a double-buffered LDS slot of NG + 1 packs a
// thread (the NG summands and the residual, dynamic LDS), loaded asynchronously one row ahead:
// the next row's loads are in flight during this row's arithmetic without holding VGPRs.
//
// Ring: slot `slot` packs a peer; RS ring slots first, then the AG ring. The slot of sender /
// owner g in rank x's ring is (g - x) mod NG - 1, so peer k (rank + k) stores into slot
// NG - 1 - k of the peer it pushes to, and this rank reads chunk (rank + k)'s AG rows from
// slot k - 1. L rows a block a slot, st rows a step (L >= 2 st).
template <int NG>
__global__ void __launch_bounds__(1024, 16) ar2s_rms_kernel(Peers peers,
                                                             int rank,
                                                             const u32x4* __restrict__ in,
                                                             const u32x4* __restrict__ res,
                                                             const u32x4* __restrict__ wgt,
                                                             u32x4* __restrict__ out,
                                                             u32x4* __restrict__ res_out,
                                                             int N,
                                                             int R,
                                                             uint32_t slot,
                                                             int L,
                                                             int st,
                                                             int gmax,
                                                             float eps,
                                                             bool gemma,
                                                             int maxit)
{
// gfx1250-only instructions (async global -> LDS); the other device passes get an empty body.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    __shared__ __align__(16) float partial[2][32];
    __shared__ uint32_t s_base;
    extern __shared__ __align__(16) u32x4 ar2s_pf[]; // [2][NG + 1][rp]
    int buf           = 0;
    const uint32_t t  = threadIdx.x;
    const uint32_t rp = blockDim.x; // 16B packs a row
    const int b       = blockIdx.x;
    const int G       = gridDim.x;
    const int hidden  = rp * 8;
    const uint32_t agof  = (uint32_t)(NG - 1) * slot; // the AG ring, after the RS ring
    const uint32_t fag   = flag_ag_off(NG, gmax);
    uint32_t* my_flags   = peers.flags[rank];
    uint32_t* counter    = my_flags + flag_counter_off(NG, gmax);
    uint32_t* err        = counter + gmax;
    const u32x4* my_data = reinterpret_cast<const u32x4*>(peers.data[rank]);
    if(t == 0)
        s_base = counter[b];
    __syncthreads();
    const uint32_t base = s_base;

    // k = 0..NG-1 is chunk / rank (rank + k) % NG
    int rows_k[NG];
#pragma unroll
    for(int k = 0; k < NG; ++k)
    {
        int r     = N - ((rank + k) % NG) * R;
        rows_k[k] = r < 0 ? 0 : (r > R ? R : r);
    }
    int rmin = R; // rows every peer chunk has
#pragma unroll
    for(int k = 1; k < NG; ++k)
        rmin = rows_k[k] < rmin ? rows_k[k] : rmin;
    const int own_rows = rows_k[0];
    auto chunk         = [&](int k) { return (rank + k) % NG; };
    auto peer          = [&](int k) { return reinterpret_cast<u32x4*>(peers.data[(rank + k) % NG]); };
    // pack index of row m of this block in a ring slot
    auto ring = [&](int m) { return ((uint32_t)(m % L) * (uint32_t)G + (uint32_t)b) * rp + t; };
    // the step schedule (b < G <= R: M >= 1)
    const int M = (R - b + G - 1) / G;
    const int S = (M + st - 1) / st;
    auto first  = [&](int s) { return s * st < M ? s * st : M; }; // first row (m) of step s
    // RS ring credit: L < 3 st needs an explicit wait for the owners' AG flag of step i - 2
    const bool credit_wait = L < 3 * st;
    // wait for the AG flag of step s of every owner whose chunk has rows of this block in s
    auto wait_ag = [&](int s) {
        if(t > 0 && t < NG)
        {
            const int c = (rank + (int)t) % NG;
            int r       = N - c * R;
            r           = r < 0 ? 0 : (r > R ? R : r);
            if(b + first(s) * G < r)
                wait_flag_bounded(my_flags + fag + ((uint32_t)c * gmax + b) * kFlagPad, base + s + 1,
                                  maxit, err);
        }
        poll_barrier();
    };

    for(int i = 0; i <= S + 1; ++i)
    {
        bool waited = false; // wait_ag(i - 2) done in this iteration
        // ---- A: reduce-scatter push of step i, two rows of every peer chunk at a time
        if(i < S)
        {
            if(credit_wait && i >= 2)
            {
                wait_ag(i - 2);
                waited = true;
            }
            const int m1 = first(i + 1);
            for(int m = first(i); m < m1; m += 2)
            {
                const int j0      = b + m * G;
                const int j1      = j0 + G;
                const uint32_t i0 = (uint32_t)j0 * rp + t; // in a chunk
                const uint32_t i1 = i0 + (uint32_t)G * rp;
                const uint32_t q0 = ring(m);
                const uint32_t q1 = ring(m + 1);
                if(m + 1 < m1 && j1 < rmin)
                {
                    u32x4 v0[NG], v1[NG];
#pragma unroll
                    for(int k = 1; k < NG; ++k)
                        v0[k] = in[(uint32_t)(chunk(k) * R) * rp + i0];
#pragma unroll
                    for(int k = 1; k < NG; ++k)
                        v1[k] = in[(uint32_t)(chunk(k) * R) * rp + i1];
#pragma unroll
                    for(int k = 1; k < NG; ++k)
                    {
                        const uint32_t ds = (uint32_t)(NG - 1 - k) * slot;
                        st_sys(peer(k) + (ds + q0), v0[k]);
                        st_sys(peer(k) + (ds + q1), v1[k]);
                    }
                }
                else if(m + 1 >= m1 && j0 < rmin)
                {
                    // one row (st = 1 or an odd step): all loads, then all stores
                    u32x4 v0[NG];
#pragma unroll
                    for(int k = 1; k < NG; ++k)
                        v0[k] = in[(uint32_t)(chunk(k) * R) * rp + i0];
#pragma unroll
                    for(int k = 1; k < NG; ++k)
                        st_sys(peer(k) + ((uint32_t)(NG - 1 - k) * slot + q0), v0[k]);
                }
                else
                {
#pragma unroll
                    for(int h = 0; h < 2; ++h)
                    {
                        if(h && m + 1 >= m1)
                            break;
                        const int j       = h ? j1 : j0;
                        const uint32_t ii = h ? i1 : i0;
                        const uint32_t qq = h ? q1 : q0;
#pragma unroll
                        for(int k = 1; k < NG; ++k)
                            if(j < rows_k[k])
                                st_sys(peer(k) + ((uint32_t)(NG - 1 - k) * slot + qq),
                                       in[(uint32_t)(chunk(k) * R) * rp + ii]);
                    }
                }
            }
        }
        // ---- B: the own chunk's rows of step i - 1: sum in rank order (the own slot from `in`),
        // AG push of the sum, residual add + norm
        if(i >= 1 && i <= S && b + first(i - 1) * G < own_rows)
        {
            const int s         = i - 1;
            const int m1        = first(s + 1);
            const uint32_t own0 = (uint32_t)(rank * R); // first row of the own chunk
            const int mb        = first(s);
            // row m's own summand and residual (no peer needed), then the peers' summands (SYS
            // scope, as ld_sys), into LDS slot sl; a row's NG + 1 loads complete in order
            auto issue_own = [&](int m, int sl) {
                const uint32_t io = own0 * rp + (uint32_t)(b + m * G) * rp + t;
                u32x4* l          = ar2s_pf + (uint32_t)sl * (NG + 1) * rp + t;
                ld_async<true>(in + io, l + (uint32_t)rank * rp);
                ld_async<false>(res + io, l + (uint32_t)NG * rp);
            };
            auto issue_peers = [&](int m, int sl) {
                const uint32_t q = ring(m);
                u32x4* l         = ar2s_pf + (uint32_t)sl * (NG + 1) * rp + t;
#pragma unroll
                for(int g = 0; g < NG; ++g)
                    if(g != rank)
                        ld_async<true>(my_data + ((uint32_t)((g - rank + NG) % NG - 1) * slot + q),
                                       l + (uint32_t)g * rp);
            };
            auto issue = [&](int m, int sl) {
                issue_own(m, sl);
                issue_peers(m, sl);
            };
            // the first row's own loads overlap the RS flag wait
            asm volatile("" ::: "memory");
            issue_own(mb, 0);
            if(t < NG && t != rank)
                wait_flag_bounded(my_flags + ((uint32_t)t * gmax + b) * kFlagPad, base + s + 1, maxit,
                                  err);
            poll_barrier();
            issue_peers(mb, 0);
            for(int m = mb, n = 0; m < m1; ++m, ++n)
            {
                const int j = b + m * G;
                if(j >= own_rows)
                    break;
                const uint32_t io = own0 * rp + (uint32_t)j * rp + t; // in a [rows, hidden] tensor
                u32x4 got[NG], rv;
                // the next row's loads go out first; then wait for this row's NG + 1 (in order)
                asm volatile("" ::: "memory");
                if(m + 1 < m1 && j + G < own_rows)
                {
                    issue(m + 1, (n + 1) & 1);
                    __builtin_amdgcn_s_wait_asynccnt(NG + 1);
                }
                else
                    __builtin_amdgcn_s_wait_asynccnt(0);
                asm volatile("" ::: "memory");
                const u32x4* l = ar2s_pf + (uint32_t)(n & 1) * (NG + 1) * rp + t;
#pragma unroll
                for(int g = 0; g < NG; ++g)
                    got[g] = l[(uint32_t)g * rp];
                rv = l[(uint32_t)NG * rp];
                float x[8] = {};
#pragma unroll
                for(int g = 0; g < NG; ++g)
                {
                    float v[8];
                    unpack(got[g], v);
#pragma unroll
                    for(int e = 0; e < 8; ++e)
                        x[e] += v[e];
                }
                const u32x4 sum  = pack(x);
                const uint32_t q = ring(m);
#pragma unroll
                for(int k = 1; k < NG; ++k) // slot NG - 1 - k of peer k's AG ring
                    st_sys(peer(k) + (agof + (uint32_t)(NG - 1 - k) * slot + q), sum);
                float r8[8];
                unpack(sum, x);
                unpack(rv, r8);
#pragma unroll
                for(int e = 0; e < 8; ++e)
                    x[e] += r8[e];
                u32x4 rpk, opk;
                norm_packs2(x, wgt[t], gemma ? 1.f : 0.f, eps, hidden, partial, buf, rpk, opk);
                res_out[io] = rpk;
                out[io]     = opk;
            }
        }
        // ---- C: the peers' rows of step i - 2 from the AG ring: add + norm
        if(i >= 2)
        {
            const int s  = i - 2;
            const int m0 = first(s);
            const int m1 = first(s + 1);
            if(!waited)
                wait_ag(s);
            // the step's rows, chunk-major (k = 1..NG-1, then m), loaded (AG sum, residual) into
            // LDS in batches of NG + 1 rows, all of a batch in flight at once (the LDS of phase
            // B: 2 (NG + 1) packs a thread)
            int pre[NG + 1];
            pre[1] = 0;
#pragma unroll
            for(int k = 1; k < NG; ++k)
            {
                const int r  = rows_k[k];
                const int me = b + m0 * G >= r ? m0 : min(m1, (r - b + G - 1) / G);
                pre[k + 1]   = pre[k] + (me - m0);
            }
            const int total = pre[NG];
            u32x4* lc       = ar2s_pf + t;
            auto row_of     = [&](int r, int& k, int& m) {
                k = 1;
#pragma unroll
                for(int kk = 2; kk < NG; ++kk)
                    if(r >= pre[kk])
                        k = kk;
                m = m0 + r - pre[k];
            };
            for(int r0 = 0; r0 < total; r0 += NG + 1)
            {
                const int nb = min(NG + 1, total - r0);
                asm volatile("" ::: "memory");
                for(int r = 0; r < nb; ++r)
                {
                    int k, m;
                    row_of(r0 + r, k, m);
                    const uint32_t io = (uint32_t)(chunk(k) * R) * rp + (uint32_t)(b + m * G) * rp + t;
                    ld_async<true>(my_data + (agof + (uint32_t)(k - 1) * slot + ring(m)),
                                   lc + (uint32_t)(2 * r) * rp);
                    ld_async<false>(res + io, lc + (uint32_t)(2 * r + 1) * rp);
                }
                for(int r = 0; r < nb; ++r)
                {
                    wait_async_le(2 * (nb - 1 - r)); // this row's two loads landed
                    asm volatile("" ::: "memory");
                    int k, m;
                    row_of(r0 + r, k, m);
                    const uint32_t io = (uint32_t)(chunk(k) * R) * rp + (uint32_t)(b + m * G) * rp + t;
                    const u32x4 sv    = lc[(uint32_t)(2 * r) * rp];
                    const u32x4 rv    = lc[(uint32_t)(2 * r + 1) * rp];
                    float x[8], r8[8];
                    unpack(sv, x);
                    unpack(rv, r8);
#pragma unroll
                    for(int e = 0; e < 8; ++e)
                        x[e] += r8[e];
                    u32x4 rpk, opk;
                    norm_packs2(x, wgt[t], gemma ? 1.f : 0.f, eps, hidden, partial, buf, rpk, opk);
                    res_out[io] = rpk;
                    out[io]     = opk;
                }
            }
        }
        // ---- drain, then flag RS step i and AG step i - 1 to every peer
        if(i <= S)
        {
            asm volatile("s_wait_storecnt 0x0" ::: "memory");
            lds_barrier(); // every wave's stores are acked
            if(t < NG && t != rank)
            {
                uint32_t* pf = peers.flags[t];
                if(i < S)
                    signal_flag(pf + ((uint32_t)rank * gmax + b) * kFlagPad, base + i + 1);
                if(i >= 1)
                    signal_flag(pf + fag + ((uint32_t)rank * gmax + b) * kFlagPad, base + i);
            }
        }
    }
    if(t == 0)
        counter[b] = base + S;
#endif // defined(__gfx1250__) || defined(__gfx1250_strict__)
}

struct Ctx
{
    int rank, world, grid;
    int64_t slot_bytes; // a ring slot: one per peer, in the RS ring and in the AG ring
    Peers peers;
};

} // namespace ar2s

fptr_t init_ar2s_rms(int64_t rank,
                     const std::vector<int64_t>& buf_ptrs,
                     int64_t buffer_bytes,
                     int64_t grid)
{
    const int world = (int)buf_ptrs.size();
    if(world != 2 && world != 4)
        throw std::invalid_argument("ar2s_rms: world size must be 2 or 4");
    auto* c  = new ar2s::Ctx();
    c->rank  = (int)rank;
    c->world = world;
    c->grid  = (int)std::min<int64_t>(std::max<int64_t>(grid, 1), ar2s::kMaxBlocks);
    const int64_t fb = ar2s::flags_bytes(world, c->grid);
    // slots 64 KiB aligned: a ring row then starts on a cache line (a slot only 16-32 B aligned
    // measured 1.3x slower: every wave's 512 B remote store becomes partial-line writes)
    c->slot_bytes = (buffer_bytes - fb) / (2 * (world - 1)) / 65536 * 65536;
    if(c->slot_bytes <= 0 || c->slot_bytes / 16 >= (int64_t(1) << 31) / (2 * (world - 1)))
        throw std::invalid_argument("ar2s_rms: buffer too small or too large");
    for(int r = 0; r < world; ++r)
    {
        c->peers.flags[r] = reinterpret_cast<uint32_t*>(buf_ptrs[r]);
        c->peers.data[r]  = reinterpret_cast<char*>(buf_ptrs[r]) + fb;
    }
    // epochs and flags start at 0; the caller barriers before the first call
    if(hipMemset(c->peers.flags[rank], 0, fb) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
        throw std::runtime_error("ar2s_rms: cannot clear the flag region");
    return reinterpret_cast<fptr_t>(c);
}

int64_t ar2s_rms_max_rows(fptr_t ctx, int64_t hidden)
{
    (void)ctx;
    // the kernel indexes the [rows, hidden] operands with 32-bit packs
    return ((int64_t(1) << 31) - 1) / (hidden / 8);
}

void ar2s_rms(fptr_t ctx,
              int64_t inp,
              int64_t res_inp,
              int64_t w,
              int64_t out,
              int64_t res_out,
              int64_t rows,
              int64_t hidden,
              double eps,
              bool gemma_norm)
{
    auto* c      = reinterpret_cast<ar2s::Ctx*>(ctx);
    const int rp = (int)(hidden / 8);
    if(hidden % 256 != 0 || rp > 1024)
        throw std::invalid_argument("ar2s_rms: hidden must be a multiple of 256 and at most 8192");
    if(rows <= 0)
        return;
    if(rows * rp >= (int64_t(1) << 31))
        throw std::invalid_argument("ar2s_rms: operand past 32-bit pack indexing");
    if(((inp | res_inp | w | out | res_out) & 15) != 0)
        throw std::invalid_argument("ar2s_rms: operands must be 16-byte aligned");
    const int64_t R         = (rows + c->world - 1) / c->world;
    const int64_t slot_rows = c->slot_bytes / (hidden * 2);
    // the whole grid even if the last round of rows leaves blocks idle: fewer,
    // evenly loaded blocks measured slower (each block is latency bound); a slot
    // holds at least 2 rows a block
    const int G = (int)std::min<int64_t>(std::min<int64_t>(c->grid, R), slot_rows / 2);
    if(G < 1)
        throw std::invalid_argument("ar2s_rms: the ring cannot hold 2 rows of this hidden size");
    const int L = (int)std::min<int64_t>(slot_rows / G, 1 << 20); // ring rows a block
    const int M = (int)((R + G - 1) / G);                         // rows of block 0
    // rows a step: the whole share when it fits the ring (no reuse in a call), else a third
    // of the ring (no credit wait), else half of it (credit wait). Measured at hidden 6144,
    // TP4: one step a block is best while it fits; past that, steps of 1-2 rows are level
    // and beat the whole share (192-288 MiB: 0.85x of one step in two launches)
    const int st = M <= L ? M : (L >= 3 ? L / 3 : L / 2);
    hipStream_t stream = aiter::getCurrentHIPStream();
    // phase 2's prefetch: [2][NG + 1][rp] packs of dynamic LDS (122880 B at TP4, hidden 6144)
    const size_t pf_bytes = (size_t)2 * (c->world + 1) * rp * 16;
#define AR2S_LAUNCH(NG)                                                                        \
    do {                                                                                       \
        auto* kp = ar2s::ar2s_rms_kernel<NG>;                                                  \
        (void)hipFuncSetAttribute((const void*)kp, hipFuncAttributeMaxDynamicSharedMemorySize, \
                                  (int)pf_bytes);                                              \
        kp<<<G, rp, pf_bytes, stream>>>(c->peers,                                              \
                                        c->rank,                                               \
                                        (const ar2s::u32x4*)inp,                               \
                                        (const ar2s::u32x4*)res_inp,                           \
                                        (const ar2s::u32x4*)w,                                 \
                                        (ar2s::u32x4*)out,                                     \
                                        (ar2s::u32x4*)res_out,                                 \
                                        (int)rows,                                             \
                                        (int)R,                                                \
                                        (uint32_t)(c->slot_bytes / 16),                        \
                                        L,                                                     \
                                        st,                                                    \
                                        c->grid,                                               \
                                        (float)eps,                                            \
                                        gemma_norm,                                            \
                                        ar2s::kMaxPolls);                                      \
    } while(0)
    switch(c->world)
    {
    case 2: AR2S_LAUNCH(2); break;
    case 4: AR2S_LAUNCH(4); break;
    default: throw std::invalid_argument("ar2s_rms: unsupported world size");
    }
#undef AR2S_LAUNCH
    hipError_t e = hipGetLastError();
    if(e != hipSuccess)
        throw std::runtime_error(std::string("ar2s_rms launch: ") + hipGetErrorString(e));
}

} // namespace aiter
