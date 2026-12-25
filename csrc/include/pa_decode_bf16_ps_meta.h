// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
// GPU metadata generator of the head_major persistent pa_decode_bf16 kernels (pa_decode_bf16_hm_asm),
// used by pa_decode_bf16_hm_metadata_gpu in csrc/py_itfs_cu/asm_pa_decode_bf16.cu.
//
// One workgroup (256 threads) reads context_lens on the device and writes, bit for bit, what the host
// generator (pa_decode_bf16_hm_metadata, stall_pages 0) writes: aiter's serial split, replaced by the
// cost-aware fill with a bisected per-worker cap when that lowers the worst worker cost; work_indptr
// padded with empty workers to a multiple of `pad`; kv_indptr in 64-token chunks with every request at
// a multiple of `chunks`; the q8 first-item records and the request table. No host work per step
// (CUDA-graph safe).
//   - window_left >= 0: a request covers only chunks [max(0, len - q_len - window_left) / 64,
//     ceil(len / 64)); kv_indptr / records keep the request starts.
//   - The first request with length <= 0 ends the batch (CUDA-graph padding must use length 0);
//     batch_dev, if given, bounds it too. An empty batch writes an empty schedule with status 0.
//   - A request the kernels cannot run (length in [1, q_len), or with row_stride more pages than
//     its table row) is dropped: it gets no work items (its output rows are not written) while the
//     other requests are scheduled as if it were not in the batch (the host generator's tables of
//     the kept requests, with their own request indices and kv_indptr); info[0] = kDropped,
//     info[18] / info[19] = dropped requests / first dropped request.
//   - Any other error (lengths too long, bad arguments, capacity) writes an empty schedule, so a
//     launch on the tables computes nothing instead of reading stale ones; info[0] holds the
//     status.
// row_stride > 0 (block-table mode): kv_indptr[b] = chunks * b * row_stride, i.e. kv_indices is a
// [B][row_stride] block table (the kernels read only kv_indptr[b] as the table row).
//
// Reproducing the host's 48-step bisection without 48 sequential greedy fills:
//   fill(C) (cap C, integral item charge c) only looks at floor(fl(fl(C - S) + 1e-9)) for integers
//   S (C - S is exact). Outside a ~1-ulp zone below every integer k - 1e-9 these floors are
//   floor(C + 1e-9) - S, so fill(C) is the integer greedy fill_int(K), K = floor(C + 1e-9). Its
//   smallest feasible K* lies in [ceil(P / W), P / W + c + c (B - 1) / W + 1] (each worker wastes at
//   most c, at most B - 1 extra items): ~c + 4 candidates, one lane each. The bisection's 48 mids are
//   then replayed per candidate: mid >= theta(K*) (smallest double with mid + 1e-9 >= K* exactly) ->
//   feasible, mid + 1e-9 < K* - ulp(K*) -> infeasible (the greedy is monotone), and the <= 3 doubles
//   in between are evaluated with the exact fp64 fill (slow path, only when the walk hits one). The
//   final cap's per-request state (worker and first take) comes from the stored lane scan; every item
//   is then emitted in parallel. With at most four input slots a single wave can search all
//   candidates at once for the usual worker counts and charges; see small_plan below.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>

namespace pa_decode_bf16_ps_meta {

constexpr int kThreads = 256, kWave = 32, kWaves = kThreads / kWave;
constexpr int kMaxBatch = 1024, kMaxWorkers = 1024, kMaxItems = kMaxBatch + kMaxWorkers;
constexpr int kSmallBatch = 4; // one thread's four lengths
constexpr int kMaxCand    = 64; // candidate caps per pass (one lane each)
constexpr int kMaxMembers = 4;  // zone enumeration bound of the reference fp64 search
constexpr uint32_t kStateBytes = 64 * 1024; // LDS for per-lane scan states (else the chosen lane reruns)
constexpr int kRecordDwords = 16;
constexpr int kTBits        = 21; // state word: worker << 21 | first take (pages)

enum Status : int32_t
{
    kOk       = 0,
    kBadArgs  = 1, // includes overlong requests
    kNoCap    = 2,
    kCapacity = 4,
    kDropped  = 6 // some requests dropped (no work, rows not written), the others scheduled
};
// info[]: 0 status, 1 split_rows, 2 items, 3 groups, 4 max_items, 5 generator (1 balanced,
// 0 aiter), 6 K* (0: aiter only), 7 search flags, 8-9 / 10-11: wall clock (100 MHz) at kernel
// start / end (thread 0), 12-17: phase stamps (wall clock, low 32 bits) for profiling,
// 18: dropped requests, 19: first dropped request (-1: none).
// info[7], general path: bit 0 = walk hit an ambiguous cap, 1 = final cap in that zone,
// 2 = integer fill rerun to recover unstored states, 3 = exact fp64 fill.
// small_plan: bit 0 = tried the predecessor of theta(K*), 1 = that fill was feasible.
constexpr int kInfoWords   = 24;
constexpr int kInfoDropped = 18, kInfoFirstDropped = 19;

struct Args
{
    const int32_t* context_lens;
    const int32_t* batch_dev; // optional: B = min(*batch_dev, batch)
    int32_t batch;            // B (capacity of the outputs when batch_dev is given)
    int32_t q_len, workers, pad, gqa;
    // 64-token chunks per KV page (1: page 64, 4: page 256)
    int32_t chunks;
    // 0: cumulative kv_indptr (as the host generator); > 0: kv_indptr[b] = chunks * b * row_stride
    int32_t row_stride;
    int32_t cap_items;    // work_info / reduce_partial_map capacity
    int32_t window_left;  // -1: whole contexts; >= 0: only the chunks the query rows can see
    double item_pages;    // charge per extra item (integral, < 2^20); <= 0: aiter's generator only
    int32_t* kv_indptr;   // [B + 1]
    int32_t* work_indptr; // [round_up(workers, pad) + 1]
    int32_t* work_info;   // [cap_items][8]
    int32_t* reduce_indptr;      // [B + 1]
    int32_t* reduce_final_map;   // [B][2]
    int32_t* reduce_partial_map; // [cap_items]
    int32_t* request_table;      // [B][4]
    int32_t* records;            // [round_up(workers, pad)][16] (64-byte aligned) or null
    int32_t* info;               // [kInfoWords]
};

// ------------------------------------------------------------------ exact fp64
// (round to nearest, never contracted)
__host__ __device__ inline double dadd(double a, double b)
{
#ifdef __HIP_DEVICE_COMPILE__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
__host__ __device__ inline double dsub(double a, double b)
{
#ifdef __HIP_DEVICE_COMPILE__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
__host__ __device__ inline double dmul(double a, double b)
{
#ifdef __HIP_DEVICE_COMPILE__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
__host__ __device__ inline double ddiv(double a, double b)
{
#ifdef __HIP_DEVICE_COMPILE__
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
__host__ __device__ inline uint64_t dbits(double x)
{
    uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}
__host__ __device__ inline double dfrom(uint64_t u)
{
    double x;
    std::memcpy(&x, &u, 8);
    return x;
}
__host__ __device__ inline double next_up(double x) { return dfrom(dbits(x) + 1); }   // x > 0
__host__ __device__ inline double next_down(double x) { return dfrom(dbits(x) - 1); } // x > 0
constexpr double kEps = 1e-9; // the host fill's floor(left + 1e-9)

// m + 1e-9 >= k in exact real arithmetic (TwoSum of m and the double 1e-9)
__host__ __device__ inline bool sum_ge(double m, double k)
{
    const double s = dadd(m, kEps), bb = dsub(s, m);
    const double e = dadd(dsub(m, dsub(s, bb)), dsub(kEps, bb));
    return s > k || (s == k && e >= 0);
}
// smallest positive double m with m + 1e-9 >= k (k >= 1)
__host__ __device__ inline double theta(double k)
{
    double z = dsub(k, kEps);
    if(sum_ge(z, k))
    {
        for(int i = 0; i < 8 && sum_ge(next_down(z), k); ++i)
            z = next_down(z);
        return z;
    }
    for(int i = 0; i < 8 && !sum_ge(z, k); ++i)
        z = next_up(z);
    return z;
}
__host__ __device__ inline double ulp_of(double k)
{ // k >= 1
    const int64_t e = int64_t((dbits(k) >> 52) & 0x7ff) - 1023;
    return dfrom(uint64_t(1023 + e - 52) << 52);
}
__host__ __device__ inline int32_t floor_left(double m, int64_t s)
{ // the host fill's floor(left + 1e-9)
    return int32_t(std::floor(dadd(dsub(m, double(s)), kEps)));
}

// ------------------------------------------------------------------ greedy fills (one lane each)
// Integer fill with cap K (the host fill for a cap C whose floors are all K - S).
// Fresh worker = S of -c. Returns the index of the worker of the last item (>= W: infeasible,
// stopped there). store[b] = worker << 21 | first take.
__host__ __device__ inline int32_t
scan_int(int32_t K, int32_t c, int32_t B, const int32_t* blocks, int32_t W, uint32_t* store)
{
    int32_t w = 0, S = -c;
    const float rk = 1.f / float(K);
    for(int32_t b = 0; b < B; ++b)
    {
        int32_t x = S + c;
        if(x >= K)
            x = 0, ++w;
        const int32_t n = blocks[b];
        if(store)
            store[b] = (uint32_t(w) << kTBits) | uint32_t(n < K - x ? n : K - x);
        x += n;
        if(x > K)
        {
            int32_t q = int32_t(float(x - 1) * rk);
            int32_t r = x - 1 - q * K;
            q += (r >= K) - (r < 0);
            r = x - 1 - q * K;
            q += (r >= K) - (r < 0);
            w += q;
            x -= q * K;
        }
        S = x;
        if(w >= W)
            return w;
    }
    return w;
}
// Exact fp64 fill with cap m (the host fill(m) step for step). kf: the fresh-worker take.
__host__ __device__ inline int32_t scan_exact(double m,
                                              int32_t c,
                                              int32_t B,
                                              const int32_t* blocks,
                                              int32_t W,
                                              uint32_t* store,
                                              int32_t* kf_out)
{
    const int32_t kf = floor_left(m, 0);
    if(kf_out)
        *kf_out = kf;
    if(kf <= 0)
        return W;
    int32_t w  = 0;
    int64_t S  = 0;
    bool fresh = true;
    for(int32_t b = 0; b < B; ++b)
    {
        const int32_t n = blocks[b];
        int32_t cap     = 0;
        if(!fresh)
        {
            S += c;
            cap = floor_left(m, S);
            if(cap <= 0)
                ++w, fresh = true;
        }
        if(fresh)
            S = 0, cap = kf;
        const int32_t t = n < cap ? n : cap;
        if(store)
            store[b] = (uint32_t(w) << kTBits) | uint32_t(t);
        if(t == n)
        {
            S += n;
        }
        else
        {
            const int32_t rem = n - t, q = (rem + kf - 1) / kf;
            w += q;
            S = rem - (q - 1) * kf;
        }
        fresh = false;
        if(w >= W)
            return w;
    }
    return w;
}

// Replay of the bisection (lo = P / W, hi = lo + c B + 2, 48 halvings) for a given K*: 0 done (hi),
// 1 met a mid in the ambiguous zone that is not among `members` (slow path), 2 fill(hi) infeasible
// at the start (host keeps aiter's).
struct Walk
{
    double hi;
    int32_t status;
};
__host__ __device__ inline Walk walk(double lo,
                                     double hi,
                                     double th,
                                     double thlo,
                                     const double* members,
                                     const int32_t* member_ok,
                                     int32_t n_members)
{
    auto feasible = [&](double m) -> int32_t {
        if(m >= th)
            return 1;
        if(m < thlo)
            return 0;
        for(int32_t i = 0; i < n_members; ++i)
            if(m == members[i])
                return member_ok[i];
        return -1;
    };
    const int32_t f0 = feasible(hi);
    if(f0 < 0)
        return {hi, 1};
    if(!f0)
        return {hi, 2};
    for(int it = 0; it < 48; ++it)
    {
        const double mid = dmul(0.5, dadd(lo, hi));
        const int32_t f  = feasible(mid);
        if(f < 0)
            return {hi, 1};
        (f ? hi : lo) = mid;
    }
    return {hi, 0};
}
// doubles m with K - ulp(K) <= m + 1e-9 < K (exact): the only caps whose floors are not all K - S
// or all <= K - 1 - S
__host__ __device__ inline int32_t zone_members(double K, double* out)
{
    const double th = theta(K), thlo = theta(dsub(K, ulp_of(K)));
    int32_t n = 0;
    for(double m = thlo; m < th && n < kMaxMembers; m = next_up(m))
        out[n++] = m;
    return n;
}

// ================================================================== fast search (what the kernel
// runs; the fp64 functions above are the reference forms, also the fallback for a final cap
// outside every model)
__host__ __device__ inline int32_t dexp(double x)
{
    return int32_t((dbits(x) >> 52) & 0x7ff) - 1023;
}
__host__ __device__ inline uint64_t dmant(double x)
{
    return (dbits(x) & ((uint64_t(1) << 52) - 1)) | (uint64_t(1) << 52);
}
__host__ __device__ inline int32_t bitlen64(uint64_t x)
{
#ifdef __HIP_DEVICE_COMPILE__
    return x ? 64 - __clzll(x) : 0;
#else
    return x ? 64 - __builtin_clzll(x) : 0;
#endif
}
// smallest double m with m + 1e-9 >= T (exact), T >= 1/2 a double: T - j u, u the spacing of the
// binade of T - 1e-9 (T's own binade unless T is a power of two), j = floor(1e-9 / u) (1e-9 / u is
// never an integer: its mantissa is odd)
__host__ __device__ inline uint64_t theta_bits(double T)
{
    const uint64_t tb = dbits(T);
    const int32_t eb  = dexp(T) - ((tb & ((uint64_t(1) << 52) - 1)) == 0 ? 1 : 0);
    return tb - (dmant(kEps) >> (eb - dexp(kEps)));
}
// zone of cap K (doubles m with K - ulp(K) <= m + 1e-9 < K): [theta(K - ulp(K)), theta(K))
__host__ __device__ inline uint64_t zone_lo_bits(double K)
{
    const uint64_t kb = dbits(K);
    return theta_bits(
        dfrom(kb - ((kb & ((uint64_t(1) << 52) - 1)) == 0 ? 2 : 1))); // K - ulp(K) (exact)
}
// Rounding threshold of a zone member m of K: the host fill's floor(fl(fl(m - S) + 1e-9))
// is z - [z <= vt] for z = K - S >= 1 (the value z - eps, eps = K - m - 1e-9 in (0, ulp K], rounds
// up to z iff eps is below half the spacing under z, i.e. iff z > 2^(floor(log2 eps) + 54)); z <= 0
// gives a cap <= 0 either way. Returns -1 when vt < 1.
__host__ __device__ inline int32_t member_vt(double K, double m)
{
    const int32_t em = dexp(m), ed = dexp(kEps);
    const uint64_t du = (uint64_t(K) << (52 - em)) - dmant(m); // (K - m) / ulp(m)
    const uint64_t n  = (du << (em - ed)) - dmant(kEps);       // eps / 2^(ed - 52)
    const int32_t x   = bitlen64(n) + 1 + ed;
    return x < 0 ? -1 : x > 30 ? (1 << 30) : (1 << x);
}

// One greedy fill with cap K and rounding threshold vt (-1: the integer fill, every floor K - S),
// branch-free. T = float (exact below 2^24; the quotient trick needs K + max request + c < 2^22) or
// double; nload(b) = pages of request b. Fresh worker: S = -c. Returns the worker of the last item
// (>= W: infeasible), the largest worker cost (pages + c x extra items, valid when feasible) and
// per request (store) worker << 21 | first take.
struct ScanOut
{
    int32_t w, max_cost, kf;
};
template <class T>
struct Scan
{
    T kf, Kt, Kn, KV, ct, rk, hb, S, w, mc;
    int32_t kfi;
    __host__ __device__ Scan(int32_t K, int32_t vt, int32_t c)
    {
        kfi = K - (K <= vt ? 1 : 0);
        kf = T(kfi > 0 ? kfi : 1), Kt = T(K), Kn = T(K - (vt >= 1 ? 1 : 0)),
        KV = vt >= 0 ? T(K - vt) : T(1 << 30), ct = T(c);
#ifdef __HIP_DEVICE_COMPILE__
        rk = sizeof(T) == 4 ? T(__fdiv_rn(1.f, float(kf))) : T(__ddiv_rn(1.0, double(kf)));
#else
        rk = T(1) / kf;
#endif
        hb = T(0.5) * rk;
        S = -ct, w = 0, mc = 0;
    }
    // one request of n pages; returns the state word (worker << 21 | first take)
    __host__ __device__ uint32_t step(T n)
    {
        const T x1    = S + ct;
        const bool nw = x1 >= Kn;
        mc            = nw && S > mc ? S : mc;
        const T x     = nw ? T(0) : x1;
        w += nw ? T(1) : T(0);
        const T E           = x >= KV ? Kt - T(1) : Kt;
        const uint32_t word = (uint32_t(w) << kTBits) | uint32_t(n < E - x ? n : E - x);
        const T s2          = x + n;
        const T r1          = s2 - E - T(1);
        const T q1          = std::floor(std::fma(r1, rk, hb));
        const T sm          = std::fma(-q1, kf, r1) + T(1);
        const bool cut      = s2 > E;
        const T mcut0       = E > mc ? E : mc;
        const T mcut        = q1 >= T(1) && kf > mcut0 ? kf : mcut0;
        mc                  = cut ? mcut : mc;
        w += cut ? q1 + T(1) : T(0);
        S = cut ? sm : s2;
        return word;
    }
    __host__ __device__ ScanOut finish(int32_t W) const
    {
        if(kfi <= 0)
            return {W, 0, kfi};
        return {w >= T(W) ? W : int32_t(w), int32_t(S > mc ? S : mc), kfi};
    }
};
// Scan<T> over the B requests of nb (see Scan); store[b] (nullable) = state word of request b.
template <class T>
__host__ __device__ inline ScanOut
scan_lane(int32_t K, int32_t vt, int32_t c, int32_t B, const T* nb, int32_t W, uint32_t* store)
{
    Scan<T> s(K, vt, c);
    for(int32_t b = 0; b < B; ++b)
    {
        const uint32_t word = s.step(nb[b]);
        if(store)
            store[b] = word;
    }
    return s.finish(W);
}
// The integer fill (vt = -1) in its short form: E = kf = K, so S' = s2 - K floor((s2 - 1) / K) for
// every request (s2 <= K: unchanged); every cut worker costs K. Same results as Scan<T>(K, -1, c).
template <class T>
__host__ __device__ inline ScanOut
scan_int_fast(int32_t K, int32_t c, int32_t B, const T* nb, int32_t W, uint32_t* store)
{
    const T Kt = T(K), ct = T(c);
#ifdef __HIP_DEVICE_COMPILE__
    const T rk = sizeof(T) == 4 ? T(__fdiv_rn(1.f, float(K))) : T(__ddiv_rn(1.0, double(K)));
#else
    const T rk = T(1) / Kt;
#endif
    const T hb2 = -T(0.5) * rk; // (s2 - 1) rk + rk / 2 = s2 rk - rk / 2
    T S = -ct, w = 0, mc = 0, q = 0, anycut = 0;
    auto step = [&](T n) {
        const T x1    = S + ct;
        const bool nw = x1 >= Kt;
        mc            = nw && S > mc ? S : mc;
        const T x     = nw ? T(0) : x1;
        w += nw ? T(1) : T(0);
        const uint32_t word = (uint32_t(w) << kTBits) | uint32_t(n < Kt - x ? n : Kt - x);
        const T s2          = x + n;
        q                   = std::floor(std::fma(s2, rk, hb2));
        S                   = std::fma(-q, Kt, s2);
        w += q;
        anycut = q > anycut ? q : anycut;
        return word;
    };
    for(int32_t b = 0; b < B; ++b)
    {
        const uint32_t word = step(nb[b]);
        if(store)
            store[b] = word;
    }
    mc = S > mc ? S : mc;
    mc = anycut >= T(1) && Kt > mc ? Kt : mc;
    return {w >= T(W) ? W : int32_t(w), int32_t(mc), K};
}
template <class T>
__device__ inline ScanOut
scan_int_dev(int32_t K, int32_t c, int32_t B, const T* nb, int32_t W, uint32_t* store)
{
    const T Kt = T(K), ct = T(c);
    const T rk  = sizeof(T) == 4 ? T(__fdiv_rn(1.f, float(K))) : T(__ddiv_rn(1.0, double(K)));
    const T hb2 = -T(0.5) * rk;
    T S = -ct, w = 0, mc = 0, anycut = 0;
    T cur[8], nxt[8];
#pragma unroll
    for(int k = 0; k < 8; ++k)
        cur[k] = nb[k];
    for(int32_t b0 = 0; b0 < B; b0 += 8)
    {
#pragma unroll
        for(int k = 0; k < 8; ++k)
            nxt[k] = nb[b0 + 8 + k];
#pragma unroll
        for(int k = 0; k < 8; ++k)
        {
            if(b0 + k >= B)
                break;
            const T n     = cur[k];
            const T x1    = S + ct;
            const bool nw = x1 >= Kt;
            mc            = nw && S > mc ? S : mc;
            const T x     = nw ? T(0) : x1;
            w += nw ? T(1) : T(0);
            store[b0 + k] = (uint32_t(w) << kTBits) | uint32_t(n < Kt - x ? n : Kt - x);
            const T s2    = x + n;
            const T q     = std::floor(std::fma(s2, rk, hb2));
            S             = std::fma(-q, Kt, s2);
            w += q;
            anycut = q > anycut ? q : anycut;
        }
#pragma unroll
        for(int k = 0; k < 8; ++k)
            cur[k] = nxt[k];
    }
    mc = S > mc ? S : mc;
    mc = anycut >= T(1) && Kt > mc ? Kt : mc;
    return {w >= T(W) ? W : int32_t(w), int32_t(mc), K};
}
// Device form of scan_lane: pages from an LDS array padded to a multiple of 8, loaded 8 ahead;
// store must be non-null.
template <class T>
__device__ inline ScanOut
scan_dev(int32_t K, int32_t vt, int32_t c, int32_t B, const T* nb, int32_t W, uint32_t* store)
{
    Scan<T> s(K, vt, c);
    T cur[8], nxt[8];
#pragma unroll
    for(int k = 0; k < 8; ++k)
        cur[k] = nb[k];
    for(int32_t b0 = 0; b0 < B; b0 += 8)
    {
#pragma unroll
        for(int k = 0; k < 8; ++k)
            nxt[k] = nb[b0 + 8 + k];
#pragma unroll
        for(int k = 0; k < 8; ++k)
            if(b0 + k < B)
                store[b0 + k] = s.step(cur[k]);
#pragma unroll
        for(int k = 0; k < 8; ++k)
            cur[k] = nxt[k];
    }
    return s.finish(W);
}

// Bisection replay with 1 fp64 add per step (mid = fl(lo + hi) / 2: exponent - 1 on the bits;
// doubles > 0 compare as integers). Decisions: mid >= theta(K) feasible, mid < zone_lo(K)
// infeasible, else a zone member: member_ok[bits - zone_lo] (null: status 1 = met a member, the
// walk then continues as if infeasible and must be redone with member_ok). Status 2: fill(hi0)
// infeasible (the host keeps aiter's metadata).
struct Walk2
{
    uint64_t hi;
    int32_t status;
};
__host__ __device__ inline Walk2
walk2(uint64_t lo, uint64_t hi, uint64_t th, uint64_t zl, const int32_t* member_ok)
{
    bool amb      = false;
    auto feasible = [&](uint64_t m) -> bool {
        const bool f = m >= th, z = !f && m >= zl;
        amb |= z && !member_ok;
        return f || (z && member_ok && member_ok[m - zl]);
    };
    if(!feasible(hi))
        return {hi, amb ? 1 : 2};
    if(!member_ok)
    {
        // two levels per step: both possible second mids computed while the first decision is
        // pending
        auto half = [](uint64_t lo_, uint64_t hi_) {
            return dbits(dadd(dfrom(lo_), dfrom(hi_))) - (uint64_t(1) << 52);
        };
        for(int32_t it = 0; it < 24; ++it)
        {
            const uint64_t m1 = half(lo, hi);
            const uint64_t ma = half(lo, m1), mb = half(m1, hi);
            const bool f1 = m1 >= th;
            amb |= !f1 && m1 >= zl;
            const uint64_t lo1 = f1 ? lo : m1, hi1 = f1 ? m1 : hi, m2 = f1 ? ma : mb;
            const bool f2 = m2 >= th;
            amb |= !f2 && m2 >= zl;
            lo = f2 ? lo1 : m2;
            hi = f2 ? m2 : hi1;
        }
        return {hi, amb ? 1 : 0};
    }
    for(int32_t it = 0; it < 48; ++it)
    {
        const uint64_t m = dbits(dadd(dfrom(lo), dfrom(hi))) - (uint64_t(1) << 52);
        const bool f     = feasible(m);
        hi               = f ? m : hi;
        lo               = f ? lo : m;
    }
    return {hi, amb ? 1 : 0};
}

// aiter's serial generator: worker w owns global pages [w avg + min(w, rem), + avg + (w < rem))
// (P < 2^31: 32-bit)
struct Aiter
{
    int32_t avg, rem;
    __host__ __device__ int32_t start(int32_t w) const { return w * avg + (w < rem ? w : rem); }
    __host__ __device__ int32_t worker_of(int32_t p) const
    {
        const int32_t big = (avg + 1) * rem;
        return p < big ? p / (avg + 1) : rem + (p - big) / avg;
    }
};

// ------------------------------------------------------------------ device helpers
template <class T>
__device__ inline T warp_incl_sum(T v, int32_t lane)
{
    for(int o = 1; o < kWave; o <<= 1)
    {
        const T y = __shfl_up(v, o, kWave);
        if(lane >= o)
            v += y;
    }
    return v;
}
__device__ inline int32_t warp_max(int32_t v)
{
    for(int o = kWave / 2; o; o >>= 1)
    {
        const int32_t y = __shfl_xor(v, o, kWave);
        v               = v > y ? v : y;
    }
    return v;
}
// exclusive prefix sum of one value per thread; total of all; ws: kWaves slots of LDS
template <class T>
__device__ inline T block_excl_sum(T v, T* ws, T& total)
{
    const int32_t tid = threadIdx.x, lane = tid % kWave, wid = tid / kWave;
    const T inc = warp_incl_sum(v, lane);
    if(lane == kWave - 1)
        ws[wid] = inc;
    __syncthreads();
    T before = 0, all = 0;
    for(int i = 0; i < kWaves; ++i)
    {
        before += i < wid ? ws[i] : T(0);
        all += ws[i];
    }
    total = all;
    __syncthreads();
    return inc - v + before;
}
// first index in [lo, hi) with v[i] > x (v non-decreasing)
__device__ inline int32_t upper_bound(const int32_t* v, int32_t lo, int32_t hi, int32_t x)
{
    while(lo < hi)
    {
        const int32_t m = (lo + hi) >> 1;
        if(v[m] > x)
            hi = m;
        else
            lo = m + 1;
    }
    return lo;
}

constexpr int kStamps = 11;
// waves 0-1: integer fills (lane = candidate), 2-3: walks, 4-7: aiter's worst cost
constexpr int kWalkLane0 = 64;
struct Shared
{
    // request pages as float / double, zero padded (scan_dev reads 8 ahead)
    float fb[kMaxBatch + 16];
    double db[kMaxBatch + 16];
    int32_t blocks[kMaxBatch];
    int32_t ip[kMaxBatch + 1];  // page-64 indptr (host kv_indptr before remap)
    int32_t ip4[kMaxBatch + 1]; // by request index: kernel kv_indptr (chunks)
    int32_t pieces[kMaxBatch];
    int32_t rw0[kMaxBatch], rw1[kMaxBatch]; // first / last worker of every request
    int32_t item_base[kMaxBatch + 1];
    int32_t split_base[kMaxBatch + 1];
    int32_t group[kMaxBatch];
    int32_t mergers[kMaxBatch];
    int32_t wi[kMaxWorkers + 1]; // work_indptr
    int32_t widx[kMaxItems];     // worker of every item
    int32_t item_req[kMaxItems]; // request of every item
    int32_t pstart[kMaxItems], pend[kMaxItems];
    int32_t ws[kWaves];
    long long ws64[kWaves];
    uint32_t stamps[kStamps];
    int32_t feasible[kMaxCand];
    int32_t max_cost[kMaxCand];
    int32_t member_ok[2], member_vt[2], member_kf[2], member_mc[2];
    uint64_t zone_lo[kMaxCand], th[kMaxCand], th_half[kMaxCand];
    Walk2 walks[kMaxCand];
    int32_t status, kstar, kf, use_balanced, flags, store_rows, chosen_cand, state_row, max_blocks,
        max_items, amb;
    int32_t max_cost_aiter, max_cost_bal, n_members, bend;
    double lo0, hi0, final_hi;
    // Scheduled (kept) requests are numbered 0 .. kept - 1 in batch order; orig / slot map them
    // to / from the request index. The per-request arrays above are by scheduled index unless
    // noted.
    int32_t orig[kMaxBatch]; // request index of a scheduled request
    int32_t slot[kMaxBatch]; // by request index: its scheduled index, -1 if dropped
    int32_t ws_kept[kWaves];
    int32_t first_dropped;
};

inline size_t lds_bytes() { return ((sizeof(Shared) + 15) & ~size_t(15)) + kStateBytes; }

// piece j of request b: worker, [start, end) relative to the request (64-token pages)
struct Piece
{
    int32_t worker, start, end;
};
__device__ inline Piece piece_balanced(uint32_t st, int32_t n, int32_t kf, int32_t j)
{
    const int32_t w = int32_t(st >> kTBits), t = int32_t(st & ((1u << kTBits) - 1));
    if(j == 0)
        return {w, 0, t};
    const int32_t s = t + (j - 1) * kf;
    return {w + j, s, n < s + kf ? n : s + kf};
}
__device__ inline Piece piece_aiter(const Aiter& a, int32_t wf, int32_t ip0, int32_t ip1, int32_t j)
{
    const int32_t s = a.start(wf + j), e = a.start(wf + j + 1);
    return {wf + j, (s > ip0 ? s : ip0) - ip0, (e < ip1 ? e : ip1) - ip0};
}
__device__ inline uint32_t stamp() { return uint32_t(wall_clock64()); }
// No work for any worker (all threads call it): work_indptr all 0, records without items,
// info[0] = status, info[18 / 19] = dropped requests / first dropped request.
__device__ inline void
empty_schedule(const Args& a, int32_t Wp, int32_t status, int32_t dropped = 0, int32_t first = -1)
{
    const int32_t tid = threadIdx.x;
    if(Wp >= 1 && Wp <= kMaxWorkers)
    {
        for(int32_t w = tid; w <= Wp; w += kThreads)
            a.work_indptr[w] = 0;
        if(a.records)
            for(int32_t w = tid; w < Wp; w += kThreads)
            {
                int4* r = reinterpret_cast<int4*>(a.records + size_t(w) * kRecordDwords);
                for(int k = 0; k < 4; ++k)
                    r[k] = make_int4(0, 0, 0, 0);
            }
    }
    if(tid == 0)
    {
        for(int k = 1; k < 8; ++k)
            a.info[k] = 0;
        a.info[kInfoDropped]      = dropped;
        a.info[kInfoFirstDropped] = first;
        a.info[0]                 = status;
    }
}
// First 64-token chunk of a request the query rows can see (window_left < 0: 0).
__device__ inline int32_t window_first(int32_t len, int32_t q_len, int32_t window_left)
{
    return window_left < 0 ? 0 : max(0, len - q_len - window_left) / 64;
}

struct PlanSize
{
    int32_t items, splits, groups;
    bool balanced;
};
__device__ inline void write_schedule(const int32_t* lens, const Args& a, const Shared& sh,
                                      int32_t Wp, int32_t nreq, bool any_dropped, int32_t dropped,
                                      int32_t first_dropped, PlanSize plan, uint64_t t_start);

// Each worker has at most one piece of each request. For a short list,
// accumulate its item offsets directly instead of scanning the whole CTA
// and then looking up the request of each item.
__device__ inline bool small_plan(Shared& sh, uint32_t* states, const Aiter& ai, int32_t B,
                                  int32_t W, int32_t c, PlanSize& plan)
{
    const int32_t w    = threadIdx.x;
    const int32_t k_lo = ai.avg + (ai.rem != 0);
    bool balanced      = false;
    if(B > 1 && c > 0)
    {
        // W >= 32, B <= 4, c <= 16: K* - k_lo <= c + c*(B-1)/W + 1 < 32.
        // Each request has < 2^21 chunks, so K + max request + c < 2^22.
        if(w < kWave)
        {
            const int32_t k   = k_lo + w;
            const auto fill   = scan_int_fast<float>(k, c, B, sh.fb, W, states + w * B);
            const uint32_t ok = __ballot(fill.w < W);
            if(w == __ffs(ok) - 1)
            {
                sh.kstar        = k;
                sh.state_row    = w;
                sh.max_cost_bal = fill.max_cost;

                // Only the predecessor of theta(k) can round up for a fresh worker
                // but down for a shared one. Below it even the widest spacing
                // (below k) rounds down, so the infeasible k-1 bounds the fill.
                // At k <= c+1 no worker can take a second request.
                const uint64_t prev = theta_bits(double(k)) - 1;
                if(k > c + 1 && dadd(dfrom(prev), kEps) == double(k))
                {
                    // Replay with prev assumed feasible. Until the walk visits
                    // prev every decision is exact; if it visits and prev fails,
                    // the real walk must finish in the regular integer interval.
                    const double lo = ddiv(double(sh.ip[B]), double(W));
                    const double hi = dadd(dadd(lo, double(c * B)), 2.0);
                    if(walk2(dbits(lo), dbits(hi), prev, prev, nullptr).hi == prev)
                    {
                        sh.flags         = 1;
                        const int32_t vt = member_vt(double(k), dfrom(prev));
                        const auto alt = scan_lane<float>(k, vt, c, B, sh.fb, W, states + kWave * B);
                        if(alt.w < W)
                        {
                            sh.flags        = 3;
                            sh.state_row    = kWave;
                            sh.max_cost_bal = alt.max_cost;
                        }
                    }
                }
            }
        }
        const int32_t lo = ai.start(w), hi = ai.start(w + 1);
        int32_t cost = hi - lo;
        for(int32_t b = 1; b < B; ++b)
            cost += lo < sh.ip[b] && sh.ip[b] < hi ? c : 0;
        __syncthreads();
        if(!sh.kstar)
            return false;
        balanced = __syncthreads_or(w < W && cost > sh.max_cost_bal);
    }
    if(w == 0)
    {
        // With one request the serial split already attains ceil(P / W).
        if(B == 1 && c > 0)
            sh.kstar = k_lo;
        sh.stamps[1] = sh.stamps[2] = stamp();
    }
    const int32_t k    = balanced ? sh.kstar : k_lo;
    const uint32_t* st = balanced ? states + sh.state_row * B : nullptr;
    int32_t items = 0, splits = 0, groups = 0;
    int32_t wi = 0, owned = 0, last_worker = -1;
    for(int32_t b = 0; b < B; ++b)
    {
        const uint32_t s = balanced ? st[b] : 0;
        int32_t w0 = 0, np = min(sh.blocks[b], W);
        if(balanced)
        {
            w0 = int32_t(s >> kTBits);
            const int32_t left = sh.blocks[b] - int32_t(s & ((1u << kTBits) - 1));
            np = 1 + (left + k - 1) / k;
        }
        else if(B > 1)
        {
            w0 = ai.worker_of(sh.ip[b]);
            np = ai.worker_of(sh.ip[b + 1] - 1) - w0 + 1;
        }
        const int32_t j = w - w0;
        wi += min(max(j, 0), np);
        if(j >= 0 && j < np)
        {
            const auto p = balanced ? piece_balanced(s, sh.blocks[b], k, j)
                                    : piece_aiter(ai, w0, sh.ip[b], sh.ip[b + 1], j);
            sh.item_req[items + j] = b;
            sh.pstart[items + j]   = p.start;
            sh.pend[items + j]     = p.end;
            ++owned;
        }
        if(w == 0)
        {
            sh.item_base[b]  = items;
            sh.pieces[b]     = np;
            sh.group[b]      = np == 1 ? -1 : groups;
            sh.split_base[b] = splits;
            // Only a worker's final piece can merge. The next request
            // displaces the previous merger if it shares that worker.
            if(b && w0 == last_worker)
                --sh.mergers[b - 1];
            sh.mergers[b] = np;
            last_worker   = w0 + np - 1;
        }
        items += np;
        splits += np > 1 ? np : 0;
        groups += np > 1;
    }
    sh.wi[w] = wi;
    if(w == 0)
    {
        sh.wi[kThreads] = items;
        sh.stamps[3] = sh.stamps[4] = stamp();
    }
    owned = warp_max(owned);
    if(w % kWave == 0)
        atomicMax(&sh.max_items, owned);
    __syncthreads();
    if(w == 0)
        sh.stamps[5] = stamp();
    plan = {items, splits, groups, balanced};
    return true;
}

template <bool SmallBatch>
__global__ void __launch_bounds__(kThreads) meta_kernel(const int32_t* __restrict__ lens, Args a)
{
    extern __shared__ __align__(16) uint8_t lds_raw[];
    Shared& sh       = *reinterpret_cast<Shared*>(lds_raw);
    uint32_t* states = reinterpret_cast<uint32_t*>(lds_raw + ((sizeof(Shared) + 15) & ~size_t(15)));
    const int32_t tid = threadIdx.x, lane = tid % kWave, wid = tid / kWave;
    const uint64_t t_start = tid == 0 ? wall_clock64() : 0;

    // ---- 0. arguments, lengths, page-64 indptr, the kernel's kv_indptr
    int32_t B = a.batch;
    if(a.batch_dev)
        B = *a.batch_dev < B ? *a.batch_dev : B;
    const int32_t pad = a.pad > 1 ? a.pad : 1;
    const int32_t W = a.workers, Wp = (a.workers + pad - 1) / pad * pad, q_len = a.q_len,
                  C4 = a.chunks;
    const double cd  = a.item_pages;
    const int32_t c  = cd > 0 ? int32_t(cd) : 0;
    // CUDA-graph padding: the first request whose length is <= 0 ends the batch. The same pass
    // finds the first request to drop (see below; it counts only if it is before the batch end).
    if(tid == 0)
        sh.bend = B, sh.first_dropped = kMaxBatch;
    __syncthreads();
    for(int k = 0; k < 4; ++k)
    {
        const int32_t b = 4 * tid + k;
        if(b < B && b < kMaxBatch)
        {
            const int32_t len = lens[b];
            if(len <= 0)
                atomicMin(&sh.bend, b);
            // (ceil(whole / C4) > row_stride <=> whole > C4 row_stride: no division)
            else if(len < q_len ||
                    (a.row_stride > 0 && ((int64_t(len) + 63) >> 6) > int64_t(C4) * a.row_stride))
                atomicMin(&sh.first_dropped, b);
        }
    }
    __syncthreads();
    B = sh.bend;
    if(B < 0 || B > kMaxBatch || q_len < 1 || q_len > 16 || q_len * a.gqa > 128 || W < 1 ||
       Wp > kMaxWorkers || (C4 != 1 && C4 != 4) || a.row_stride < 0 || a.window_left < -1 ||
       !(cd <= 0 || (cd == double(c) && c < (1 << 20))))
    {
        empty_schedule(a, Wp, kBadArgs);
        return;
    }
    if(B == 0)
    {
        empty_schedule(a, Wp, kOk);
        return;
    }
    // Requests the kernels cannot run are dropped (no pages, not scheduled); their table space
    // (n4) still counts in the flattened kv_indptr. Without drops (the common case) the scheduled
    // index is the request index; otherwise the kept requests are compacted below.
    const bool any_dropped = sh.first_dropped < B;
    int32_t n[4], n4[4], keep[4], bad = 0, ln = 0, ln4 = 0, lk = 0, mxn = 0;
    for(int k = 0; k < 4; ++k)
    {
        const int32_t b = 4 * tid + k;
        n[k] = n4[k] = keep[k] = 0;
        if(b < B)
        {
            const int32_t len = lens[b];
            bad |= len > (1 << 30);
            const int32_t whole = (len + 63) / 64;
            n4[k]               = (whole + C4 - 1) / C4 * C4;
            // a length in [1, q_len) (padding must be 0) or, in block-table mode, more pages than
            // the request's table row
            keep[k] =
                len >= q_len && !(a.row_stride > 0 && int64_t(n4[k]) > int64_t(C4) * a.row_stride);
            if(keep[k])
                n[k] = whole - window_first(len, q_len, a.window_left);
            bad |= n[k] >= (1 << kTBits);
            if(!any_dropped)
                sh.blocks[b] = n[k];
        }
        if(!any_dropped)
        {
            sh.fb[b] = float(n[k]);
            sh.db[b] = double(n[k]);
        }
        ln += n[k];
        ln4 += n4[k];
        lk += keep[k];
        mxn = max(mxn, n[k]);
    }
    // At most four valid lengths are already in thread 0. Avoid a 256-thread
    // prefix sum in the common case. Drops still use the general compaction.
    if(SmallBatch && B <= kSmallBatch && !any_dropped && Wp <= kThreads && W >= kWave && c <= 16 &&
       B + W - 1 <= a.cap_items)
    {
        if(tid == 0)
        {
            int32_t e = 0, e4 = 0;
            for(int32_t b = 0; b < B; ++b)
            {
                sh.ip[b]  = e;
                sh.ip4[b] = a.row_stride ? C4 * b * a.row_stride : e4;
                e += n[b];
                e4 += n4[b];
            }
            sh.ip[B]  = e;
            sh.ip4[B] = a.row_stride ? C4 * B * a.row_stride : e4;
            sh.status = bad ? kBadArgs : kOk;
            sh.kstar = sh.flags = sh.max_items = 0;
            sh.stamps[0] = stamp();
        }
        __syncthreads();
        if(sh.status != kOk)
        {
            empty_schedule(a, Wp, sh.status);
            return;
        }
        const int32_t P = sh.ip[B];
        const Aiter ai{P / W, P % W};
        PlanSize plan;
        if(small_plan(sh, states, ai, B, W, c, plan))
        {
            write_schedule(lens, a, sh, Wp, B, false, 0, -1, plan, t_start);
            return;
        }
    }
    if(tid < 16)
        sh.fb[kMaxBatch + tid] = 0, sh.db[kMaxBatch + tid] = 0;
    if(tid == 0)
        sh.status = kOk;
    mxn = warp_max(mxn);
    if(lane == 0)
        sh.ws[wid] = mxn;
    long long tot = 0;
    const long long ex =
        block_excl_sum<long long>((long long)ln | ((long long)ln4 << 32), sh.ws64, tot);
    int32_t kept = B;
    if(!any_dropped)
    {
        int32_t e = int32_t(ex & 0xffffffff), e4 = int32_t(ex >> 32);
        for(int k = 0; k < 4; ++k)
        {
            const int32_t b = 4 * tid + k;
            if(b < B)
            {
                sh.ip[b]  = e;
                sh.ip4[b] = a.row_stride ? C4 * b * a.row_stride : e4;
            }
            e += n[k];
            e4 += n4[k];
        }
    }
    else
    {
        // compaction (rare): scheduled index s of each kept request (the condition is uniform)
        const int32_t ek = block_excl_sum<int32_t>(lk, sh.ws_kept, kept);
        int32_t e = int32_t(ex & 0xffffffff), e4 = int32_t(ex >> 32), s = ek;
        for(int k = 0; k < 4; ++k)
        {
            const int32_t b = 4 * tid + k;
            if(b < B)
            {
                sh.ip4[b]  = a.row_stride ? C4 * b * a.row_stride : e4;
                sh.slot[b] = keep[k] ? s : -1;
                if(keep[k])
                {
                    sh.orig[s]   = b;
                    sh.ip[s]     = e;
                    sh.blocks[s] = n[k];
                    sh.fb[s]     = float(n[k]);
                    sh.db[s]     = double(n[k]);
                }
            }
            e += n[k];
            e4 += n4[k];
            s += keep[k];
        }
        // zero padding past the kept requests (disjoint from the slots written above)
        for(int k = 0; k < 4; ++k)
        {
            const int32_t s0 = 4 * tid + k;
            if(s0 >= kept)
                sh.fb[s0] = 0, sh.db[s0] = 0;
        }
    }
    // from here on B counts the scheduled requests (indices 0 .. B - 1, sh.orig: request index)
    const int32_t nreq = B, dropped = B - kept;
    B                  = kept;
    const int32_t P    = int32_t(tot & 0xffffffff);
    int32_t max_blocks = 0;
    for(int i = 0; i < kWaves; ++i)
        max_blocks = max(max_blocks, sh.ws[i]);
    if(tid == 0)
    {
        sh.ip[B]        = P;
        sh.ip4[nreq]    = a.row_stride ? C4 * nreq * a.row_stride : int32_t(tot >> 32);
        sh.kstar        = 0;
        sh.flags        = 0;
        sh.use_balanced = 0;
        sh.max_cost_bal = 0;
    }
    if(bad)
        atomicOr(&sh.status, kBadArgs);
    const Aiter ai{P / W, P % W};
    // candidate caps: K* in [ceil(P / W), floor((P - 1 + c (B - 1)) / W + c) + 1]
    const int32_t k_lo   = max(1, P / W + (P % W ? 1 : 0));
    const int32_t k_hi   = int32_t((int64_t(P) - 1 + int64_t(c) * (B - 1)) / W + c + 1);
    const int32_t n_cand = k_hi - k_lo + 1;
    const bool wide      = int64_t(k_hi) + max_blocks + c >= (int64_t(1) << 22);
    __syncthreads();
    const int32_t first_dropped = dropped ? sh.first_dropped : -1;
    if(sh.status != kOk || B == 0)
    {
        empty_schedule(a, Wp, sh.status != kOk ? sh.status : kDropped, dropped, first_dropped);
        return;
    }
    if(tid == 0)
        sh.stamps[0] = stamp();

    // ---- 1. integer fills (lane = candidate cap), bisection walks, aiter's worst worker cost, all
    // concurrently
    if(wid >= 4)
    {
        // aiter: worker w's cost = its pages + c x (request starts strictly inside it)
        int32_t m = 0;
        for(int32_t w = tid - 4 * kWave; w < W; w += kThreads - 4 * kWave)
        {
            const int32_t s = ai.start(w), e = ai.start(w + 1);
            if(e <= s)
                continue;
            const int32_t inner = upper_bound(sh.ip, 0, B, e - 1) - upper_bound(sh.ip, 0, B, s);
            m                   = max(m, e - s + c * inner);
        }
        m = warp_max(m);
        if(lane == 0)
            sh.ws[wid] = m;
    }
    if(c > 0)
    {
        for(int32_t base = 0; base < n_cand; base += kMaxCand)
        {
            const int32_t nc    = min(kMaxCand, n_cand - base);
            const bool store_ok = uint64_t(nc + 1) * B * 4 <= kStateBytes;
            if(tid < kMaxCand)
            {
                if(tid < nc)
                {
                    uint32_t* st = states + (store_ok ? size_t(tid) * B : 0);
                    const ScanOut r =
                        !wide ? scan_int_dev<float>(k_lo + base + tid, c, B, sh.fb, W, st)
                              : scan_int_dev<double>(k_lo + base + tid, c, B, sh.db, W, st);
                    sh.feasible[tid] = r.w < W;
                    sh.max_cost[tid] = r.max_cost;
                }
            }
            else if(tid < 2 * kMaxCand)
            {
                const int32_t i = tid - kWalkLane0;
                // exactly the host's: lo = pages / workers, hi = lo + item_pages * batch + 2
                const double lo0 = ddiv(double(P), double(W));
                const double hi0 = dadd(dadd(lo0, dmul(cd, double(B))), 2.0);
                if(i == 0)
                    sh.lo0 = lo0, sh.hi0 = hi0;
                if(i < nc)
                {
                    const double Kd   = double(k_lo + base + i);
                    const uint64_t th = theta_bits(Kd), zl = zone_lo_bits(Kd);
                    sh.th[i]      = th;
                    sh.zone_lo[i] = zl;
                    sh.th_half[i] = theta_bits(dadd(Kd, 0.5));
                    sh.walks[i]   = walk2(dbits(lo0), dbits(hi0), th, zl, nullptr);
                }
            }
            __syncthreads();
            if(tid == 0)
            {
                for(int32_t i = 0; i < nc; ++i)
                    if(sh.feasible[i])
                    {
                        sh.kstar       = k_lo + base + i;
                        sh.chosen_cand = i;
                        sh.store_rows  = store_ok;
                        break;
                    }
            }
            __syncthreads();
            if(sh.kstar)
                break;
        }
        if(tid == 0 && !sh.kstar)
            sh.status = kNoCap;
    }
    if(tid == 0)
    {
        int32_t m = 0;
        for(int i = 4; i < kWaves; ++i)
            m = max(m, sh.ws[i]);
        sh.max_cost_aiter = m;
        sh.amb            = 0;
        if(c > 0 && sh.kstar && sh.walks[sh.chosen_cand].status == 1)
        {
            // the walk met a zone member of K*: its members' exact fills (lanes 0-1 below), then
            // the walk again
            const int32_t i = sh.chosen_cand;
            sh.amb          = 1;
            sh.flags |= 1;
            sh.n_members = 0;
            for(int s = 0; s < 2; ++s)
            {
                const uint64_t mb = sh.zone_lo[i] + uint64_t(s);
                if(mb < sh.th[i] && mb >= dbits(sh.lo0))
                {
                    sh.member_vt[s] = member_vt(double(sh.kstar), dfrom(mb));
                    sh.n_members    = s + 1;
                }
                else
                {
                    sh.member_vt[s] = -2;
                }
            }
        }
    }
    __syncthreads();
    if(sh.status != kOk)
    {
        empty_schedule(a, Wp, sh.status);
        return;
    }
    if(tid == 0)
        sh.stamps[1] = stamp();
    if(sh.amb)
    {
        // rare: member fills (one lane each) into the spare state row
        if(tid < 2)
        {
            const int32_t vt = sh.member_vt[tid];
            int32_t ok = 0, kf = 0, mc = 0;
            if(vt >= -1)
            {
                const ScanOut r = !wide ? scan_lane<float>(sh.kstar, vt, c, B, sh.fb, W, nullptr)
                                        : scan_lane<double>(sh.kstar, vt, c, B, sh.db, W, nullptr);
                ok = r.w < W, kf = r.kf, mc = r.max_cost;
            }
            sh.member_ok[tid] = ok;
            sh.member_kf[tid] = kf;
            sh.member_mc[tid] = mc;
        }
        __syncthreads();
        if(tid == 0)
        {
            const int32_t i = sh.chosen_cand;
            sh.walks[i] =
                walk2(dbits(sh.lo0), dbits(sh.hi0), sh.th[i], sh.zone_lo[i], sh.member_ok);
        }
        __syncthreads();
    }

    // ---- 2. final cap -> the fill whose states are used; generator (balanced iff its worst cost
    // is lower than aiter's)
    if(tid == 0)
    {
        int32_t use      = 0,
                rerun_vt = -3; // -3: none, -1: integer fill of K*, >= 0 member, -4: fp64 fill
        if(c > 0)
        {
            const int32_t i = sh.chosen_cand;
            const Walk2 r   = sh.walks[i];
            sh.state_row    = sh.store_rows ? i : 0;
            if(r.status == 0)
            {
                use         = 1;
                sh.final_hi = dfrom(r.hi);
                if(r.hi >= sh.th[i] && r.hi < sh.th_half[i])
                {
                    sh.kf           = sh.kstar; // regular: all floors K* - S
                    sh.max_cost_bal = sh.max_cost[i];
                    if(!sh.store_rows)
                        rerun_vt = -1, sh.flags |= 4;
                }
                else if(r.hi < sh.th[i] && r.hi >= sh.zone_lo[i])
                {
                    const int32_t s = int32_t(r.hi - sh.zone_lo[i]);
                    sh.kf           = sh.member_kf[s];
                    sh.max_cost_bal = sh.member_mc[s];
                    rerun_vt        = sh.member_vt[s];
                    sh.flags |= 2;
                }
                else
                {
                    rerun_vt = -4;
                    sh.flags |= 8;
                }
            }
        }
        if(rerun_vt != -3)
        {
            // the chosen fill again, storing its states (one lane, rare)
            sh.state_row = 0;
            if(rerun_vt == -4)
            {
                int32_t kf = 0;
                scan_exact(sh.final_hi, c, B, sh.blocks, W, states, &kf);
                sh.kf = kf;
                // worst cost from the states (first worker of each request, full middle workers,
                // the last one)
                int32_t mx = 0, cw = -1, cost = 0;
                for(int32_t b = 0; b < B; ++b)
                {
                    const int32_t w0 = int32_t(states[b] >> kTBits),
                                  t = int32_t(states[b] & ((1u << kTBits) - 1)), nb = sh.blocks[b];
                    cost = w0 == cw ? cost + c + t : t;
                    cw   = w0;
                    if(t < nb)
                    {
                        mx              = max(mx, cost);
                        const int32_t q = (nb - t + kf - 1) / kf;
                        if(q >= 2)
                            mx = max(mx, kf);
                        cost = nb - t - (q - 1) * kf;
                        cw   = w0 + q;
                    }
                    mx = max(mx, cost);
                }
                sh.max_cost_bal = mx;
            }
            else if(!wide)
            {
                scan_lane<float>(sh.kstar, rerun_vt, c, B, sh.fb, W, states);
            }
            else
            {
                scan_lane<double>(sh.kstar, rerun_vt, c, B, sh.db, W, states);
            }
        }
        sh.use_balanced = use && sh.max_cost_bal < sh.max_cost_aiter;
        sh.stamps[2]    = stamp();
    }
    __syncthreads();
    const bool bal     = sh.use_balanced != 0;
    const uint32_t* st = states + size_t(sh.state_row) * B;
    const int32_t kf   = sh.kf;

    // ---- 3. pieces per request (+ first / last worker), item / split / group bases
    int32_t np[4];
    int32_t loc = 0;
    for(int k = 0; k < 4; ++k)
    {
        const int32_t b = 4 * tid + k;
        np[k]           = 0;
        if(b < B)
        {
            int32_t w0, w1;
            if(bal)
            {
                const uint32_t s = st[b];
                const int32_t t = int32_t(s & ((1u << kTBits) - 1)), nb = sh.blocks[b];
                w0    = int32_t(s >> kTBits);
                np[k] = t == nb ? 1 : 1 + (nb - t + kf - 1) / kf;
            }
            else
            {
                w0    = ai.worker_of(sh.ip[b]);
                np[k] = ai.worker_of(sh.ip[b + 1] - 1) - w0 + 1;
            }
            w1           = w0 + np[k] - 1;
            sh.rw0[b]    = w0;
            sh.rw1[b]    = w1;
            sh.pieces[b] = np[k];
        }
        loc += np[k] | ((np[k] > 1 ? np[k] : 0) << 11) | ((np[k] > 1 ? 1 : 0) << 22);
    }
    // items <= B + W - 1 <= 2047, splits <= items, groups <= splits / 2 <= 1023: no field carries
    // into the next
    int32_t tot3        = 0;
    int32_t e3          = block_excl_sum<int32_t>(loc, sh.ws, tot3);
    const int32_t items = tot3 & 0x7ff, splits = (tot3 >> 11) & 0x7ff,
                  groups = int32_t(uint32_t(tot3) >> 22);
    if(items > a.cap_items || items >= 2048)
    {
        empty_schedule(a, Wp, kCapacity);
        return;
    }
    for(int k = 0; k < 4; ++k)
    {
        const int32_t b = 4 * tid + k;
        if(b < B)
        {
            sh.item_base[b]  = e3 & 0x7ff;
            sh.split_base[b] = (e3 >> 11) & 0x7ff;
            sh.group[b]      = np[k] > 1 ? int32_t(uint32_t(e3) >> 22) : -1;
            // mergers: split pieces that are their worker's last item = all but the last piece
            // (each ends a worker), and the last one when the next request starts on another worker
            sh.mergers[b] =
                np[k] > 1 ? np[k] - 1 + (b + 1 == B || sh.rw0[b + 1] != sh.rw1[b] ? 1 : 0) : 0;
        }
        e3 += np[k] | ((np[k] > 1 ? np[k] : 0) << 11) | ((np[k] > 1 ? 1 : 0) << 22);
    }
    if(tid == 0)
        sh.item_base[B] = items, sh.max_items = 0, sh.stamps[3] = stamp();
    __syncthreads();
    // Every item: its request, piece, worker. For small batches probe three
    // boundaries in parallel per level. item_base[B] == items is a sentinel.
    for(int32_t i = tid; i < items; i += kThreads)
    {
        int32_t b = 0;
        if(B <= 64)
        {
#pragma unroll
            for(int step = 16; step > 0; step /= 4)
            {
                if(B <= step)
                    continue;
                const int a1 = sh.item_base[min(b + step, B)];
                const int a2 = sh.item_base[min(b + 2 * step, B)];
                const int a3 = sh.item_base[min(b + 3 * step, B)];
                b += step * ((a1 <= i) + (a2 <= i) + (a3 <= i));
            }
        }
        else
            b = upper_bound(sh.item_base, 0, B, i) - 1;
        const int32_t j = i - sh.item_base[b];
        const Piece p  = bal ? piece_balanced(st[b], sh.blocks[b], kf, j)
                             : piece_aiter(ai, sh.rw0[b], sh.ip[b], sh.ip[b + 1], j);
        sh.item_req[i] = b;
        sh.widx[i]     = p.worker;
        sh.pstart[i]   = p.start;
        sh.pend[i]     = p.end;
    }
    __syncthreads();
    if(tid == 0)
        sh.stamps[4] = stamp();
    // work_indptr: a first item of worker w sets wi[w'] = i for w' in (previous item's worker, w];
    // past the last item: items
    for(int32_t i = tid; i < items; i += kThreads)
    {
        const int32_t w = sh.widx[i], wprev = i ? sh.widx[i - 1] : -1;
        for(int32_t x = wprev + 1; x <= w; ++x)
            sh.wi[x] = i;
    }
    {
        const int32_t wl = items ? sh.widx[items - 1] : -1;
        for(int32_t x = wl + 1 + tid; x <= Wp; x += kThreads)
            sh.wi[x] = items;
    }
    __syncthreads();
    {
        int32_t m = 0;
        for(int32_t w = tid; w < Wp; w += kThreads)
            m = max(m, sh.wi[w + 1] - sh.wi[w]);
        m = warp_max(m);
        if(lane == 0)
            atomicMax(&sh.max_items, m);
    }
    if(tid == 0)
        sh.stamps[5] = stamp();
    __syncthreads();

    write_schedule(lens, a, sh, Wp, nreq, any_dropped, dropped, first_dropped,
                   {items, splits, groups, bal}, t_start);
}

__device__ inline void write_schedule(const int32_t* lens, const Args& a, const Shared& sh,
                                      int32_t Wp, int32_t nreq, bool any_dropped, int32_t dropped,
                                      int32_t first_dropped, PlanSize plan, uint64_t t_start)
{
    const int32_t tid = threadIdx.x, q_len = a.q_len;
    const auto [items, splits, groups, bal] = plan;
    // ---- 4. global stores only (no barrier after them); b: scheduled index, r: request index
    // (sh.orig[b] when requests were dropped, else b)
    const int32_t gqa_range = a.gqa << 16;
    for(int32_t i = tid; i < items; i += kThreads)
    {
        const int32_t b = sh.item_req[i], j = i - sh.item_base[b];
        const int32_t r   = any_dropped ? sh.orig[b] : b;
        const int32_t kv0 = sh.ip4[r] + window_first(lens[r], q_len, a.window_left);
        int4* out         = reinterpret_cast<int4*>(a.work_info + size_t(i) * 8);
        out[0]            = make_int4(r,
                           sh.pieces[b] > 1 ? (sh.split_base[b] + j) * q_len : -1,
                           r * q_len,
                           r * q_len + q_len);
        out[1]            = make_int4(kv0 + sh.pstart[i], kv0 + sh.pend[i], 0, gqa_range);
    }
    for(int32_t w = tid; w <= Wp; w += kThreads)
        a.work_indptr[w] = sh.wi[w];
    if(a.records)
        for(int32_t w = tid; w < Wp; w += kThreads)
        {
            int4* r         = reinterpret_cast<int4*>(a.records + size_t(w) * kRecordDwords);
            const int32_t i = sh.wi[w], i1 = sh.wi[w + 1];
            if(i1 <= i)
            {
                r[0] = make_int4(0, 0, 0, 0);
                r[1] = make_int4(0, 0, 0, 0);
                r[2] = make_int4(i, i1, 0, 0);
            }
            else
            {
                const int32_t b = sh.item_req[i], j = i - sh.item_base[b];
                const int32_t rq  = any_dropped ? sh.orig[b] : b;
                const int32_t len = lens[rq];
                const int32_t kv0 = sh.ip4[rq] + window_first(len, q_len, a.window_left);
                r[0]              = make_int4(rq,
                                 sh.pieces[b] > 1 ? (sh.split_base[b] + j) * q_len : -1,
                                 rq * q_len,
                                 rq * q_len + q_len);
                r[1]              = make_int4(kv0 + sh.pstart[i], kv0 + sh.pend[i], 0, gqa_range);
                r[2]              = make_int4(i, i1, sh.ip4[rq], len);
            }
            r[3] = make_int4(0, 0, 0, 0);
        }
    // request table by request index (dropped requests: no group, like padding requests)
    for(int32_t r = tid; r < nreq; r += kThreads)
    {
        const int32_t b = any_dropped ? sh.slot[r] : r;
        const int32_t g = b >= 0 ? sh.group[b] : -1;
        int4 rt         = make_int4(-1, 0, 0, 0);
        if(g >= 0)
        {
            reinterpret_cast<int2*>(a.reduce_final_map)[g] =
                make_int2(r * q_len, r * q_len + q_len);
            a.reduce_indptr[g + 1] = sh.split_base[b] + sh.pieces[b];
            rt                     = make_int4(g, sh.pieces[b], sh.split_base[b], sh.mergers[b]);
        }
        reinterpret_cast<int4*>(a.request_table)[r] = rt;
    }
    for(int32_t g = groups + tid; g < nreq; g += kThreads)
        a.reduce_indptr[g + 1] = splits;
    if(tid == 0)
        a.reduce_indptr[0] = 0;
    for(int32_t k = tid; k < splits; k += kThreads)
        a.reduce_partial_map[k] = k * q_len;
    for(int32_t r = tid; r <= nreq; r += kThreads)
        a.kv_indptr[r] = sh.ip4[r];
    if(tid == 0)
    {
        a.info[1]            = splits * q_len;
        a.info[2]            = items;
        a.info[3]            = groups;
        a.info[4]            = sh.max_items;
        a.info[5]            = bal;
        a.info[6]            = sh.kstar;
        a.info[7]            = sh.flags;
        const uint64_t t_end = wall_clock64();
        a.info[8]            = int32_t(t_start);
        a.info[9]            = int32_t(t_start >> 32);
        a.info[10]           = int32_t(t_end);
        a.info[11]           = int32_t(t_end >> 32);
        for(int k = 0; k < 6; ++k)
            a.info[12 + k] = int32_t(sh.stamps[k]);
        a.info[kInfoDropped]      = dropped;
        a.info[kInfoFirstDropped] = first_dropped;
        a.info[0]                 = dropped ? kDropped : kOk;
    }
}
} // namespace pa_decode_bf16_ps_meta
