// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// Sparse attention with one K/V head (MQA) over a paged BF16 cache on gfx950:
//   out[t, h] = sum_e softmax_e(scale * q[t, h] . k[e]) v[e]
// e runs over the 2,048 entries of token t's selection, h over 16 or 32 query heads of 256 dims.
//
// One workgroup of one wave does one token. v_mfma_f32_16x16x32_bf16 adds sum_k A[i][k] B[k][j] to
// C[i][j]. In an operand, lane c + 16 g holds row or column c and items 8 g .. 8 g + 7 of k. In the
// result, it holds column c and rows 4 g .. 4 g + 3. A step takes 32 entries e = 16 i + r and all
// heads h = 16 u + c, u < kU:
//  - scores: A = 32 dims of 16 keys, B = 32 dims of 16 queries. A lane gets entries
//    16 i + 4 g .. 16 i + 4 g + 3 of heads 16 u + c;
//  - values: the weights of these scores are B as they are. The lane's eight entries are its eight
//    items of k. A = the values of the same entries. Product (p, d) makes dims 128 p + 8 c + d.
// Thus scores, weights and sums do not change lanes. Only keys and slot numbers go through LDS.
//
// A load reads 256 consecutive bytes from each of four cache rows: 1 KiB then costs a CU about 17
// cycles. It costs 65 when each lane reads a row of its own. LDS holds the keys in blocks of 1 KiB,
// one for each load: block 2 r + b has bytes 256 b .. 256 b + 255 of keys 4 g + r, g < 4. For odd g
// the 64-byte pieces of a pair change places. This spreads the reads of an operand over all banks.
//
// A weight is 2^(scale * score - ref), at most 1. ref is 64 above the best score of the first step.
// If that is too low or too high, the token runs again with a ref from its best score.

#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "qsa_sparse_paged_mqa.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace aiter {
namespace {

constexpr int kDim       = 256;  // of a head
constexpr int kWidth     = 2048; // entries of a token
constexpr int kStep      = 32;   // entries of a step
constexpr int kHeadBytes = kDim * 2;
// As the bits of a float, a slot number below this is too small to change a score.
constexpr int64_t kMaxSlots = int64_t{1} << 29;

// Strides are in bytes.
struct Params
{
    const uint8_t* q;             // bf16 [tokens, 16 kU, 256]
    const uint8_t* k;             // bf16 [slots, 256]
    const uint8_t* v;             // bf16 [slots, 256]
    const uint8_t* indices;       // int32 [tokens, 2048]
    const uint8_t* block_table;   // int32 [requests, pages of a request]
    const void* token_to_request; // int32 or int64 [tokens]
    uint8_t* out;                 // bf16 [tokens, 16 kU, 256]
    int64_t q_stride;
    int64_t indices_stride;
    int64_t table_stride;
    int64_t requests;
    uint32_t k_stride;
    uint32_t v_stride;
    uint32_t positions; // in the pages of a request
    uint32_t pages;     // of the cache
    uint32_t page_bits; // log2 of the page size
    bool wide_requests; // token_to_request is int64
    float scale_log2;
};

#if defined(__gfx950__)
typedef uint32_t uintx4 __attribute__((ext_vector_type(4)));
typedef float floatx2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef const __attribute__((address_space(1))) uint8_t global_bytes;
typedef const __attribute__((address_space(1))) uintx4 global_uintx4;
typedef __attribute__((address_space(3))) uint8_t lds_bytes;
typedef __attribute__((address_space(3))) uintx4 lds_uintx4;

constexpr int kKeyBytes  = 16 * kHeadBytes;          // 16 keys in LDS
constexpr int kSlotBytes = (kWidth + 2 * kStep) * 4; // two steps of unused entries at the end
constexpr uint32_t kNone = ~0u;                      // slot of an unused entry

// A wait for a load into LDS covers the array that is read, so each array has its own variable.
struct Lds
{
    lds_uintx4* slots;  // of all entries, then kNone
    lds_bytes* keys[2]; // of the next step [i]
};

template <int kU>
struct Lane
{
    global_bytes* keys;   // of slot 0: dims 8 c .., for odd g with the pieces of a pair swapped
    global_bytes* values; // of slot 0: dims 8 c ..
    uint32_t k_stride;
    uint32_t v_stride;
    uint32_t part[2]; // LDS offset of dims 8 g .. of the lane's key, in even and odd 64-byte pieces
    bf16x8 q[kU][8];
    float scale;
    uint32_t id;
};

template <int kU>
struct State
{
    floatx4 sum[2][8][kU]; // [p][d][u]
    floatx4 score[2][kU];  // of this step [i][u]; NaN for an unused entry
    uintx4 value[2][8];    // of this step [p][4 i + r]
    uintx4 now[2];         // slots of this step [i]
    uintx4 next[2];        // of the next step, whose keys are in LDS
    uintx4 after[2];       // of the step after that
    floatx2 total[kU];     // sum of the lane's weights
    float top[kU];         // best score of the lane
    float ref[kU];
};

__device__ __forceinline__ uintx4 load_x4(global_bytes* from)
{
    return *reinterpret_cast<global_uintx4*>(from);
}

// An unused entry reads slot 0.
__device__ __forceinline__ global_bytes*
cache_row(global_bytes* base, uint32_t slot, uint32_t stride)
{
    return base + static_cast<uint64_t>(max(static_cast<int>(slot), 0)) * stride;
}

__device__ __forceinline__ floatx4 mfma(bf16x8 a, bf16x8 b, floatx4 c)
{
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0);
}

// Keeps the loads before it ahead of the loads after it. A read of LDS waits until no more than a
// number of newer loads are open. If the compiler mixes the groups, the wait is too long.
__device__ __forceinline__ void keep_order() { __builtin_amdgcn_sched_barrier(0); }

// Maximum or sum over the four lanes that share a head.
template <bool kMax>
__device__ __forceinline__ float over_groups(float x, uint32_t lane)
{
#pragma unroll
    for(uint32_t apart = 32; apart >= 16; apart /= 2)
    {
        const float y =
            __uint_as_float(__builtin_amdgcn_ds_bpermute((lane ^ apart) * 4, __float_as_uint(x)));
        x = kMax ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Finds the slots of the token's entries and puts them into LDS. An entry has no slot if its
// position is negative or not in the block table, or if its page is not in the cache. Returns the
// number of steps to the last entry with a slot.
__device__ __forceinline__ int
find_slots(const Params& p, int token, uint32_t lane, lds_uintx4* slots)
{
    const int64_t request    = p.wide_requests
                                   ? static_cast<const int64_t*>(p.token_to_request)[token]
                                   : static_cast<const int32_t*>(p.token_to_request)[token];
    const bool known         = request >= 0 && request < p.requests;
    const uint32_t positions = known ? p.positions : 0;
    const auto* table =
        reinterpret_cast<const uint32_t*>(p.block_table + (known ? request : 0) * p.table_stride);
    auto* from = (global_bytes*)p.indices + token * p.indices_stride + 16 * lane;
    uintx4 entry[8], page[8];
#pragma unroll
    for(int b = 0; b < 8; ++b)
        entry[b] = load_x4(from + 1024 * b);
    // All loads from the table go out before the first one is used. There is no branch on
    // ``in_table``: the compiler would put each load behind it, and wait for it there.
#pragma unroll
    for(int b = 0; b < 8; ++b)
    {
#pragma unroll
        for(int r = 0; r < 4; ++r)
        {
            const bool in_table = entry[b][r] < positions; // false for a negative position
            page[b][r]          = table[in_table ? entry[b][r] >> p.page_bits : 0];
        }
    }
    keep_order();
#pragma unroll
    for(int b = 0; b < 8; ++b)
    {
#pragma unroll
        for(int r = 0; r < 4; ++r)
        {
            const uint32_t in_page = entry[b][r] & ((1u << p.page_bits) - 1);
            const bool found       = (entry[b][r] < positions) & (page[b][r] < p.pages);
            entry[b][r]            = found ? (page[b][r] << p.page_bits) | in_page : kNone;
        }
    }
    int steps = 0;
#pragma unroll
    for(int b = 0; b < 8; ++b)
    {
        slots[64 * b + lane] = entry[b];
        // Lanes 8 s .. 8 s + 7 hold the entries of step 8 b + s.
        const uint64_t used = __builtin_amdgcn_ballot_w64(
            (entry[b][0] & entry[b][1] & entry[b][2] & entry[b][3]) != kNone);
        if(used != 0)
            steps = 8 * b + (63 - __builtin_clzll(used)) / 8 + 1;
    }
    if(lane < 2 * kStep / 4)
        slots[kWidth / 4 + lane] = uintx4{kNone, kNone, kNone, kNone};
    return steps;
}

// The lane's slots of the step at entry ``at``.
template <int kU>
__device__ __forceinline__ void
read_slots(const Lane<kU>& l, uintx4* slots, const lds_uintx4* all, int at)
{
#pragma unroll
    for(int i = 0; i < 2; ++i)
        slots[i] = all[at / 4 + 4 * i + l.id / 16];
}

// The keys of 16 entries: eight loads of 1 KiB. An offset counts for both addresses.
template <int kU>
__device__ __forceinline__ void load_keys(const Lane<kU>& l, uintx4 slots, lds_bytes* keys)
{
#pragma unroll
    for(int r = 0; r < 4; ++r)
    {
        auto* row =
            (__attribute__((address_space(1))) void*)cache_row(l.keys, slots[r], l.k_stride);
        __builtin_amdgcn_global_load_lds(row, keys + 2048 * r, 16, 0, 0);
        __builtin_amdgcn_global_load_lds(row, keys + 2048 * r + 1024 - 256, 16, 256, 0);
    }
}

template <int kU>
__device__ __forceinline__ void
load_values(const Lane<kU>& l, uintx4* value, const uintx4* slots, int p)
{
#pragma unroll
    for(int e = 0; e < 8; ++e)
        value[e] = load_x4(cache_row(l.values, slots[e / 4][e % 4], l.v_stride) + 256 * p);
}

// The sums start as the slots' bits: kNone is a NaN and makes the scores of the entry NaN. Other
// slot numbers are too small to change a score.
template <int kU>
__device__ __forceinline__ void start_scores(floatx4 (&score)[2][kU], const uintx4* slots)
{
#pragma unroll
    for(int i = 0; i < 2; ++i)
    {
#pragma unroll
        for(int u = 0; u < kU; ++u)
            score[i][u] = __builtin_bit_cast(floatx4, slots[i]);
    }
}

// Dims 32 n + 8 g .. of the lane's key.
template <int kU>
__device__ __forceinline__ bf16x8 read_key(const Lane<kU>& l, const lds_bytes* keys, int n)
{
    return __builtin_bit_cast(bf16x8,
                              *reinterpret_cast<const lds_uintx4*>(
                                  keys + l.part[n % 2] + 1024 * (n / 4) + 64 * (n % 4 / 2 * 2)));
}

// Dim d of eight for each of the lane's eight entries.
__device__ __forceinline__ bf16x8 value_dim(const uintx4* value, int d)
{
    bf16x8 a;
#pragma unroll
    for(int e = 0; e < 8; ++e)
    {
        const uint32_t word = value[e][d / 2];
        a[e]                = __builtin_bit_cast(bf16x2, word)[d % 2];
    }
    return a;
}

// The clamp makes 0 of a NaN.
__device__ __forceinline__ float weight(float x)
{
    return fminf(fmaxf(__builtin_amdgcn_exp2f(x), 0.0f), 1.0f);
}

// Weights of this step. The totals add the rounded BF16 weights that the products use. Thus the
// rounding of a dominant weight cancels in the division.
template <int kU>
__device__ __forceinline__ void weigh(const Lane<kU>& l, State<kU>& s, bf16x8* weights)
{
#pragma unroll
    for(int u = 0; u < kU; ++u)
    {
#pragma unroll
        for(int e = 0; e < 8; e += 2)
        {
            const float x = s.score[e / 4][u][e % 4], y = s.score[e / 4][u][e % 4 + 1];
            s.top[u]            = fmaxf(fmaxf(s.top[u], x), y); // a NaN loses
            const bf16x2 w      = {static_cast<__bf16>(weight(fmaf(x, l.scale, -s.ref[u]))),
                                   static_cast<__bf16>(weight(fmaf(y, l.scale, -s.ref[u])))};
            const uint32_t both = __builtin_bit_cast(uint32_t, w);
            s.total[u] += floatx2{__uint_as_float(both << 16), __uint_as_float(both & 0xffff0000u)};
            weights[u][e]     = w[0];
            weights[u][e + 1] = w[1];
        }
    }
}

// An unused entry read slot 0, and a weight of 0 does not cancel a NaN or an Inf there.
template <int kU>
__device__ __forceinline__ void clear_unused(State<kU>& s)
{
    bool unused[8], some = false;
#pragma unroll
    for(int e = 0; e < 8; ++e)
    {
        unused[e] = s.now[e / 4][e % 4] == kNone;
        some |= unused[e];
    }
    if(__builtin_amdgcn_ballot_w64(some) == 0)
        return;
#pragma unroll
    for(int e = 0; e < 8; ++e)
        if(unused[e])
            s.value[0][e] = s.value[1][e] = uintx4{0, 0, 0, 0};
}

// Half p of a step: the values of this step become sums and the keys of the next step become
// scores. Then registers and LDS take the data of one step later.
template <bool kSums, int kU>
__device__ __forceinline__ void
half_step(const Lane<kU>& l, State<kU>& s, const bf16x8* weights, lds_bytes* keys, int p)
{
#pragma unroll
    for(int n = 0; n < 8; ++n)
    {
        if constexpr(kSums)
        {
            const bf16x8 a = value_dim(s.value[p], n);
#pragma unroll
            for(int u = 0; u < kU; ++u)
                s.sum[p][n][u] = mfma(a, weights[u], s.sum[p][n][u]);
        }
        const bf16x8 key = read_key(l, keys, n);
#pragma unroll
        for(int u = 0; u < kU; ++u)
            s.score[p][u] = mfma(key, l.q[u][n], s.score[p][u]);
    }
    keep_order();
    load_values(l, s.value[p], s.next, p);
    keep_order();
    load_keys(l, s.after[p], keys);
    keep_order();
}

// The step before the first one has no sums: it makes the first scores.
template <bool kSums, int kU>
__device__ __forceinline__ void step(const Lane<kU>& l, State<kU>& s, int at, const Lds& lds)
{
    bf16x8 weights[kU];
    read_slots(l, s.after, lds.slots, at + 2 * kStep);
    if constexpr(kSums)
    {
        clear_unused(s);
        weigh(l, s, weights);
    }
    start_scores(s.score, s.next);
#pragma unroll
    for(int p = 0; p < 2; ++p)
        half_step<kSums>(l, s, weights, lds.keys[p], p);
#pragma unroll
    for(int i = 0; i < 2; ++i)
    {
        s.now[i]  = s.next[i];
        s.next[i] = s.after[i];
    }
}

// All steps of a token. Without a ref, the scores of the first step give one.
template <int kU>
__device__ __forceinline__ void
attend(const Lane<kU>& l, State<kU>& s, int steps, bool has_ref, const Lds& lds)
{
    read_slots(l, s.next, lds.slots, 0);
#pragma unroll
    for(int i = 0; i < 2; ++i)
        load_keys(l, s.next[i], lds.keys[i]);
    keep_order();
    step<false>(l, s, -kStep, lds);
#pragma unroll
    for(int u = 0; u < kU; ++u)
    {
        if(!has_ref)
        {
            float best = s.score[0][u][0];
#pragma unroll
            for(int e = 1; e < 8; ++e)
                best = fmaxf(best, s.score[e / 4][u][e % 4]);
            best     = over_groups<true>(best, l.id);
            s.ref[u] = (isnan(best) ? 0.0f : best * l.scale) + 64.0f;
        }
        s.top[u]   = __builtin_nanf("");
        s.total[u] = floatx2{0.0f, 0.0f};
#pragma unroll
        for(int n = 0; n < 16; ++n)
            s.sum[n / 8][n % 8][u] = floatx4{0.0f, 0.0f, 0.0f, 0.0f};
    }
    for(int at = 0; at < steps * kStep; at += kStep)
        step<true>(l, s, at, lds);
}

template <int kU>
__device__ __forceinline__ void set_up(Lane<kU>& l, const Params& p, int token, uint32_t lane)
{
    const uint32_t c = lane % 16, g = lane / 16;
    l.keys                 = (global_bytes*)p.k + 16 * (c ^ (4 * (g % 2)));
    l.values               = (global_bytes*)p.v + 16 * c;
    l.k_stride             = p.k_stride;
    l.v_stride             = p.v_stride;
    const uint32_t swapped = c / 4 % 2, key = 2048 * (c % 4) + 256 * (c / 4) + 16 * g;
    l.part[0] = key + 64 * swapped;
    l.part[1] = key + 64 * (1 - swapped);
    l.scale   = p.scale_log2;
    l.id      = lane;
    auto* q   = (global_bytes*)p.q + token * p.q_stride + kHeadBytes * c + 16 * g;
#pragma unroll
    for(int u = 0; u < kU; ++u)
    {
#pragma unroll
        for(int n = 0; n < 8; ++n)
            l.q[u][n] = __builtin_bit_cast(bf16x8, load_x4(q + 16 * kHeadBytes * u + 64 * n));
    }
}

// A token without slots gives 0. If all its scores are NaN, it gives NaN: 1 / 0 times sums of 0.
template <int kU>
__device__ __forceinline__ void store(const State<kU>& s,
                                      const Params& p,
                                      int token,
                                      uint32_t lane,
                                      bool any_slot,
                                      const float* total)
{
    const uint32_t c = lane % 16, g = lane / 16;
    uint8_t* out =
        p.out + static_cast<int64_t>(token) * (16 * kU * kHeadBytes) + kHeadBytes * c + 64 * g;
#pragma unroll
    for(int u = 0; u < kU; ++u)
    {
        const float inv = any_slot ? 1.0f / total[u] : 0.0f;
#pragma unroll
        for(int n = 0; n < 8; ++n)
        {
            bf16x8 x;
#pragma unroll
            for(int d = 0; d < 8; ++d)
                x[d] = static_cast<__bf16>(s.sum[n / 4][d][u][n % 4] * inv);
            *reinterpret_cast<bf16x8*>(out + 16 * kHeadBytes * u + 256 * (n / 4) + 16 * (n % 4)) =
                x;
        }
    }
}
#endif // __gfx950__

template <int kU>
__global__ __launch_bounds__(64)
    __attribute__((amdgpu_waves_per_eu(1, 1))) void qsa_sparse_paged_mqa_kernel(const Params p)
{
#if defined(__gfx950__)
    __shared__ __attribute__((aligned(16))) uint8_t slots[kSlotBytes];
    __shared__ __attribute__((aligned(16))) uint8_t keys0[kKeyBytes];
    __shared__ __attribute__((aligned(16))) uint8_t keys1[kKeyBytes];
    Lds lds;
    lds.slots           = (lds_uintx4*)slots;
    lds.keys[0]         = (lds_bytes*)keys0;
    lds.keys[1]         = (lds_bytes*)keys1;
    const int token     = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    Lane<kU> l;
    State<kU> s;
    set_up(l, p, token, lane);
    const int steps = find_slots(p, token, lane, lds.slots);
    float total[kU];
    for(bool again = false;; again = true)
    {
        attend(l, s, steps, again, lds);
        bool off = false;
#pragma unroll
        for(int u = 0; u < kU; ++u)
        {
            total[u] = over_groups<false>(s.total[u][0] + s.total[u][1], lane);
            s.top[u] = over_groups<true>(s.top[u], lane);
            // The best score of the first step has a weight of 2^-64. A smaller total means that
            // the first step had no slot.
            off |= !isnan(s.top[u]) && !(total[u] > 0x1p-65f && total[u] < 1.0f);
        }
        if(again || __builtin_amdgcn_ballot_w64(off) == 0)
            break;
        // 12 above the best score: 2,048 weights of 2^-12 or less stay below 1.
#pragma unroll
        for(int u = 0; u < kU; ++u)
            s.ref[u] = s.top[u] * l.scale + 12.0f;
    }
    store(s, p, token, lane, steps > 0, total);
#endif
}

bool is_matrix(const aiter_tensor_t& t, AiterDtype dtype, int64_t rows)
{
    return t.dim() == 2 && t.dtype() == dtype && t.stride(1) == 1 &&
           (rows < 0 || t.size(0) == rows);
}

// A cache of [pages, page, 1, 256] whose rows are 16-byte aligned and evenly spaced over all pages.
bool is_cache(const aiter_tensor_t& t)
{
    const int64_t row_bytes = t.dim() == 4 ? t.stride(1) * 2 : 0;
    return t.dim() == 4 && t.dtype() == AITER_DTYPE_bf16 && t.size(2) == 1 && t.size(3) == kDim &&
           t.stride(3) == 1 && t.stride(0) == t.size(1) * t.stride(1) && row_bytes % 16 == 0 &&
           row_bytes >= kHeadBytes && row_bytes <= std::numeric_limits<uint32_t>::max() &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

} // namespace

void qsa_sparse_paged_mqa(aiter_tensor_t& out,
                          const aiter_tensor_t& q,
                          const aiter_tensor_t& k_cache,
                          const aiter_tensor_t& v_cache,
                          const aiter_tensor_t& logical_indices,
                          const aiter_tensor_t& block_table,
                          const aiter_tensor_t& token_to_request,
                          double softmax_scale)
{
    aiter_detail::AiterThrowGuard throw_guard;
    AITER_CHECK(get_device_gfx() == "gfx950", __func__, " runs on gfx950 only");
    const int64_t tokens = q.size(0), heads = q.dim() == 3 ? q.size(1) : 0;
    AITER_CHECK((heads == 16 || heads == 32) && q.size(2) == kDim &&
                    q.dtype() == AITER_DTYPE_bf16 && q.stride(2) == 1 && q.stride(1) == kDim,
                __func__,
                " q must be bf16 [tokens, 16 or 32, 256] with dense heads");
    AITER_CHECK(out.dim() == 3 && out.size(0) == tokens && out.size(1) == heads &&
                    out.size(2) == kDim && out.dtype() == AITER_DTYPE_bf16 && out.is_contiguous(),
                __func__,
                " out must be contiguous bf16 with the shape of q");
    AITER_CHECK(is_cache(k_cache) && is_cache(v_cache) && k_cache.size(0) == v_cache.size(0) &&
                    k_cache.size(1) == v_cache.size(1),
                __func__,
                " k_cache and v_cache must be bf16 [pages, page, 1, 256] with evenly spaced, "
                "16-byte aligned rows");
    const int64_t pages = k_cache.size(0), page = k_cache.size(1);
    AITER_CHECK(pages > 0 && page > 0 && (page & (page - 1)) == 0 && pages * page <= kMaxSlots,
                __func__,
                " the page size must be a power of two and the cache must have 1 to ",
                kMaxSlots,
                " rows");
    AITER_CHECK(is_matrix(logical_indices, AITER_DTYPE_i32, tokens) &&
                    logical_indices.size(1) == kWidth,
                __func__,
                " logical_indices must be int32 [tokens, ",
                kWidth,
                "]");
    AITER_CHECK(is_matrix(block_table, AITER_DTYPE_i32, -1) && block_table.numel() > 0,
                __func__,
                " block_table must be int32 [requests, pages of a request]");
    AITER_CHECK((token_to_request.dtype() == AITER_DTYPE_i32 ||
                 token_to_request.dtype() == AITER_DTYPE_i64) &&
                    token_to_request.dim() == 1 && token_to_request.size(0) == tokens &&
                    token_to_request.is_contiguous(),
                __func__,
                " token_to_request must be contiguous int32 or int64 [tokens]");
    AITER_CHECK(softmax_scale >= 0, __func__, " softmax_scale must not be negative");
    if(tokens == 0)
        return;

    Params p;
    p.q                = static_cast<const uint8_t*>(q.data_ptr());
    p.k                = static_cast<const uint8_t*>(k_cache.data_ptr());
    p.v                = static_cast<const uint8_t*>(v_cache.data_ptr());
    p.indices          = static_cast<const uint8_t*>(logical_indices.data_ptr());
    p.block_table      = static_cast<const uint8_t*>(block_table.data_ptr());
    p.token_to_request = token_to_request.data_ptr();
    p.out              = static_cast<uint8_t*>(out.data_ptr());
    p.q_stride         = q.stride(0) * 2;
    p.indices_stride   = logical_indices.stride(0) * 4;
    p.table_stride     = block_table.stride(0) * 4;
    p.requests         = block_table.size(0);
    p.k_stride         = static_cast<uint32_t>(k_cache.stride(1) * 2);
    p.v_stride         = static_cast<uint32_t>(v_cache.stride(1) * 2);
    p.positions        = static_cast<uint32_t>(
        std::min<int64_t>(block_table.size(1) * page, std::numeric_limits<int32_t>::max()));
    p.pages         = static_cast<uint32_t>(pages);
    p.page_bits     = static_cast<uint32_t>(__builtin_ctzll(page));
    p.wide_requests = token_to_request.dtype() == AITER_DTYPE_i64;
    p.scale_log2    = static_cast<float>(softmax_scale * 1.4426950408889634); // log2(e)

    const HipDeviceGuard guard(q.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<uint32_t>(tokens)), block(64);
    if(heads == 16)
        qsa_sparse_paged_mqa_kernel<1><<<grid, block, 0, stream>>>(p);
    else
        qsa_sparse_paged_mqa_kernel<2><<<grid, block, 0, stream>>>(p);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
