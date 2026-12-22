// SPDX-License-Identifier: MIT
// route_v2.hip: Single-Launch (and 2-Launch Fallback) Persistent Route + Sort + MXFP4-Quant
// Target: Kimi-K3.1-Pro on AMD MI455X (gfx1250, 256 CUs, wave32, E=896, K=16, H=3584, MXFP4 RoundUp)
//
// Compact 22-kernel template matrix (~10s compile, 0 spills, supports EPL in {1,2,4,8,16,32} at runtime!):
//   - k_route_one: 12 instantiations (BT in {256,512} x NT_QUANT in {0,1} x {(RPB=32,u16),(RPB=32,i32),(RPB=64,i32)})
//   - k_route_2k_s1: 8 instantiations (BT in {256,512} x RPB in {32,64} x NT_QUANT in {0,1})
//   - k_route_2k_s2: 2 instantiations (u16, i32)

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

static constexpr int E_TOT = 896;
static constexpr int K_ACT = 16;
static constexpr int H_DIM = 3584;
static constexpr int H_Q_BYTES = H_DIM / 2;   // 1792
static constexpr int H_S_BYTES = H_DIM / 32;  // 112
static constexpr float LOG2E = 1.4426950408889634f;
static constexpr float INV_6 = 1.0f / 6.0f;
static constexpr float AMAX_FLOOR = 1e-10f;
static constexpr uint64_t WATCHDOG_TICKS = 200000ULL;  // ~2.0 ms @ 100 MHz steady counter

// State buffer layout (all uint32_t, allocated once per device & zeroed once):
//   Supports EPL down to 1 (1 expert per 128-B cache line => stride 32 u32 => 896 * 32 = 28672 u32 = 112 KiB).
//   [0 .. 28671]  : spread counters cnt[e << cnt_shift] (cnt_shift = log2(32 / EPL) in [0..5])
//   [28672]       : done counter (own 128-B cache line)
//   [28704]       : readers counter (own 128-B cache line)
//   [28736]       : watchdog err flag (own 128-B cache line)
static constexpr int STATE_CNT_U32     = E_TOT * 32;        // 28672 u32 (112 KiB)
static constexpr int STATE_DONE_OFF    = STATE_CNT_U32;     // 28672
static constexpr int STATE_READERS_OFF = STATE_CNT_U32 + 32;// 28704
static constexpr int STATE_ERR_OFF     = STATE_CNT_U32 + 64;// 28736
static constexpr int STATE_TOTAL_U32   = STATE_CNT_U32 + 96;// 28768

using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using v4u32_t  = uint32_t __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------
// Wave32 Bitonic Sort & Scan Primitives (verbatim from locked hip_route_w6.hip)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor(lo, mask, 32);
    hi = __shfl_xor(hi, mask, 32);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ float wave32_bitonic_sort_desc_f32(float v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool desc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float other = __shfl_xor(v, j, 32);
            const bool is_lo = ((lane & j) == 0);
            const bool take_max = (is_lo == desc);
            v = take_max ? fmaxf(v, other) : fminf(v, other);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t wave32_bitonic_sort_desc_u64(uint64_t v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool desc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t other = shfl_xor_u64(v, j);
            const bool is_lo = ((lane & j) == 0);
            const bool take_max = (is_lo == desc);
            v = take_max ? (v > other ? v : other) : (v < other ? v : other);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t wave32_bitonic_sort_asc_u64(uint64_t v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t other = shfl_xor_u64(v, j);
            const bool is_lo = ((lane & j) == 0);
            const bool take_min = (is_lo == asc);
            v = take_min ? (v < other ? v : other) : (v > other ? v : other);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t wave32_bitonic_merge_desc_u64(uint64_t v, int lane) {
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint64_t other = shfl_xor_u64(v, j);
        const bool is_lo = ((lane & j) == 0);
        v = is_lo ? (v > other ? v : other) : (v < other ? v : other);
    }
    return v;
}

__device__ __forceinline__ uint64_t halfwave16_bitonic_sort_asc_u64(uint64_t v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        const bool asc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t other = shfl_xor_u64(v, j);
            const bool is_lo = ((lane & j) == 0);
            const bool take_min = (is_lo == asc);
            v = take_min ? (v < other ? v : other) : (v > other ? v : other);
        }
    }
    return v;
}

__device__ __forceinline__ int wave32_incl_scan_i32(int v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up(v, d, 32);
        if (lane >= d) v += up;
    }
    return v;
}

// 1-barrier exclusive scan across first 7 waves (224 threads = 896 experts / 4)
__device__ __forceinline__ void block224_excl_scan_1bar(
    int val, int wave, int lane, int* __restrict__ s_w7, int& excl_out, int& total_out
) {
    int incl = wave32_incl_scan_i32(val, lane);
    if (wave < 7 && lane == 31) s_w7[wave] = incl;
    __syncthreads();
    int w_pre = 0;
    int tot = 0;
    #pragma unroll
    for (int w = 0; w < 7; ++w) {
        int sw = s_w7[w];
        if (w < wave) w_pre += sw;
        tot += sw;
    }
    excl_out = w_pre + incl - val;
    total_out = tot;
}

__device__ __forceinline__ uint64_t make_exact_key_fast(float raw_x, int col, float b) {
    float ex = __builtin_amdgcn_exp2f(-raw_x * LOG2E);
    float sig = 1.0f / (1.0f + ex);
    float sc = sig + b;
    uint32_t bits = __float_as_uint(sc);
    uint32_t k32 = (bits >> 31) ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(k32) << 16) | static_cast<uint64_t>(col ^ 0xFFFFu);
}

__device__ __forceinline__ int calc_n_tiles(int c, int bm_log2, int fold_tail) {
    if (fold_tail > 0) {
        if (c <= 0) return 0;
        int n = (c + ((1 << bm_log2) - 1 - fold_tail)) >> bm_log2;
        return n > 1 ? n : 1;
    }
    return (c + ((1 << bm_log2) - 1)) >> bm_log2;
}

template <bool NT, typename T>
__device__ __forceinline__ void store_maybe_nt(T* ptr, T val) {
    if constexpr (NT) {
        __builtin_nontemporal_store(val, ptr);
    } else {
        *ptr = val;
    }
}

template <typename T>
__device__ __forceinline__ void store_rt_nt(T* ptr, T val, int nt) {
    if (nt) {
        __builtin_nontemporal_store(val, ptr);
    } else {
        *ptr = val;
    }
}

// ---------------------------------------------------------------------------
// Optimized Hardware MXFP4 Quantization (v2):
//   - 4-deep global_load_b128 pipelining (2 KiB/wave in flight vs 512 B in v1!)
//   - Coalesced 28-lane scale store at row end (kills all 28 s_wait_xcnt stalls!)
//   - 100% bitwise identical to quant_row_mxfp4_unroll in hip_route_w6.hip!
// ---------------------------------------------------------------------------

template <bool NT_LOAD, bool NT_STORE>
__device__ __forceinline__ void quant_row_mxfp4_v2(
    const uint16_t* __restrict__ h_row,
    uint8_t* __restrict__ hq_row,
    uint8_t* __restrict__ hs_row,
    int lane
) {
    const v4u32_t* h4 = reinterpret_cast<const v4u32_t*>(h_row);
    uint32_t* hq32 = reinterpret_cast<uint32_t*>(hq_row);
    uint32_t* hs32 = reinterpret_cast<uint32_t*>(hs_row);

    auto load_h4 = [&](int idx) -> v4u32_t {
        if constexpr (NT_LOAD) {
            return __builtin_nontemporal_load(h4 + idx);
        } else {
            return h4[idx];
        }
    };

    v4u32_t buf[4];
    buf[0] = load_h4(0 * 32 + lane);
    buf[1] = load_h4(1 * 32 + lane);
    buf[2] = load_h4(2 * 32 + lane);
    buf[3] = load_h4(3 * 32 + lane);

    uint32_t s_out = 0u;

    #pragma unroll
    for (int it = 0; it < 14; ++it) {
        v4u32_t cur = buf[it & 3];
        if (it + 4 < 14) {
            buf[it & 3] = load_h4((it + 4) * 32 + lane);
        }

        float a0 = __uint_as_float((cur[0] << 16) & 0x7FFF0000u);
        float a1 = __uint_as_float(cur[0] & 0x7FFF0000u);
        float a2 = __uint_as_float((cur[1] << 16) & 0x7FFF0000u);
        float a3 = __uint_as_float(cur[1] & 0x7FFF0000u);
        float a4 = __uint_as_float((cur[2] << 16) & 0x7FFF0000u);
        float a5 = __uint_as_float(cur[2] & 0x7FFF0000u);
        float a6 = __uint_as_float((cur[3] << 16) & 0x7FFF0000u);
        float a7 = __uint_as_float(cur[3] & 0x7FFF0000u);

        float m0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
        float m1 = fmaxf(fmaxf(a4, a5), fmaxf(a6, a7));
        float amax = fmaxf(m0, m1);

        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));

        float clamped = fmaxf(amax, AMAX_FLOOR);
        uint32_t ratio = __float_as_uint(clamped * INV_6);
        uint32_t e8 = (ratio >> 23) & 0xFFu;
        if (e8 < 0xFFu && (ratio & 0x7FFFFFu) != 0u) {
            e8 += 1u;
        }
        float scale_f32 = __uint_as_float(e8 << 23);

        bf16x8_t v8 = __builtin_bit_cast(bf16x8_t, cur);
        uint32_t pk = __builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(v8, scale_f32);

        store_maybe_nt<NT_STORE>(hq32 + it * 32 + lane, pk);

        uint32_t e_b = e8 & 0xFFu;
        uint32_t p2 = e_b | (__shfl_xor(e_b, 4, 32) << 8);
        uint32_t p4 = p2 | (__shfl_xor(p2, 8, 32) << 16);
        uint32_t p4_lo = __shfl(p4, 0, 32);
        uint32_t p4_hi = __shfl(p4, 16, 32);
        if (lane == 2 * it)     s_out = p4_lo;
        if (lane == 2 * it + 1) s_out = p4_hi;
    }

    if (lane < 28) {
        store_maybe_nt<NT_STORE>(hs32 + lane, s_out);
    }
}

// ---------------------------------------------------------------------------
// Single-Row Wave32 Top-16 Core (exact FP32 sigmoid+bias+low-ID ties)
// ---------------------------------------------------------------------------

template <int TREE, bool HAS_PRELOAD>
__device__ __forceinline__ int topk_one_row_wave32_v2(
    int row,
    int wave,
    int lane,
    const float* __restrict__ logits,
    int stride_x,
    const float* __restrict__ s_bias,
    uint16_t (*s_cand)[64],
    const float4* xv_pre,
    float& wn_out
) {
    const float* x_row = logits + static_cast<int64_t>(row) * stride_x;
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const float4* sb4 = reinterpret_cast<const float4*>(s_bias);

    float4 xv_buf[7];
    if constexpr (HAS_PRELOAD) {
        #pragma unroll
        for (int g = 0; g < 7; ++g) xv_buf[g] = xv_pre[g];
    } else {
        #pragma unroll
        for (int g = 0; g < 7; ++g) xv_buf[g] = x4[g * 32 + lane];
    }

    float va[28];
    float lmax = -INFINITY;

    #pragma unroll
    for (int g = 0; g < 7; ++g) {
        const float4 xv = xv_buf[g];
        const float4 bv = sb4[g * 32 + lane];

        float v0 = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-xv.x * LOG2E)) + bv.x;
        float v1 = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-xv.y * LOG2E)) + bv.y;
        float v2 = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-xv.z * LOG2E)) + bv.z;
        float v3 = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-xv.w * LOG2E)) + bv.w;

        va[g * 4 + 0] = v0;
        va[g * 4 + 1] = v1;
        va[g * 4 + 2] = v2;
        va[g * 4 + 3] = v3;

        lmax = fmaxf(lmax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
    }

    float sorted_lm = wave32_bitonic_sort_desc_f32(lmax, lane);
    float tau = __shfl(sorted_lm, 15, 32);
    float thr = tau - (fabsf(tau) * 3.814697265625e-6f + 9.5367431640625e-7f);

    int n_cand = 0;
    const unsigned lower_mask = (1u << lane) - 1u;
    #pragma unroll
    for (int g = 0; g < 7; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = g * 4 + j;
            const float v = va[idx];
            const bool hit = (v >= thr) || (v != v);
            const unsigned mask = static_cast<unsigned>(__ballot(hit));
            if (mask) {
                const int cnt = __popc(mask);
                const int pos = n_cand + __popc(mask & lower_mask);
                if (hit && pos < 64) {
                    const int col = g * 128 + lane * 4 + j;
                    s_cand[wave][pos] = static_cast<uint16_t>(col);
                }
                n_cand += cnt;
            }
        }
    }
    asm volatile("" ::: "memory");

    uint64_t top_k = 0ULL;
    if (n_cand <= 64) {
        uint64_t k0 = 0ULL;
        if (lane < n_cand) {
            int col = static_cast<int>(s_cand[wave][lane]);
            float raw_x = x_row[col];
            k0 = make_exact_key_fast(raw_x, col, s_bias[col]);
        }
        k0 = wave32_bitonic_sort_desc_u64(k0, lane);

        if (n_cand > 32) {
            uint64_t k1 = 0ULL;
            if (lane + 32 < n_cand) {
                int col = static_cast<int>(s_cand[wave][lane + 32]);
                float raw_x = x_row[col];
                k1 = make_exact_key_fast(raw_x, col, s_bias[col]);
            }
            k1 = wave32_bitonic_sort_asc_u64(k1, lane);
            k0 = (k0 > k1) ? k0 : k1;
            k0 = wave32_bitonic_merge_desc_u64(k0, lane);
        }
        top_k = k0;
    } else {
        uint64_t prev_gm = 0xFFFFFFFFFFFFFFFFULL;
        for (int p = 0; p < K_ACT; ++p) {
            uint64_t lm = 0ULL;
            for (int g = 0; g < 7; ++g) {
                float4 xv = x4[g * 32 + lane];
                float4 bv = sb4[g * 32 + lane];
                int base_c = g * 128 + lane * 4;
                uint64_t k0 = make_exact_key_fast(xv.x, base_c + 0, bv.x);
                if (k0 < prev_gm && k0 > lm) lm = k0;
                uint64_t k1 = make_exact_key_fast(xv.y, base_c + 1, bv.y);
                if (k1 < prev_gm && k1 > lm) lm = k1;
                uint64_t k2 = make_exact_key_fast(xv.z, base_c + 2, bv.z);
                if (k2 < prev_gm && k2 > lm) lm = k2;
                uint64_t k3 = make_exact_key_fast(xv.w, base_c + 3, bv.w);
                if (k3 < prev_gm && k3 > lm) lm = k3;
            }
            uint64_t gm = lm;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                uint64_t o = shfl_xor_u64(gm, d);
                gm = (gm > o) ? gm : o;
            }
            prev_gm = gm;
            if (lane == p) top_k = gm;
        }
    }

    int col16 = static_cast<int>((top_k & 0xFFFFu) ^ 0xFFFFu);
    uint32_t k32_16 = static_cast<uint32_t>(top_k >> 16);
    uint64_t col_pack = (static_cast<uint64_t>(col16) << 32) | static_cast<uint64_t>(k32_16);
    col_pack = halfwave16_bitonic_sort_asc_u64(col_pack, lane);

    int win_col = static_cast<int>(col_pack >> 32);
    uint32_t win_k32 = static_cast<uint32_t>(col_pack & 0xFFFFFFFFu);
    uint32_t vb = (win_k32 >> 31) ? (win_k32 & 0x7FFFFFFFu) : ~win_k32;
    float ws = __uint_as_float(vb);
    if (lane < K_ACT) {
        ws = ws - s_bias[win_col];
    } else {
        ws = 0.0f;
    }

    float tot = ws;
    if constexpr (TREE == 1) {
        tot += __shfl_xor(tot, 1, 32);
        tot += __shfl_xor(tot, 8, 32);
        tot += __shfl_xor(tot, 4, 32);
        tot += __shfl_xor(tot, 2, 32);
    } else {
        tot += __shfl_xor(tot, 8, 32);
        tot += __shfl_xor(tot, 4, 32);
        tot += __shfl_xor(tot, 2, 32);
        tot += __shfl_xor(tot, 1, 32);
    }

    wn_out = (lane < K_ACT) ? (ws / (tot + 1e-20f)) : 0.0f;
    return win_col;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ void emit_pid_map_quarter(
    int m_idx, int tid, int wave, int lane,
    int c0, int c1, int c2, int c3,
    int bm_l2, int ft, int max_t,
    int* __restrict__ opad, int* __restrict__ pmap,
    int* __restrict__ s_w7
) {
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if (tid < 224) {
        n0 = calc_n_tiles(c0, bm_l2, ft);
        n1 = calc_n_tiles(c1, bm_l2, ft);
        n2 = calc_n_tiles(c2, bm_l2, ft);
        n3 = calc_n_tiles(c3, bm_l2, ft);
    }
    int tb = 0, tot_t = 0;
    block224_excl_scan_1bar(n0 + n1 + n2 + n3, wave, lane, s_w7, tb, tot_t);
    int p0 = tb, p1 = p0 + n0, p2 = p1 + n1, p3 = p2 + n2;

    if (m_idx == 0) {
        if (tid < 224) {
            reinterpret_cast<int4*>(opad)[tid] = make_int4(p0, p1, p2, p3);
        } else if (tid == 224) {
            opad[E_TOT] = tot_t;
        }
    }
    const int t_lo = m_idx * 56;
    if (tid >= t_lo && tid < t_lo + 56) {
        int e4 = tid * 4;
        for (int k = 0; k < n0; ++k) pmap[p0 + k] = (k << 16) | (e4 + 0);
        for (int k = 0; k < n1; ++k) pmap[p1 + k] = (k << 16) | (e4 + 1);
        for (int k = 0; k < n2; ++k) pmap[p2 + k] = (k << 16) | (e4 + 2);
        for (int k = 0; k < n3; ++k) pmap[p3 + k] = (k << 16) | (e4 + 3);
    }
    for (int t = tot_t + m_idx * BLOCK_THREADS + tid; t < max_t; t += 4 * BLOCK_THREADS) {
        pmap[t] = -1;
    }
}

// ===========================================================================
// KERNEL 1: ONE-LAUNCH PERSISTENT ROUTE + SORT + QUANT (`k_route_one`)
//   Guaranteed co-resident on 256 CUs:
//     - n_wg=256: BLOCK_THREADS=256 or 512 (1 WG/CU)
//     - n_wg=512: BLOCK_THREADS=256 (2 WGs/CU)
// ===========================================================================

template <int BLOCK_THREADS, int MAX_RPB, bool NT_QUANT, typename IdxT>
__global__ __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS == 256 ? 2 : 1))
void k_route_one(
    const float* __restrict__ logits, int stride_x,
    const float* __restrict__ bias,
    const uint16_t* __restrict__ hidden, int stride_h,
    uint32_t* __restrict__ state,
    uint8_t* __restrict__ hidden_q,
    uint8_t* __restrict__ hidden_s,
    int16_t* __restrict__ topk_ids_out,
    int* __restrict__ hist_out,
    int* __restrict__ offs_raw,
    int* __restrict__ offs_pad1, int* __restrict__ pid_map1,
    int* __restrict__ offs_pad2, int* __restrict__ pid_map2,
    IdxT* __restrict__ gather_indx,
    IdxT* __restrict__ scatter_indx,
    float* __restrict__ gate_scal,
    int T, int n_wg, int cnt_shift, int has_map2, int nt_scatter, int strict_fence,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2
) {
    static_assert(MAX_RPB == 32 || MAX_RPB == 64, "MAX_RPB must be 32 or 64");
    constexpr int WAVES = BLOCK_THREADS / 32;
    constexpr int MASK_WORDS = MAX_RPB / 32;

    const int wg   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int r_lo   = (wg * T) / n_wg;
    const int r_hi   = ((wg + 1) * T) / n_wg;
    const int n_rows = r_hi - r_lo;

    __shared__ float    s_bias[E_TOT];
    __shared__ uint32_t s_mask[MASK_WORDS][E_TOT];
    __shared__ int      s_base[E_TOT];
    __shared__ uint16_t s_cand[WAVES][64];
    __shared__ uint16_t s_eid[MAX_RPB * K_ACT];
    __shared__ float    s_wt[MAX_RPB * K_ACT];
    __shared__ int      s_w7[8];
    __shared__ int      s_w7_map[8];
    __shared__ int      s_timed_out;
    __shared__ int      s_is_last;

    // Step 1: Load s_bias, zero s_mask, AND issue row-0 logits loads before barrier!
    #pragma unroll
    for (int i = tid; i < E_TOT / 4; i += BLOCK_THREADS) {
        reinterpret_cast<float4*>(s_bias)[i] = reinterpret_cast<const float4*>(bias)[i];
    }
    #pragma unroll
    for (int mw = 0; mw < MASK_WORDS; ++mw) {
        #pragma unroll
        for (int e = tid; e < E_TOT; e += BLOCK_THREADS) {
            s_mask[mw][e] = 0u;
        }
    }

    float4 xv_pre[7];
    const int row0 = r_lo + wave;
    if (wave < n_rows) {
        const float4* x4_0 = reinterpret_cast<const float4*>(logits + static_cast<int64_t>(row0) * stride_x);
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            xv_pre[g] = x4_0[g * 32 + lane];
        }
    }
    __syncthreads();

    // Step 2: Top-16 per row, LDS mask per expert, retain (eid, wt) in LDS
    if (wave < n_rows) {
        float wn0 = 0.0f;
        int wc0 = topk_one_row_wave32_v2<1, true>(
            row0, wave, lane, logits, stride_x, s_bias, s_cand, xv_pre, wn0
        );
        if (lane < K_ACT) {
            s_eid[wave * K_ACT + lane] = static_cast<uint16_t>(wc0);
            s_wt[wave * K_ACT + lane]  = wn0;
            if (topk_ids_out) topk_ids_out[static_cast<int64_t>(row0) * K_ACT + lane] = static_cast<int16_t>(wc0);
            if constexpr (MAX_RPB == 32) atomicOr(&s_mask[0][wc0], 1u << wave);
            else                         atomicOr(&s_mask[wave >> 5][wc0], 1u << (wave & 31));
        }
    }

    #pragma clang loop unroll(disable)
    for (int r_loc = wave + WAVES; r_loc < n_rows; r_loc += WAVES) {
        const int row = r_lo + r_loc;
        float wn = 0.0f;
        int wc = topk_one_row_wave32_v2<1, false>(
            row, wave, lane, logits, stride_x, s_bias, s_cand, nullptr, wn
        );
        if (lane < K_ACT) {
            s_eid[r_loc * K_ACT + lane] = static_cast<uint16_t>(wc);
            s_wt[r_loc * K_ACT + lane]  = wn;
            if (topk_ids_out) topk_ids_out[static_cast<int64_t>(row) * K_ACT + lane] = static_cast<int16_t>(wc);
            if constexpr (MAX_RPB == 32) atomicOr(&s_mask[0][wc], 1u << r_loc);
            else                         atomicOr(&s_mask[r_loc >> 5][wc], 1u << (r_loc & 31));
        }
    }
    __syncthreads();

    // Step 3: One L2 atomicAdd with return per present expert in this WG
    uint32_t* cnt_arr = state;
    #pragma unroll
    for (int e = tid; e < E_TOT; e += BLOCK_THREADS) {
        int c = __popc(s_mask[0][e]);
        if constexpr (MAX_RPB == 64) c += __popc(s_mask[1][e]);
        if (c > 0) {
            uint32_t prev = __hip_atomic_fetch_add(
                cnt_arr + (e << cnt_shift),
                static_cast<uint32_t>(c),
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT
            );
            s_base[e] = static_cast<int>(prev);
        }
    }
    __syncthreads();
    asm volatile("" ::: "memory");

    // Step 4: Signal done++ (Wave 0 lane 0 only; other waves start Quant immediately)
    // Pure L2-coherent SCOPE_DEV relaxed (no global_wb): all cnt[] atomics returned into s_base[] before __syncthreads()!
    if (tid == 0) {
        __hip_atomic_fetch_add(state + STATE_DONE_OFF, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }

    // Step 5: Quantize hidden rows (hides the global wait for other WGs!)
    if (hidden != nullptr) {
        for (int r_loc = wave; r_loc < n_rows; r_loc += WAVES) {
            const int row = r_lo + r_loc;
            quant_row_mxfp4_v2<true, NT_QUANT>(
                hidden + static_cast<int64_t>(row) * stride_h,
                hidden_q + static_cast<int64_t>(row) * H_Q_BYTES,
                hidden_s + static_cast<int64_t>(row) * H_S_BYTES,
                lane
            );
        }
    }

    // Step 6: Wait until done == n_wg (Wave 0 lane 0 polls coherent L2 with s_sleep + 2 ms watchdog; ZERO global_inv!)
    if (tid == 0) {
        uint64_t t0 = __builtin_readsteadycounter();
        int timed_out = 0;
        uint32_t polls = 0u;
        while (__hip_atomic_load(state + STATE_DONE_OFF, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_wg)) {
            if ((++polls & 15u) == 0u) {
                if (__builtin_readsteadycounter() - t0 > WATCHDOG_TICKS) {
                    __hip_atomic_store(state + STATE_ERR_OFF, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    timed_out = 1;
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
        s_timed_out = timed_out;
    }
    __syncthreads();
    if (s_timed_out) return;
    asm volatile("" ::: "memory");

    // Step 7: Read cnt[0..895] via coherent L2 loads, 1-barrier prefix sum, register reader
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (tid < 224) {
        const int e4 = tid * 4;
        c0 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 0) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c1 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 1) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c2 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 2) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c3 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 3) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }

    int raw_b = 0, raw_tot = 0;
    block224_excl_scan_1bar(c0 + c1 + c2 + c3, wave, lane, s_w7, raw_b, raw_tot);

    if (tid == 0) {
        uint32_t prev_r = __hip_atomic_fetch_add(
            state + STATE_READERS_OFF, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
        );
        s_is_last = (prev_r == static_cast<uint32_t>(n_wg - 1)) ? 1 : 0;
    }

    if (tid < 224) {
        const int e4 = tid * 4;
        const int r0 = raw_b;
        const int r1 = r0 + c0;
        const int r2 = r1 + c1;
        const int r3 = r2 + c2;
        s_base[e4 + 0] += r0;
        s_base[e4 + 1] += r1;
        s_base[e4 + 2] += r2;
        s_base[e4 + 3] += r3;

        if (wg == 0) {
            reinterpret_cast<int4*>(hist_out)[tid] = make_int4(c0, c1, c2, c3);
            reinterpret_cast<int4*>(offs_raw)[tid] = make_int4(r0, r1, r2, r3);
        }
    } else if (wg == 0 && tid == 224) {
        offs_raw[E_TOT] = T * K_ACT;
    }

    if (wg < 4) {
        emit_pid_map_quarter<BLOCK_THREADS>(
            wg, tid, wave, lane, c0, c1, c2, c3,
            bm1_log2, fold1, max_n_tiles1, offs_pad1, pid_map1, s_w7_map
        );
    } else if (has_map2 && wg < 8) {
        emit_pid_map_quarter<BLOCK_THREADS>(
            wg - 4, tid, wave, lane, c0, c1, c2, c3,
            bm2_log2, fold2, max_n_tiles2, offs_pad2, pid_map2, s_w7_map
        );
    } else {
        __syncthreads();
    }

    // Step 8: Scatter scatter_indx, gather_indx, gate_scal from LDS + last-reader zeroing
    const int n_wg_gates = n_rows * K_ACT;
    for (int idx = tid; idx < n_wg_gates; idx += BLOCK_THREADS) {
        const int r_loc = idx >> 4;
        const int k_slot = idx & 15;
        const int q = (r_lo + r_loc) * K_ACT + k_slot;
        const int e = static_cast<int>(s_eid[idx]);
        const float w = s_wt[idx];
        int rk;
        if constexpr (MAX_RPB == 32) {
            rk = __popc(s_mask[0][e] & ((1u << r_loc) - 1u));
        } else {
            const uint32_t low = (1u << (r_loc & 31)) - 1u;
            rk = (r_loc < 32)
                ? __popc(s_mask[0][e] & low)
                : (__popc(s_mask[0][e]) + __popc(s_mask[1][e] & low));
        }
        const int pos = s_base[e] + rk;
        store_rt_nt(scatter_indx + q, static_cast<IdxT>(pos), nt_scatter);
        store_rt_nt(gather_indx + pos, static_cast<IdxT>(q), nt_scatter);
        store_rt_nt(gate_scal + pos, w, nt_scatter);
    }

    if (s_is_last) {
        #pragma unroll
        for (int e = tid; e < E_TOT; e += BLOCK_THREADS) {
            __hip_atomic_store(cnt_arr + (e << cnt_shift), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0) {
            __hip_atomic_store(state + STATE_DONE_OFF, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(state + STATE_READERS_OFF, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ===========================================================================
// FALLBACK: 2-LAUNCH VARIANT (`k_route_2k_s1` + `k_route_2k_s2`)
// ===========================================================================

template <int BLOCK_THREADS, int MAX_RPB, bool NT_QUANT>
__global__ __launch_bounds__(BLOCK_THREADS)
void k_route_2k_s1(
    const float* __restrict__ logits, int stride_x,
    const float* __restrict__ bias,
    const uint16_t* __restrict__ hidden, int stride_h,
    uint32_t* __restrict__ state,
    uint2* __restrict__ irw_pos,
    uint8_t* __restrict__ hidden_q,
    uint8_t* __restrict__ hidden_s,
    int16_t* __restrict__ topk_ids_out,
    int T, int n_wg, int cnt_shift
) {
    constexpr int WAVES = BLOCK_THREADS / 32;
    constexpr int MASK_WORDS = MAX_RPB / 32;

    const int wg   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int r_lo   = (wg * T) / n_wg;
    const int r_hi   = ((wg + 1) * T) / n_wg;
    const int n_rows = r_hi - r_lo;

    __shared__ float    s_bias[E_TOT];
    __shared__ uint32_t s_mask[MASK_WORDS][E_TOT];
    __shared__ int      s_base[E_TOT];
    __shared__ uint16_t s_cand[WAVES][64];
    __shared__ uint16_t s_eid[MAX_RPB * K_ACT];
    __shared__ float    s_wt[MAX_RPB * K_ACT];

    #pragma unroll
    for (int i = tid; i < E_TOT / 4; i += BLOCK_THREADS) {
        reinterpret_cast<float4*>(s_bias)[i] = reinterpret_cast<const float4*>(bias)[i];
    }
    #pragma unroll
    for (int mw = 0; mw < MASK_WORDS; ++mw) {
        #pragma unroll
        for (int e = tid; e < E_TOT; e += BLOCK_THREADS) s_mask[mw][e] = 0u;
    }
    float4 xv_pre[7];
    const int row0 = r_lo + wave;
    if (wave < n_rows) {
        const float4* x4_0 = reinterpret_cast<const float4*>(logits + static_cast<int64_t>(row0) * stride_x);
        #pragma unroll
        for (int g = 0; g < 7; ++g) xv_pre[g] = x4_0[g * 32 + lane];
    }
    __syncthreads();

    if (wave < n_rows) {
        float wn0 = 0.0f;
        int wc0 = topk_one_row_wave32_v2<1, true>(
            row0, wave, lane, logits, stride_x, s_bias, s_cand, xv_pre, wn0
        );
        if (lane < K_ACT) {
            s_eid[wave * K_ACT + lane] = static_cast<uint16_t>(wc0);
            s_wt[wave * K_ACT + lane]  = wn0;
            if (topk_ids_out) topk_ids_out[static_cast<int64_t>(row0) * K_ACT + lane] = static_cast<int16_t>(wc0);
            if constexpr (MAX_RPB == 32) atomicOr(&s_mask[0][wc0], 1u << wave);
            else                         atomicOr(&s_mask[wave >> 5][wc0], 1u << (wave & 31));
        }
    }
    #pragma clang loop unroll(disable)
    for (int r_loc = wave + WAVES; r_loc < n_rows; r_loc += WAVES) {
        const int row = r_lo + r_loc;
        float wn = 0.0f;
        int wc = topk_one_row_wave32_v2<1, false>(
            row, wave, lane, logits, stride_x, s_bias, s_cand, nullptr, wn
        );
        if (lane < K_ACT) {
            s_eid[r_loc * K_ACT + lane] = static_cast<uint16_t>(wc);
            s_wt[r_loc * K_ACT + lane]  = wn;
            if (topk_ids_out) topk_ids_out[static_cast<int64_t>(row) * K_ACT + lane] = static_cast<int16_t>(wc);
            if constexpr (MAX_RPB == 32) atomicOr(&s_mask[0][wc], 1u << r_loc);
            else                         atomicOr(&s_mask[r_loc >> 5][wc], 1u << (r_loc & 31));
        }
    }
    __syncthreads();

    uint32_t* cnt_arr = state;
    #pragma unroll
    for (int e = tid; e < E_TOT; e += BLOCK_THREADS) {
        int c = __popc(s_mask[0][e]);
        if constexpr (MAX_RPB == 64) c += __popc(s_mask[1][e]);
        if (c > 0) {
            s_base[e] = static_cast<int>(__hip_atomic_fetch_add(
                cnt_arr + (e << cnt_shift), static_cast<uint32_t>(c),
                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
            ));
        }
    }
    __syncthreads();

    const int n_wg_gates = n_rows * K_ACT;
    for (int idx = tid; idx < n_wg_gates; idx += BLOCK_THREADS) {
        const int r_loc = idx >> 4;
        const int k_slot = idx & 15;
        const int q = (r_lo + r_loc) * K_ACT + k_slot;
        const int e = static_cast<int>(s_eid[idx]);
        int rk;
        if constexpr (MAX_RPB == 32) {
            rk = __popc(s_mask[0][e] & ((1u << r_loc) - 1u));
        } else {
            const uint32_t low = (1u << (r_loc & 31)) - 1u;
            rk = (r_loc < 32)
                ? __popc(s_mask[0][e] & low)
                : (__popc(s_mask[0][e]) + __popc(s_mask[1][e] & low));
        }
        const uint32_t sub_pos = static_cast<uint32_t>(s_base[e] + rk);
        const uint32_t id_pos = static_cast<uint32_t>(e) | (sub_pos << 16);
        irw_pos[q] = make_uint2(id_pos, __float_as_uint(s_wt[idx]));
    }

    if (hidden != nullptr) {
        for (int r_loc = wave; r_loc < n_rows; r_loc += WAVES) {
            const int row = r_lo + r_loc;
            quant_row_mxfp4_v2<true, NT_QUANT>(
                hidden + static_cast<int64_t>(row) * stride_h,
                hidden_q + static_cast<int64_t>(row) * H_Q_BYTES,
                hidden_s + static_cast<int64_t>(row) * H_S_BYTES,
                lane
            );
        }
    }
}

template <typename IdxT>
__global__ __launch_bounds__(256)
void k_route_2k_s2(
    uint32_t* __restrict__ state,
    const uint2* __restrict__ irw_pos,
    int* __restrict__ hist_out,
    int* __restrict__ offs_raw,
    int* __restrict__ offs_pad1, int* __restrict__ pid_map1,
    int* __restrict__ offs_pad2, int* __restrict__ pid_map2,
    IdxT* __restrict__ gather_indx,
    IdxT* __restrict__ scatter_indx,
    float* __restrict__ gate_scal,
    int n_gates, int n_wg, int cnt_shift, int has_map2, int nt_scatter,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2
) {
    const int wg   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_offs[E_TOT];
    __shared__ int s_w7[8];
    __shared__ int s_w7_map[8];
    __shared__ int s_is_last;

    uint32_t* cnt_arr = state;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    if (tid < 224) {
        const int e4 = tid * 4;
        c0 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 0) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c1 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 1) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c2 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 2) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        c3 = static_cast<int>(__hip_atomic_load(cnt_arr + ((e4 + 3) << cnt_shift), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }

    int raw_b = 0, raw_tot = 0;
    block224_excl_scan_1bar(c0 + c1 + c2 + c3, wave, lane, s_w7, raw_b, raw_tot);

    if (tid == 0) {
        uint32_t prev_r = __hip_atomic_fetch_add(
            state + STATE_READERS_OFF, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
        );
        s_is_last = (prev_r == static_cast<uint32_t>(n_wg - 1)) ? 1 : 0;
    }

    if (tid < 224) {
        const int r0 = raw_b, r1 = r0 + c0, r2 = r1 + c1, r3 = r2 + c2;
        reinterpret_cast<int4*>(s_offs)[tid] = make_int4(r0, r1, r2, r3);
        if (wg == 0) {
            reinterpret_cast<int4*>(hist_out)[tid] = make_int4(c0, c1, c2, c3);
            reinterpret_cast<int4*>(offs_raw)[tid] = make_int4(r0, r1, r2, r3);
        }
    } else if (wg == 0 && tid == 224) {
        offs_raw[E_TOT] = n_gates;
    }

    if (wg < 4) {
        emit_pid_map_quarter<256>(
            wg, tid, wave, lane, c0, c1, c2, c3,
            bm1_log2, fold1, max_n_tiles1, offs_pad1, pid_map1, s_w7_map
        );
    } else if (has_map2 && wg < 8) {
        emit_pid_map_quarter<256>(
            wg - 4, tid, wave, lane, c0, c1, c2, c3,
            bm2_log2, fold2, max_n_tiles2, offs_pad2, pid_map2, s_w7_map
        );
    } else {
        __syncthreads();
    }

    const int q_lo = (wg * n_gates) / n_wg;
    const int q_hi = ((wg + 1) * n_gates) / n_wg;
    for (int q = q_lo + tid; q < q_hi; q += 256) {
        uint2 v = irw_pos[q];
        int e = static_cast<int>(v.x & 0xFFFFu);
        int sub = static_cast<int>(v.x >> 16);
        int pos = s_offs[e] + sub;
        store_rt_nt(scatter_indx + q, static_cast<IdxT>(pos), nt_scatter);
        store_rt_nt(gather_indx + pos, static_cast<IdxT>(q), nt_scatter);
        store_rt_nt(gate_scal + pos, __uint_as_float(v.y), nt_scatter);
    }

    if (s_is_last) {
        #pragma unroll
        for (int e = tid; e < E_TOT; e += 256) {
            __hip_atomic_store(cnt_arr + (e << cnt_shift), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (tid == 0) {
            __hip_atomic_store(state + STATE_READERS_OFF, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ===========================================================================
// C ABI Launchers (22 instantiations total!)
// ===========================================================================

static inline int epl_to_shift(int epl) {
    if (epl >= 32) return 0;
    if (epl >= 16) return 1;
    if (epl >= 8)  return 2;
    if (epl >= 4)  return 3;
    if (epl >= 2)  return 4;
    return 5;  // EPL = 1 (1 expert per 128-B cache line)
}

extern "C" int route_v2_state_u32_size() { return STATE_TOTAL_U32; }
extern "C" int route_v2_err_u32_offset() { return STATE_ERR_OFF; }

extern "C" void launch_route_v2_one(
    const void* logits, int stride_x,
    const void* bias,
    const void* hidden, int stride_h,
    void* state,
    void* hidden_q, void* hidden_s, void* topk_ids,
    void* hist, void* offs_raw,
    void* offs_pad1, void* pid_map1,
    void* offs_pad2, void* pid_map2,
    void* gather_indx, void* scatter_indx, void* gate_scal,
    int T, int n_wg, int block_threads, int epl,
    int is_u16, int has_map2, int nt_quant, int nt_scatter, int strict_fence,
    int bm1_log2, int fold1, int max_t1,
    int bm2_log2, int fold2, int max_t2,
    void* stream_v
) {
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_v);
    const int bt = (n_wg > 256) ? 256 : ((block_threads >= 512) ? 512 : 256);
    const int r_max = (T + n_wg - 1) / n_wg;
    const int use_rpb64 = (r_max > 32) ? 1 : 0;
    const int cnt_shift = epl_to_shift(epl);

    #define CALL_ONE(BT, RPB, NTQ, IDXT) \
        k_route_one<BT, RPB, NTQ, IDXT><<<n_wg, BT, 0, st>>>( \
            (const float*)logits, stride_x, (const float*)bias, \
            (const uint16_t*)hidden, stride_h, (uint32_t*)state, \
            (uint8_t*)hidden_q, (uint8_t*)hidden_s, (int16_t*)topk_ids, \
            (int*)hist, (int*)offs_raw, (int*)offs_pad1, (int*)pid_map1, \
            (int*)offs_pad2, (int*)pid_map2, (IDXT*)gather_indx, (IDXT*)scatter_indx, (float*)gate_scal, \
            T, n_wg, cnt_shift, has_map2, nt_scatter, strict_fence, \
            bm1_log2, fold1, max_t1, bm2_log2, fold2, max_t2)

    if (bt == 512) {
        if (use_rpb64) {
            if (nt_quant) CALL_ONE(512, 64, true, int32_t);
            else          CALL_ONE(512, 64, false, int32_t);
        } else if (is_u16) {
            if (nt_quant) CALL_ONE(512, 32, true, uint16_t);
            else          CALL_ONE(512, 32, false, uint16_t);
        } else {
            if (nt_quant) CALL_ONE(512, 32, true, int32_t);
            else          CALL_ONE(512, 32, false, int32_t);
        }
    } else {
        if (use_rpb64) {
            if (nt_quant) CALL_ONE(256, 64, true, int32_t);
            else          CALL_ONE(256, 64, false, int32_t);
        } else if (is_u16) {
            if (nt_quant) CALL_ONE(256, 32, true, uint16_t);
            else          CALL_ONE(256, 32, false, uint16_t);
        } else {
            if (nt_quant) CALL_ONE(256, 32, true, int32_t);
            else          CALL_ONE(256, 32, false, int32_t);
        }
    }
    #undef CALL_ONE
}

extern "C" void launch_route_v2_two(
    const void* logits, int stride_x,
    const void* bias,
    const void* hidden, int stride_h,
    void* state, void* irw_pos,
    void* hidden_q, void* hidden_s, void* topk_ids,
    void* hist, void* offs_raw,
    void* offs_pad1, void* pid_map1,
    void* offs_pad2, void* pid_map2,
    void* gather_indx, void* scatter_indx, void* gate_scal,
    int T, int n_wg, int block_threads, int epl,
    int is_u16, int has_map2, int nt_quant, int nt_scatter,
    int bm1_log2, int fold1, int max_t1,
    int bm2_log2, int fold2, int max_t2,
    void* stream_v
) {
    hipStream_t st = reinterpret_cast<hipStream_t>(stream_v);
    const int bt = (block_threads >= 512) ? 512 : 256;
    const int r_max = (T + n_wg - 1) / n_wg;
    const int use_rpb64 = (r_max > 32) ? 1 : 0;
    const int cnt_shift = epl_to_shift(epl);
    const int n_gates   = T * K_ACT;

    #define CALL_S1(BT, RPB, NTQ) \
        k_route_2k_s1<BT, RPB, NTQ><<<n_wg, BT, 0, st>>>( \
            (const float*)logits, stride_x, (const float*)bias, \
            (const uint16_t*)hidden, stride_h, (uint32_t*)state, (uint2*)irw_pos, \
            (uint8_t*)hidden_q, (uint8_t*)hidden_s, (int16_t*)topk_ids, T, n_wg, cnt_shift)

    if (bt == 512) {
        if (use_rpb64) { if (nt_quant) CALL_S1(512, 64, true); else CALL_S1(512, 64, false); }
        else           { if (nt_quant) CALL_S1(512, 32, true); else CALL_S1(512, 32, false); }
    } else {
        if (use_rpb64) { if (nt_quant) CALL_S1(256, 64, true); else CALL_S1(256, 64, false); }
        else           { if (nt_quant) CALL_S1(256, 32, true); else CALL_S1(256, 32, false); }
    }
    #undef CALL_S1

    const int n_wg_s2 = (n_wg >= 8) ? n_wg : 256;
    if (is_u16) {
        k_route_2k_s2<uint16_t><<<n_wg_s2, 256, 0, st>>>(
            (uint32_t*)state, (const uint2*)irw_pos,
            (int*)hist, (int*)offs_raw, (int*)offs_pad1, (int*)pid_map1,
            (int*)offs_pad2, (int*)pid_map2,
            (uint16_t*)gather_indx, (uint16_t*)scatter_indx, (float*)gate_scal,
            n_gates, n_wg_s2, cnt_shift, has_map2, nt_scatter,
            bm1_log2, fold1, max_t1, bm2_log2, fold2, max_t2
        );
    } else {
        k_route_2k_s2<int32_t><<<n_wg_s2, 256, 0, st>>>(
            (uint32_t*)state, (const uint2*)irw_pos,
            (int*)hist, (int*)offs_raw, (int*)offs_pad1, (int*)pid_map1,
            (int*)offs_pad2, (int*)pid_map2,
            (int32_t*)gather_indx, (int32_t*)scatter_indx, (float*)gate_scal,
            n_gates, n_wg_s2, cnt_shift, has_map2, nt_scatter,
            bm1_log2, fold1, max_t1, bm2_log2, fold2, max_t2
        );
    }
}
