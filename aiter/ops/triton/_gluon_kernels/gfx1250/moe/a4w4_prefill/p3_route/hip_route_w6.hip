// SPDX-License-Identifier: MIT
// Phase 3 Wave 6: Wave-Balanced Interleaved SplitGrid (tunable n_q_wgs!) + 64-bit SWAR ColScan
//                 + 64-Thr/128-Thr High-Occupancy Place&Map (QPT=1/2/4, 1-Barrier 2-Wave Scan, Direct PidMap)
//                 + 256-Thr Fast Direct-2K (M=512 winner!)
// Target: Kimi-K3.1-Pro on AMD MI455X (gfx1250, 256 CUs, wave32, E=896, K=16, H=3584, MXFP4 RoundUp)

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

static constexpr int E_TOT = 896;
static constexpr int E_PAD = 1024;
static constexpr int K_ACT = 16;
static constexpr int H_DIM = 3584;
static constexpr int H_Q_BYTES = H_DIM / 2;   // 1792
static constexpr int H_S_BYTES = H_DIM / 32;  // 112
static constexpr float LOG2E = 1.4426950408889634f;
static constexpr float INV_6 = 1.0f / 6.0f;
static constexpr float AMAX_FLOOR = 1e-10f;

using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
using v2u32_t = uint32_t __attribute__((ext_vector_type(2)));
using v2i32_t = int32_t __attribute__((ext_vector_type(2)));
using v4i32_t = int32_t __attribute__((ext_vector_type(4)));

template <typename T> struct TypeTag { using type = T; };

// ---------------------------------------------------------------------------
// Wave32 Bitonic Sort & Scan Primitives (zero LDS)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor(lo, mask, 32);
    hi = __shfl_xor(hi, mask, 32);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t shfl_up_u64(uint64_t v, int delta) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_up(lo, delta, 32);
    hi = __shfl_up(hi, delta, 32);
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

__device__ __forceinline__ uint64_t wave32_incl_scan_u64(uint64_t v, int lane) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint64_t up = shfl_up_u64(v, d);
        if (lane >= d) v += up;
    }
    return v;
}

// 1-BARRIER 64-thread (2-wave!) exclusive scan!
__device__ __forceinline__ void block64_excl_scan_1bar(
    int val, int tid, int* __restrict__ s_w2, int& excl_out, int& total_out
) {
    const int lane = tid & 31;
    const int wave = tid >> 5;
    int incl = wave32_incl_scan_i32(val, lane);
    if (lane == 31) s_w2[wave] = incl;
    __syncthreads();
    int w0 = s_w2[0];
    int w1 = s_w2[1];
    excl_out = (wave ? w0 : 0) + incl - val;
    total_out = w0 + w1;
}

// 1-BARRIER 128-thread (4-wave!) exclusive scan!
__device__ __forceinline__ void block128_excl_scan_1bar(
    int val, int tid, int* __restrict__ s_w4, int& excl_out, int& total_out
) {
    const int lane = tid & 31;
    const int wave = tid >> 5;
    int incl = wave32_incl_scan_i32(val, lane);
    if (lane == 31) s_w4[wave] = incl;
    __syncthreads();
    int w0 = s_w4[0];
    int w1 = s_w4[1];
    int w2 = s_w4[2];
    int w3 = s_w4[3];
    int w_pre = (wave >= 1 ? w0 : 0) + (wave >= 2 ? w1 : 0) + (wave >= 3 ? w2 : 0);
    excl_out = w_pre + incl - val;
    total_out = w0 + w1 + w2 + w3;
}

// 2-BARRIER 256-thread (8-wave) exclusive scan using s_w8[8]
__device__ __forceinline__ void block256_excl_scan(
    int val, int tid, int* __restrict__ s_w8, int& excl_out, int& total_out
) {
    const int lane = tid & 31;
    const int wave = tid >> 5;
    int incl = wave32_incl_scan_i32(val, lane);
    if (lane == 31) s_w8[wave] = incl;
    __syncthreads();
    if (wave == 0) {
        int wt = (lane < 8) ? s_w8[lane] : 0;
        int wi = wave32_incl_scan_i32(wt, lane);
        if (lane < 8) s_w8[lane] = wi;
    }
    __syncthreads();
    int w_pre = (wave > 0) ? s_w8[wave - 1] : 0;
    excl_out = w_pre + incl - val;
    total_out = s_w8[7];
}

__device__ __forceinline__ uint64_t unpack4u8_to_4u16(uint32_t w) {
    uint64_t lo = static_cast<uint64_t>(w & 0x000000FFu) | (static_cast<uint64_t>(w & 0x0000FF00u) << 8);
    uint64_t hi = static_cast<uint64_t>((w >> 16) & 0xFFu) | (static_cast<uint64_t>(w >> 24) << 16);
    return lo | (hi << 32);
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

// ---------------------------------------------------------------------------
// Full-Unroll Hardware MXFP4 Quantization (21 VGPRs, 16 waves/SIMD)
// ---------------------------------------------------------------------------

template <bool NT_LOAD>
__device__ __forceinline__ void quant_row_mxfp4_unroll(
    const uint16_t* __restrict__ h_row,
    uint8_t* __restrict__ hq_row,
    uint8_t* __restrict__ hs_row,
    int lane
) {
    const v4u32_t* h4 = reinterpret_cast<const v4u32_t*>(h_row);
    uint32_t* hq32 = reinterpret_cast<uint32_t*>(hq_row);
    uint64_t* hs64 = reinterpret_cast<uint64_t*>(hs_row);

    auto load_h4 = [&](int idx) -> v4u32_t {
        if constexpr (NT_LOAD) {
            return __builtin_nontemporal_load(h4 + idx);
        } else {
            return h4[idx];
        }
    };

    v4u32_t cur = load_h4(lane);
    #pragma unroll
    for (int it = 0; it < 14; ++it) {
        v4u32_t nxt;
        if (it + 1 < 14) {
            nxt = load_h4((it + 1) * 32 + lane);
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

        hq32[it * 32 + lane] = pk;
        uint32_t e_b = e8 & 0xFFu;
        uint32_t p2 = e_b | (__shfl_xor(e_b, 4, 32) << 8);
        uint32_t p4 = p2 | (__shfl_xor(p2, 8, 32) << 16);
        uint32_t p4_hi = __shfl_xor(p4, 16, 32);
        if (lane == 0) {
            hs64[it] = (static_cast<uint64_t>(p4_hi) << 32) | static_cast<uint64_t>(p4);
        }
        cur = nxt;
    }
}

// ---------------------------------------------------------------------------
// Single-Row Wave32 Top-16 Core (exact FP32 sigmoid+bias+low-ID ties, 0 spills!)
// ---------------------------------------------------------------------------

template <int TREE>
__device__ __forceinline__ int topk_one_row_wave32_core(
    int row,
    int wave,
    int lane,
    const float* __restrict__ logits,
    int stride_x,
    const float* __restrict__ s_bias,
    uint16_t (*s_cand)[64],
    float& wn_out
) {
    const float* x_row = logits + static_cast<int64_t>(row) * stride_x;
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const float4* sb4 = reinterpret_cast<const float4*>(s_bias);

    float va[28];
    float lmax = -INFINITY;

    #pragma unroll
    for (int g = 0; g < 7; ++g) {
        const int idx4 = g * 32 + lane;
        float4 xv = x4[idx4];
        float4 bv = sb4[idx4];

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

// ---------------------------------------------------------------------------
// KERNEL 1: WAVE-BALANCED INTERLEAVED SPLIT-GRID TopK+Packed-IRW || Strided Quant!
//   Decouples n_q_wgs from n_blk!
//   - At M=7147: CB=32 (224 TopK) + 32 Quant = EXACT 256 WGs (1.00 single wave!)
//   - At M=7770/8192: CB=64 (122/128 TopK) + 128 Quant = EXACT 250/256 WGs (1.00 wave!)
//   - At M=16384: CB=64 (256 TopK) + 64/128 Quant INTERLEAVED -> ALU overlaps HBM!
// ---------------------------------------------------------------------------

template <int CB, int TREE>
__device__ __forceinline__ void topk_cnt_block_packed_impl(
    int blk, int tid,
    const float* __restrict__ logits, int stride_x, const float* __restrict__ bias,
    uint2* __restrict__ irw_out, uint8_t* __restrict__ cnt_buf, int T
) {
    constexpr int WAVES = (CB <= 32) ? CB : 32;
    constexpr int RPW = CB / WAVES;
    constexpr int BLOCK_THREADS = WAVES * 32;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_bias[E_TOT];
    __shared__ uint32_t s_mask[RPW][E_PAD];
    __shared__ uint16_t s_cand[WAVES][64];
    __shared__ uint16_t s_wc4[(RPW == 4) ? (4 * 32 * 16) : 1];
    __shared__ float s_wn4[(RPW == 4) ? (4 * 32 * 16) : 1];

    #pragma unroll
    for (int i = tid; i < E_TOT / 4; i += BLOCK_THREADS) {
        reinterpret_cast<float4*>(s_bias)[i] = reinterpret_cast<const float4*>(bias)[i];
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        #pragma unroll
        for (int i = tid; i < E_PAD; i += BLOCK_THREADS) {
            s_mask[r][i] = 0u;
        }
    }
    __syncthreads();

    int wc0 = 0, wc1 = 0;
    float wn0 = 0.0f, wn1 = 0.0f;
    bool vg0 = false, vg1 = false;

    #pragma clang loop unroll(disable)
    for (int r = 0; r < RPW; ++r) {
        const int row = blk * CB + r * WAVES + wave;
        int bias_off = 0;
        if constexpr (RPW > 1) {
            asm volatile("" : "+s"(bias_off));
        }
        int wc = 0;
        float wn = 0.0f;
        bool vg = false;
        if (row < T) {
            wc = topk_one_row_wave32_core<TREE>(
                row, wave, lane, logits, stride_x, s_bias + bias_off, s_cand, wn
            );
            if (lane < K_ACT) {
                vg = true;
                atomicOr(&s_mask[r][wc], 1u << wave);
            }
        }
        if constexpr (RPW == 1) {
            wc0 = wc; wn0 = wn; vg0 = vg;
        } else if constexpr (RPW == 2) {
            if (r == 0) { wc0 = wc; wn0 = wn; vg0 = vg; }
            else        { wc1 = wc; wn1 = wn; vg1 = vg; }
        } else {
            if (lane < K_ACT) {
                int slot = (r * 32 + wave) * 16 + lane;
                s_wc4[slot] = static_cast<uint16_t>(wc);
                s_wn4[slot] = wn;
            }
        }
    }
    __syncthreads();

    uint8_t* dst_cnt = cnt_buf + static_cast<int64_t>(blk) * E_PAD;
    #pragma unroll
    for (int e = tid; e < E_PAD; e += BLOCK_THREADS) {
        int tot_c = 0;
        #pragma unroll
        for (int r = 0; r < RPW; ++r) {
            tot_c += __popc(s_mask[r][e]);
        }
        dst_cnt[e] = static_cast<uint8_t>(tot_c);
    }

    const uint32_t low_bits = (1u << wave) - 1u;
    if constexpr (RPW == 1) {
        if (vg0) {
            int rk = __popc(s_mask[0][wc0] & low_bits);
            const int row = blk * CB + wave;
            uint32_t id_rk = static_cast<uint32_t>(wc0) | (static_cast<uint32_t>(rk) << 16);
            irw_out[static_cast<int64_t>(row) * K_ACT + lane] = make_uint2(id_rk, __float_as_uint(wn0));
        }
    } else if constexpr (RPW == 2) {
        if (vg0) {
            int rk = __popc(s_mask[0][wc0] & low_bits);
            const int row = blk * CB + wave;
            uint32_t id_rk = static_cast<uint32_t>(wc0) | (static_cast<uint32_t>(rk) << 16);
            irw_out[static_cast<int64_t>(row) * K_ACT + lane] = make_uint2(id_rk, __float_as_uint(wn0));
        }
        if (vg1) {
            int rk = __popc(s_mask[0][wc1]) + __popc(s_mask[1][wc1] & low_bits);
            const int row = blk * CB + WAVES + wave;
            uint32_t id_rk = static_cast<uint32_t>(wc1) | (static_cast<uint32_t>(rk) << 16);
            irw_out[static_cast<int64_t>(row) * K_ACT + lane] = make_uint2(id_rk, __float_as_uint(wn1));
        }
    } else {
        if (lane < K_ACT) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = blk * CB + r * 32 + wave;
                if (row < T) {
                    int slot = (r * 32 + wave) * 16 + lane;
                    int wc = static_cast<int>(s_wc4[slot]);
                    float wn = s_wn4[slot];
                    int rk = __popc(s_mask[r][wc] & low_bits);
                    if (r >= 1) rk += __popc(s_mask[0][wc]);
                    if (r >= 2) rk += __popc(s_mask[1][wc]);
                    if (r >= 3) rk += __popc(s_mask[2][wc]);
                    uint32_t id_rk = static_cast<uint32_t>(wc) | (static_cast<uint32_t>(rk) << 16);
                    irw_out[static_cast<int64_t>(row) * K_ACT + lane] = make_uint2(id_rk, __float_as_uint(wn));
                }
            }
        }
    }
}

template <int CB, int TREE>
__global__ __launch_bounds__((CB <= 32 ? CB : 32) * 32) void k_w6_topk_cnt(
    const float* __restrict__ logits, int stride_x, const float* __restrict__ bias,
    uint2* __restrict__ irw_out, uint8_t* __restrict__ cnt_buf, int T
) {
    topk_cnt_block_packed_impl<CB, TREE>(blockIdx.x, threadIdx.x, logits, stride_x, bias, irw_out, cnt_buf, T);
}

template <int CB, int TREE, bool INTERLEAVE>
__global__ __launch_bounds__((CB <= 32 ? CB : 32) * 32) void k_w6_splitgrid(
    const float* __restrict__ logits, int stride_x, const float* __restrict__ bias,
    const uint16_t* __restrict__ hidden, int stride_h,
    uint2* __restrict__ irw_out, uint8_t* __restrict__ cnt_buf,
    uint8_t* __restrict__ hidden_q, uint8_t* __restrict__ hidden_s,
    int T, int n_blk, int n_q_wgs
) {
    constexpr int WAVES = (CB <= 32) ? CB : 32;
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;

    bool is_q = false;
    int idx = pid;
    if constexpr (INTERLEAVE) {
        if (n_q_wgs > 0 && n_q_wgs <= n_blk) {
            const int stride = (n_blk / n_q_wgs) + 1;
            const int pair_lim = n_q_wgs * stride;
            if (pid < pair_lim) {
                const int grp = pid / stride;
                const int rem = pid - grp * stride;
                if (rem == stride - 1) {
                    is_q = true;
                    idx = grp;
                } else {
                    idx = grp * (stride - 1) + rem;
                }
            } else {
                idx = pid - n_q_wgs;
            }
        } else {
            is_q = (pid >= n_blk);
            idx = is_q ? (pid - n_blk) : pid;
        }
    } else {
        is_q = (pid >= n_blk);
        idx = is_q ? (pid - n_blk) : pid;
    }

    if (is_q) {
        const int wave = tid >> 5;
        const int lane = tid & 31;
        const int step = n_q_wgs * WAVES;
        for (int row = idx * WAVES + wave; row < T; row += step) {
            quant_row_mxfp4_unroll<true>(
                hidden + static_cast<int64_t>(row) * stride_h,
                hidden_q + static_cast<int64_t>(row) * H_Q_BYTES,
                hidden_s + static_cast<int64_t>(row) * H_S_BYTES,
                lane
            );
        }
        return;
    }
    topk_cnt_block_packed_impl<CB, TREE>(idx, tid, logits, stride_x, bias, irw_out, cnt_buf, T);
}

// ---------------------------------------------------------------------------
// KERNEL 2: 64-BIT SWAR PARALLEL COLUMN SCAN (224-WG & 112-WG -> 7.0 us @ M7147/M16384!)
// ---------------------------------------------------------------------------

template <int THREADS, int RPT>
__global__ __launch_bounds__(THREADS) void k_w6_colscan_224wg_swar(
    const uint8_t* __restrict__ cnt_buf,
    uint16_t* __restrict__ base_buf,
    int* __restrict__ hist_out,
    int n_blk
) {
    constexpr int NWAVES = THREADS / 32;
    const int e4 = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint32_t* cnt4 = reinterpret_cast<const uint32_t*>(cnt_buf);
    uint64_t* base4 = reinterpret_cast<uint64_t*>(base_buf);

    uint64_t v_reg[RPT];
    uint64_t t_sum = 0ULL;
    #pragma unroll
    for (int i = 0; i < RPT; ++i) {
        int b = tid * RPT + i;
        uint64_t v = (b < n_blk) ? unpack4u8_to_4u16(cnt4[b * (E_PAD / 4) + e4]) : 0ULL;
        v_reg[i] = v;
        t_sum += v;
    }

    uint64_t incl = wave32_incl_scan_u64(t_sum, lane);
    __shared__ uint64_t s_w[NWAVES];
    if (lane == 31) s_w[wave] = incl;
    __syncthreads();

    uint64_t w_pre = 0ULL, tot = 0ULL;
    #pragma unroll
    for (int w = 0; w < NWAVES; ++w) {
        uint64_t sw = s_w[w];
        if (w < wave) w_pre += sw;
        tot += sw;
    }

    uint64_t acc = w_pre + incl - t_sum;
    #pragma unroll
    for (int i = 0; i < RPT; ++i) {
        int b = tid * RPT + i;
        if (b < n_blk) {
            base4[b * (E_PAD / 4) + e4] = acc;
            acc += v_reg[i];
        }
    }

    if (tid == 0) {
        reinterpret_cast<int4*>(hist_out)[e4] = make_int4(
            static_cast<int>(tot & 0xFFFFu),
            static_cast<int>((tot >> 16) & 0xFFFFu),
            static_cast<int>((tot >> 32) & 0xFFFFu),
            static_cast<int>((tot >> 48) & 0xFFFFu)
        );
    }
}

__global__ __launch_bounds__(256) void k_w6_colscan_224wg_gen(
    const uint8_t* __restrict__ cnt_buf,
    uint16_t* __restrict__ base_buf,
    int* __restrict__ hist_out,
    int n_blk
) {
    const int e4 = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const uint32_t* cnt4 = reinterpret_cast<const uint32_t*>(cnt_buf);
    uint64_t* base4 = reinterpret_cast<uint64_t*>(base_buf);

    const int rpc = (n_blk + 255) >> 8;
    const int b_lo = tid * rpc;
    const int b_hi = (b_lo + rpc < n_blk) ? (b_lo + rpc) : n_blk;
    uint64_t t_sum = 0ULL;
    for (int b = b_lo; b < b_hi; ++b) {
        t_sum += unpack4u8_to_4u16(cnt4[b * (E_PAD / 4) + e4]);
    }
    uint64_t incl = wave32_incl_scan_u64(t_sum, lane);
    __shared__ uint64_t s_w[8];
    if (lane == 31) s_w[wave] = incl;
    __syncthreads();
    uint64_t w_pre = 0ULL, tot = 0ULL;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint64_t sw = s_w[w];
        if (w < wave) w_pre += sw;
        tot += sw;
    }
    uint64_t acc = w_pre + incl - t_sum;
    for (int b = b_lo; b < b_hi; ++b) {
        base4[b * (E_PAD / 4) + e4] = acc;
        acc += unpack4u8_to_4u16(cnt4[b * (E_PAD / 4) + e4]);
    }
    if (tid == 0) {
        reinterpret_cast<int4*>(hist_out)[e4] = make_int4(
            static_cast<int>(tot & 0xFFFFu),
            static_cast<int>((tot >> 16) & 0xFFFFu),
            static_cast<int>((tot >> 32) & 0xFFFFu),
            static_cast<int>((tot >> 48) & 0xFFFFu)
        );
    }
}

template <int RPT>
__global__ __launch_bounds__(256) void k_w6_colscan_112wg_swar(
    const uint8_t* __restrict__ cnt_buf,
    uint16_t* __restrict__ base_buf,
    int* __restrict__ hist_out,
    int n_blk
) {
    const int tid = threadIdx.x;
    const int half = tid >> 7;
    const int rslot = tid & 127;
    const int wave4 = rslot >> 5;
    const int lane = rslot & 31;
    const int e4 = blockIdx.x * 2 + half;

    const uint32_t* cnt4 = reinterpret_cast<const uint32_t*>(cnt_buf);
    uint64_t* base4 = reinterpret_cast<uint64_t*>(base_buf);

    uint64_t v_reg[RPT];
    uint64_t t_sum = 0ULL;
    #pragma unroll
    for (int i = 0; i < RPT; ++i) {
        int b = rslot * RPT + i;
        uint64_t v = (b < n_blk) ? unpack4u8_to_4u16(cnt4[b * (E_PAD / 4) + e4]) : 0ULL;
        v_reg[i] = v;
        t_sum += v;
    }
    uint64_t incl = wave32_incl_scan_u64(t_sum, lane);
    __shared__ uint64_t s_w[2][4];
    if (lane == 31) s_w[half][wave4] = incl;
    __syncthreads();
    uint64_t w_pre = 0ULL, tot = 0ULL;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint64_t sw = s_w[half][w];
        if (w < wave4) w_pre += sw;
        tot += sw;
    }
    uint64_t acc = w_pre + incl - t_sum;
    #pragma unroll
    for (int i = 0; i < RPT; ++i) {
        int b = rslot * RPT + i;
        if (b < n_blk) {
            base4[b * (E_PAD / 4) + e4] = acc;
            acc += v_reg[i];
        }
    }
    if (rslot == 0) {
        reinterpret_cast<int4*>(hist_out)[e4] = make_int4(
            static_cast<int>(tot & 0xFFFFu),
            static_cast<int>((tot >> 16) & 0xFFFFu),
            static_cast<int>((tot >> 32) & 0xFFFFu),
            static_cast<int>((tot >> 48) & 0xFFFFu)
        );
    }
}

// ---------------------------------------------------------------------------
// KERNEL 3A: 128-Thread Place&Map (QPT = 1 -> 128 gates/WG OR QPT = 2 -> 256 gates/WG)
// ---------------------------------------------------------------------------

template <int CB, typename IdxT, bool HAS_MAP2, int QPT, bool NT_STORE>
__global__ __launch_bounds__(128) void k_w6_place_and_map_128(
    const int* __restrict__ hist_in,
    const uint2* __restrict__ irw_in,
    const uint16_t* __restrict__ base_buf,
    int* __restrict__ offs_raw,
    int* __restrict__ offs_pad1, int* __restrict__ pid_map1,
    int* __restrict__ offs_pad2, int* __restrict__ pid_map2,
    IdxT* __restrict__ gather_indx,
    IdxT* __restrict__ scatter_indx,
    float* __restrict__ gate_scal,
    int n_gates,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2
) {
    constexpr int N_MAP1 = 4;
    constexpr int N_MAP_WGS = HAS_MAP2 ? 8 : 4;
    __shared__ int s_offs[E_TOT];
    __shared__ int s_w4[4];
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;

    int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    if (tid < 112) {
        const int4* h4 = reinterpret_cast<const int4*>(hist_in);
        int4 a = h4[tid * 2 + 0];
        int4 b = h4[tid * 2 + 1];
        c0 = a.x; c1 = a.y; c2 = a.z; c3 = a.w;
        c4 = b.x; c5 = b.y; c6 = b.z; c7 = b.w;
    }

    if (pid < N_MAP_WGS) {
        const bool is_m2 = HAS_MAP2 && (pid >= N_MAP1);
        const int m_idx = is_m2 ? (pid - N_MAP1) : pid;
        const int bm_l2 = is_m2 ? bm2_log2 : bm1_log2;
        const int ft    = is_m2 ? fold2 : fold1;
        const int max_t = is_m2 ? max_n_tiles2 : max_n_tiles1;
        int* opad = is_m2 ? offs_pad2 : offs_pad1;
        int* pmap = is_m2 ? pid_map2 : pid_map1;

        int n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0, n7 = 0;
        if (tid < 112) {
            n0 = calc_n_tiles(c0, bm_l2, ft); n1 = calc_n_tiles(c1, bm_l2, ft);
            n2 = calc_n_tiles(c2, bm_l2, ft); n3 = calc_n_tiles(c3, bm_l2, ft);
            n4 = calc_n_tiles(c4, bm_l2, ft); n5 = calc_n_tiles(c5, bm_l2, ft);
            n6 = calc_n_tiles(c6, bm_l2, ft); n7 = calc_n_tiles(c7, bm_l2, ft);
        }
        int tb = 0, tot_t = 0;
        block128_excl_scan_1bar(n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7, tid, s_w4, tb, tot_t);
        int p0 = tb, p1 = p0 + n0, p2 = p1 + n1, p3 = p2 + n2;
        int p4 = p3 + n3, p5 = p4 + n4, p6 = p5 + n5, p7 = p6 + n6;

        if (m_idx == 0) {
            if (tid < 112) {
                int4* op4 = reinterpret_cast<int4*>(opad);
                op4[tid * 2 + 0] = make_int4(p0, p1, p2, p3);
                op4[tid * 2 + 1] = make_int4(p4, p5, p6, p7);
            } else if (tid == 112) {
                opad[E_TOT] = tot_t;
            }
        }
        const int t_lo = m_idx * 28;
        if (tid >= t_lo && tid < t_lo + 28) {
            int e8 = tid * 8;
            for (int k = 0; k < n0; ++k) pmap[p0 + k] = (k << 16) | (e8 + 0);
            for (int k = 0; k < n1; ++k) pmap[p1 + k] = (k << 16) | (e8 + 1);
            for (int k = 0; k < n2; ++k) pmap[p2 + k] = (k << 16) | (e8 + 2);
            for (int k = 0; k < n3; ++k) pmap[p3 + k] = (k << 16) | (e8 + 3);
            for (int k = 0; k < n4; ++k) pmap[p4 + k] = (k << 16) | (e8 + 4);
            for (int k = 0; k < n5; ++k) pmap[p5 + k] = (k << 16) | (e8 + 5);
            for (int k = 0; k < n6; ++k) pmap[p6 + k] = (k << 16) | (e8 + 6);
            for (int k = 0; k < n7; ++k) pmap[p7 + k] = (k << 16) | (e8 + 7);
        }
        for (int t = tot_t + m_idx * 128 + tid; t < max_t; t += N_MAP1 * 128) {
            pmap[t] = -1;
        }
        return;
    }

    const int place_pid = pid - N_MAP_WGS;
    int raw_b = 0, raw_t = 0;
    block128_excl_scan_1bar(c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7, tid, s_w4, raw_b, raw_t);
    if (tid < 112) {
        int r0 = raw_b, r1 = r0 + c0, r2 = r1 + c1, r3 = r2 + c2;
        int r4 = r3 + c3, r5 = r4 + c4, r6 = r5 + c5, r7 = r6 + c6;
        int4* so4 = reinterpret_cast<int4*>(s_offs);
        so4[tid * 2 + 0] = make_int4(r0, r1, r2, r3);
        so4[tid * 2 + 1] = make_int4(r4, r5, r6, r7);
        if (place_pid == 0) {
            int4* or4 = reinterpret_cast<int4*>(offs_raw);
            or4[tid * 2 + 0] = make_int4(r0, r1, r2, r3);
            or4[tid * 2 + 1] = make_int4(r4, r5, r6, r7);
        }
    } else if (place_pid == 0 && tid == 112) {
        offs_raw[E_TOT] = n_gates;
    }
    __syncthreads();

    constexpr int G_SHIFT = (CB == 16) ? 8 : ((CB == 32) ? 9 : ((CB == 64) ? 10 : 11));
    if constexpr (QPT == 1) {
        // 128 gates/WG -> 2x more WGs (894 @ M7147, 214 @ M1707, 438 @ M3500)!
        const int q = place_pid * 128 + tid;
        if (q < n_gates) {
            uint2 v = irw_in[q];
            int blk = q >> G_SHIFT;
            int e = static_cast<int>(v.x & 0xFFFFu);
            int rk = static_cast<int>(v.x >> 16);
            int pos = s_offs[e] + static_cast<int>(base_buf[static_cast<int64_t>(blk) * E_PAD + e]) + rk;
            store_maybe_nt<NT_STORE>(scatter_indx + q, static_cast<IdxT>(pos));
            store_maybe_nt<NT_STORE>(gather_indx + pos, static_cast<IdxT>(q));
            store_maybe_nt<NT_STORE>(gate_scal + pos, __uint_as_float(v.y));
        }
    } else {
        // QPT == 2: 256 gates/WG -> 1x uint4 load = 2 gates!
        const uint4* irw4 = reinterpret_cast<const uint4*>(irw_in);
        const int q0 = place_pid * 256 + tid * 2;
        if (q0 < n_gates) {
            uint4 v = irw4[q0 >> 1];
            const int blk = q0 >> G_SHIFT;
            const uint16_t* b_row = base_buf + static_cast<int64_t>(blk) * E_PAD;
            int e0 = static_cast<int>(v.x & 0xFFFFu), rk0 = static_cast<int>(v.x >> 16);
            int e1 = static_cast<int>(v.z & 0xFFFFu), rk1 = static_cast<int>(v.z >> 16);
            int pos0 = s_offs[e0] + static_cast<int>(b_row[e0]) + rk0;
            int pos1 = s_offs[e1] + static_cast<int>(b_row[e1]) + rk1;
            if constexpr (sizeof(IdxT) == 2) {
                uint32_t pk = static_cast<uint32_t>(static_cast<uint16_t>(pos0)) |
                              (static_cast<uint32_t>(static_cast<uint16_t>(pos1)) << 16);
                store_maybe_nt<NT_STORE>(reinterpret_cast<uint32_t*>(scatter_indx) + (q0 >> 1), pk);
            } else {
                v2i32_t v2 = {pos0, pos1};
                store_maybe_nt<NT_STORE>(reinterpret_cast<v2i32_t*>(scatter_indx) + (q0 >> 1), v2);
            }
            store_maybe_nt<NT_STORE>(gather_indx + pos0, static_cast<IdxT>(q0));
            store_maybe_nt<NT_STORE>(gather_indx + pos1, static_cast<IdxT>(q0 + 1));
            store_maybe_nt<NT_STORE>(gate_scal + pos0, __uint_as_float(v.y));
            store_maybe_nt<NT_STORE>(gate_scal + pos1, __uint_as_float(v.w));
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL 3B: 64-Thread (2-Wave!) Ultra-High-Occupancy Place&Map!
//   2x more WGs/CU hiding random Base/scatter latency, 2-wave 1-barrier Hist scan!
//   QPT=2 -> 128 gates/WG (894 WGs @ M7147, 214 @ M1707, 438 @ M3500)
//   QPT=4 -> 256 gates/WG (447 WGs @ M7147, 1024 @ M16384)
// ---------------------------------------------------------------------------

template <int CB, typename IdxT, bool HAS_MAP2, int QPT, bool NT_STORE>
__global__ __launch_bounds__(64) void k_w6_place_and_map_64(
    const int* __restrict__ hist_in,
    const uint2* __restrict__ irw_in,
    const uint16_t* __restrict__ base_buf,
    int* __restrict__ offs_raw,
    int* __restrict__ offs_pad1, int* __restrict__ pid_map1,
    int* __restrict__ offs_pad2, int* __restrict__ pid_map2,
    IdxT* __restrict__ gather_indx,
    IdxT* __restrict__ scatter_indx,
    float* __restrict__ gate_scal,
    int n_gates,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2
) {
    constexpr int N_MAP1 = 4;
    constexpr int N_MAP_WGS = HAS_MAP2 ? 8 : 4;
    __shared__ int s_offs[E_TOT];
    __shared__ int s_w2[2];
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;

    // 56 threads load 4 x int4 = 16 experts/thread (56 * 16 = 896)!
    int c[16];
    int c_sum = 0;
    if (tid < 56) {
        const int4* h4 = reinterpret_cast<const int4*>(hist_in);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int4 v = h4[tid * 4 + j];
            c[j * 4 + 0] = v.x; c[j * 4 + 1] = v.y; c[j * 4 + 2] = v.z; c[j * 4 + 3] = v.w;
            c_sum += v.x + v.y + v.z + v.w;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) c[j] = 0;
    }

    if (pid < N_MAP_WGS) {
        const bool is_m2 = HAS_MAP2 && (pid >= N_MAP1);
        const int m_idx = is_m2 ? (pid - N_MAP1) : pid;
        const int bm_l2 = is_m2 ? bm2_log2 : bm1_log2;
        const int ft    = is_m2 ? fold2 : fold1;
        const int max_t = is_m2 ? max_n_tiles2 : max_n_tiles1;
        int* opad = is_m2 ? offs_pad2 : offs_pad1;
        int* pmap = is_m2 ? pid_map2 : pid_map1;

        int nt[16];
        int nt_sum = 0;
        if (tid < 56) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                nt[j] = calc_n_tiles(c[j], bm_l2, ft);
                nt_sum += nt[j];
            }
        }
        int tb = 0, tot_t = 0;
        block64_excl_scan_1bar(nt_sum, tid, s_w2, tb, tot_t);

        if (m_idx == 0) {
            if (tid < 56) {
                int4* op4 = reinterpret_cast<int4*>(opad);
                int acc = tb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int p0 = acc; acc += nt[j * 4 + 0];
                    int p1 = acc; acc += nt[j * 4 + 1];
                    int p2 = acc; acc += nt[j * 4 + 2];
                    int p3 = acc; acc += nt[j * 4 + 3];
                    op4[tid * 4 + j] = make_int4(p0, p1, p2, p3);
                }
            } else if (tid == 56) {
                opad[E_TOT] = tot_t;
            }
        }
        const int t_lo = m_idx * 14;
        if (tid >= t_lo && tid < t_lo + 14) {
            int acc = tb;
            int e16 = tid * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                for (int k = 0; k < nt[j]; ++k) pmap[acc + k] = (k << 16) | (e16 + j);
                acc += nt[j];
            }
        }
        for (int t = tot_t + m_idx * 64 + tid; t < max_t; t += N_MAP1 * 64) {
            pmap[t] = -1;
        }
        return;
    }

    const int place_pid = pid - N_MAP_WGS;
    int raw_b = 0, raw_t = 0;
    block64_excl_scan_1bar(c_sum, tid, s_w2, raw_b, raw_t);
    if (tid < 56) {
        int4* so4 = reinterpret_cast<int4*>(s_offs);
        int4* or4 = reinterpret_cast<int4*>(offs_raw);
        int acc = raw_b;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r0 = acc; acc += c[j * 4 + 0];
            int r1 = acc; acc += c[j * 4 + 1];
            int r2 = acc; acc += c[j * 4 + 2];
            int r3 = acc; acc += c[j * 4 + 3];
            int4 rv = make_int4(r0, r1, r2, r3);
            so4[tid * 4 + j] = rv;
            if (place_pid == 0) or4[tid * 4 + j] = rv;
        }
    } else if (place_pid == 0 && tid == 56) {
        offs_raw[E_TOT] = n_gates;
    }
    __syncthreads();

    constexpr int G_SHIFT = (CB == 16) ? 8 : ((CB == 32) ? 9 : ((CB == 64) ? 10 : 11));
    const uint4* irw4 = reinterpret_cast<const uint4*>(irw_in);
    if constexpr (QPT == 2) {
        const int q0 = place_pid * 128 + tid * 2;
        if (q0 < n_gates) {
            uint4 v = irw4[q0 >> 1];
            const int blk = q0 >> G_SHIFT;
            const uint16_t* b_row = base_buf + static_cast<int64_t>(blk) * E_PAD;
            int e0 = static_cast<int>(v.x & 0xFFFFu), rk0 = static_cast<int>(v.x >> 16);
            int e1 = static_cast<int>(v.z & 0xFFFFu), rk1 = static_cast<int>(v.z >> 16);
            int pos0 = s_offs[e0] + static_cast<int>(b_row[e0]) + rk0;
            int pos1 = s_offs[e1] + static_cast<int>(b_row[e1]) + rk1;
            if constexpr (sizeof(IdxT) == 2) {
                uint32_t pk = static_cast<uint32_t>(static_cast<uint16_t>(pos0)) |
                              (static_cast<uint32_t>(static_cast<uint16_t>(pos1)) << 16);
                store_maybe_nt<NT_STORE>(reinterpret_cast<uint32_t*>(scatter_indx) + (q0 >> 1), pk);
            } else {
                v2i32_t v2 = {pos0, pos1};
                store_maybe_nt<NT_STORE>(reinterpret_cast<v2i32_t*>(scatter_indx) + (q0 >> 1), v2);
            }
            store_maybe_nt<NT_STORE>(gather_indx + pos0, static_cast<IdxT>(q0));
            store_maybe_nt<NT_STORE>(gather_indx + pos1, static_cast<IdxT>(q0 + 1));
            store_maybe_nt<NT_STORE>(gate_scal + pos0, __uint_as_float(v.y));
            store_maybe_nt<NT_STORE>(gate_scal + pos1, __uint_as_float(v.w));
        }
    } else {
        const int q0 = place_pid * 256 + tid * 4;
        if (q0 < n_gates) {
            uint4 va = irw4[(q0 >> 1) + 0];
            uint4 vb = irw4[(q0 >> 1) + 1];
            const int blk = q0 >> G_SHIFT;
            const uint16_t* b_row = base_buf + static_cast<int64_t>(blk) * E_PAD;
            int e0 = static_cast<int>(va.x & 0xFFFFu), rk0 = static_cast<int>(va.x >> 16);
            int e1 = static_cast<int>(va.z & 0xFFFFu), rk1 = static_cast<int>(va.z >> 16);
            int e2 = static_cast<int>(vb.x & 0xFFFFu), rk2 = static_cast<int>(vb.x >> 16);
            int e3 = static_cast<int>(vb.z & 0xFFFFu), rk3 = static_cast<int>(vb.z >> 16);
            int pos0 = s_offs[e0] + static_cast<int>(b_row[e0]) + rk0;
            int pos1 = s_offs[e1] + static_cast<int>(b_row[e1]) + rk1;
            int pos2 = s_offs[e2] + static_cast<int>(b_row[e2]) + rk2;
            int pos3 = s_offs[e3] + static_cast<int>(b_row[e3]) + rk3;
            if constexpr (sizeof(IdxT) == 2) {
                uint32_t pk0 = static_cast<uint32_t>(static_cast<uint16_t>(pos0)) |
                               (static_cast<uint32_t>(static_cast<uint16_t>(pos1)) << 16);
                uint32_t pk1 = static_cast<uint32_t>(static_cast<uint16_t>(pos2)) |
                               (static_cast<uint32_t>(static_cast<uint16_t>(pos3)) << 16);
                v2u32_t vu2 = {pk0, pk1};
                store_maybe_nt<NT_STORE>(reinterpret_cast<v2u32_t*>(scatter_indx) + (q0 >> 2), vu2);
            } else {
                v4i32_t vi4 = {pos0, pos1, pos2, pos3};
                store_maybe_nt<NT_STORE>(reinterpret_cast<v4i32_t*>(scatter_indx) + (q0 >> 2), vi4);
            }
            store_maybe_nt<NT_STORE>(gather_indx + pos0, static_cast<IdxT>(q0 + 0));
            store_maybe_nt<NT_STORE>(gather_indx + pos1, static_cast<IdxT>(q0 + 1));
            store_maybe_nt<NT_STORE>(gather_indx + pos2, static_cast<IdxT>(q0 + 2));
            store_maybe_nt<NT_STORE>(gather_indx + pos3, static_cast<IdxT>(q0 + 3));
            store_maybe_nt<NT_STORE>(gate_scal + pos0, __uint_as_float(va.y));
            store_maybe_nt<NT_STORE>(gate_scal + pos1, __uint_as_float(va.w));
            store_maybe_nt<NT_STORE>(gate_scal + pos2, __uint_as_float(vb.y));
            store_maybe_nt<NT_STORE>(gate_scal + pos3, __uint_as_float(vb.w));
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL 2-DIRECT-256 (Restores Wave 4's 19.0 us M=512 Winner + Packed IRW + Direct PidMap!)
// ---------------------------------------------------------------------------

template <int CB, typename IdxT, bool HAS_MAP2>
__global__ __launch_bounds__(256) void k_w6_direct_map_place_256(
    const uint8_t* __restrict__ cnt_buf,
    const uint2* __restrict__ irw_in,
    int* __restrict__ hist_out,
    int* __restrict__ offs_raw,
    int* __restrict__ offs_pad1, int* __restrict__ pid_map1,
    int* __restrict__ offs_pad2, int* __restrict__ pid_map2,
    IdxT* __restrict__ gather_indx,
    IdxT* __restrict__ scatter_indx,
    float* __restrict__ gate_scal,
    int n_gates, int n_blk,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2
) {
    constexpr int N_MAP1 = 4;
    constexpr int N_MAP_WGS = HAS_MAP2 ? 8 : 4;
    __shared__ int s_base[E_TOT];
    __shared__ int s_w8[8];
    const int pid = blockIdx.x;
    const int tid = threadIdx.x;
    const int my_blk = pid - N_MAP_WGS;

    // 224 threads x 4 experts (1 uint32/block — Wave 4's exact fast loop!)
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    if (tid < 224) {
        const uint32_t* cnt4 = reinterpret_cast<const uint32_t*>(cnt_buf);
        const int b_mid = (my_blk <= 0) ? 0 : ((my_blk < n_blk) ? my_blk : n_blk);
        for (int b = 0; b < b_mid; ++b) {
            uint32_t w = cnt4[b * (E_PAD / 4) + tid];
            p0 += static_cast<int>(w & 0xFFu);
            p1 += static_cast<int>((w >> 8) & 0xFFu);
            p2 += static_cast<int>((w >> 16) & 0xFFu);
            p3 += static_cast<int>(w >> 24);
        }
        c0 = p0; c1 = p1; c2 = p2; c3 = p3;
        for (int b = b_mid; b < n_blk; ++b) {
            uint32_t w = cnt4[b * (E_PAD / 4) + tid];
            c0 += static_cast<int>(w & 0xFFu);
            c1 += static_cast<int>((w >> 8) & 0xFFu);
            c2 += static_cast<int>((w >> 16) & 0xFFu);
            c3 += static_cast<int>(w >> 24);
        }
    }

    if (pid < N_MAP_WGS) {
        const bool is_m2 = HAS_MAP2 && (pid >= N_MAP1);
        const int m_idx = is_m2 ? (pid - N_MAP1) : pid;
        const int bm_l2 = is_m2 ? bm2_log2 : bm1_log2;
        const int ft    = is_m2 ? fold2 : fold1;
        const int max_t = is_m2 ? max_n_tiles2 : max_n_tiles1;
        int* opad = is_m2 ? offs_pad2 : offs_pad1;
        int* pmap = is_m2 ? pid_map2 : pid_map1;

        if (pid == 0 && tid < 224) {
            reinterpret_cast<int4*>(hist_out)[tid] = make_int4(c0, c1, c2, c3);
        }
        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
        if (tid < 224) {
            n0 = calc_n_tiles(c0, bm_l2, ft); n1 = calc_n_tiles(c1, bm_l2, ft);
            n2 = calc_n_tiles(c2, bm_l2, ft); n3 = calc_n_tiles(c3, bm_l2, ft);
        }
        int tb = 0, tot_t = 0;
        block256_excl_scan(n0 + n1 + n2 + n3, tid, s_w8, tb, tot_t);
        int q0 = tb, q1 = q0 + n0, q2 = q1 + n1, q3 = q2 + n2;

        if (m_idx == 0) {
            if (tid < 224) reinterpret_cast<int4*>(opad)[tid] = make_int4(q0, q1, q2, q3);
            else if (tid == 224) opad[E_TOT] = tot_t;
        }
        const int t_lo = m_idx * 56;
        if (tid >= t_lo && tid < t_lo + 56) {
            int e4 = tid * 4;
            for (int k = 0; k < n0; ++k) pmap[q0 + k] = (k << 16) | (e4 + 0);
            for (int k = 0; k < n1; ++k) pmap[q1 + k] = (k << 16) | (e4 + 1);
            for (int k = 0; k < n2; ++k) pmap[q2 + k] = (k << 16) | (e4 + 2);
            for (int k = 0; k < n3; ++k) pmap[q3 + k] = (k << 16) | (e4 + 3);
        }
        for (int t = tot_t + m_idx * 256 + tid; t < max_t; t += N_MAP1 * 256) {
            pmap[t] = -1;
        }
        return;
    }

    int raw_b = 0, raw_t = 0;
    block256_excl_scan(c0 + c1 + c2 + c3, tid, s_w8, raw_b, raw_t);
    if (tid < 224) {
        int r0 = raw_b, r1 = r0 + c0, r2 = r1 + c1, r3 = r2 + c2;
        if (my_blk == 0) reinterpret_cast<int4*>(offs_raw)[tid] = make_int4(r0, r1, r2, r3);
        reinterpret_cast<int4*>(s_base)[tid] = make_int4(r0 + p0, r1 + p1, r2 + p2, r3 + p3);
    } else if (my_blk == 0 && tid == 224) {
        offs_raw[E_TOT] = n_gates;
    }
    __syncthreads();

    constexpr int G_BLK = CB * K_ACT;
    const int q_base = my_blk * G_BLK;
    const uint4* irw4 = reinterpret_cast<const uint4*>(irw_in);
    #pragma unroll
    for (int off = 0; off < G_BLK; off += 512) {
        int local_q = off + tid * 2;
        if (local_q < G_BLK) {
            int q0 = q_base + local_q;
            if (q0 < n_gates) {
                uint4 v = irw4[q0 >> 1];
                int e0 = static_cast<int>(v.x & 0xFFFFu), rk0 = static_cast<int>(v.x >> 16);
                int e1 = static_cast<int>(v.z & 0xFFFFu), rk1 = static_cast<int>(v.z >> 16);
                int pos0 = s_base[e0] + rk0;
                int pos1 = s_base[e1] + rk1;
                if constexpr (sizeof(IdxT) == 2) {
                    uint32_t pk = static_cast<uint32_t>(static_cast<uint16_t>(pos0)) |
                                  (static_cast<uint32_t>(static_cast<uint16_t>(pos1)) << 16);
                    reinterpret_cast<uint32_t*>(scatter_indx)[q0 >> 1] = pk;
                } else {
                    reinterpret_cast<int2*>(scatter_indx)[q0 >> 1] = make_int2(pos0, pos1);
                }
                gather_indx[pos0] = static_cast<IdxT>(q0);
                gather_indx[pos1] = static_cast<IdxT>(q0 + 1);
                gate_scal[pos0] = __uint_as_float(v.y);
                gate_scal[pos1] = __uint_as_float(v.w);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI Launch Wrappers
// ---------------------------------------------------------------------------

extern "C" {

void launch_w6_topk_cnt(
    const float* logits, int stride_x, const float* bias,
    void* irw_out, uint8_t* cnt_buf, int T, int cb, int tree, void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    auto* irw = reinterpret_cast<uint2*>(irw_out);
    auto run = [&](auto tag_cb, auto tag_tr) {
        constexpr int CB = decltype(tag_cb)::value;
        constexpr int TR = decltype(tag_tr)::value;
        constexpr int THR = (CB <= 32 ? CB : 32) * 32;
        int grid = (T + CB - 1) / CB;
        k_w6_topk_cnt<CB, TR><<<grid, THR, 0, stream>>>(logits, stride_x, bias, irw, cnt_buf, T);
    };
    auto disp = [&](auto tag_cb) {
        if (tree == 1) run(tag_cb, std::integral_constant<int, 1>{});
        else           run(tag_cb, std::integral_constant<int, 0>{});
    };
    if (cb == 16)      disp(std::integral_constant<int, 16>{});
    else if (cb == 32) disp(std::integral_constant<int, 32>{});
    else if (cb == 64) disp(std::integral_constant<int, 64>{});
    else               disp(std::integral_constant<int, 128>{});
}

void launch_w6_splitgrid(
    const float* logits, int stride_x, const float* bias,
    const uint16_t* hidden, int stride_h,
    void* irw_out, uint8_t* cnt_buf,
    uint8_t* hidden_q, uint8_t* hidden_s,
    int T, int cb, int tree, int n_q_wgs, int interleave, void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    auto* irw = reinterpret_cast<uint2*>(irw_out);
    auto run = [&](auto tag_cb, auto tag_tr, auto tag_il) {
        constexpr int CB = decltype(tag_cb)::value;
        constexpr int TR = decltype(tag_tr)::value;
        constexpr bool IL = decltype(tag_il)::value;
        constexpr int THR = (CB <= 32 ? CB : 32) * 32;
        int n_blk = (T + CB - 1) / CB;
        int q_use = (n_q_wgs > 0) ? n_q_wgs : n_blk;
        k_w6_splitgrid<CB, TR, IL><<<n_blk + q_use, THR, 0, stream>>>(
            logits, stride_x, bias, hidden, stride_h, irw, cnt_buf, hidden_q, hidden_s, T, n_blk, q_use
        );
    };
    auto d_il = [&](auto tag_cb, auto tag_tr) {
        if (interleave) run(tag_cb, tag_tr, std::true_type{});
        else            run(tag_cb, tag_tr, std::false_type{});
    };
    auto disp = [&](auto tag_cb) {
        if (tree == 1) d_il(tag_cb, std::integral_constant<int, 1>{});
        else           d_il(tag_cb, std::integral_constant<int, 0>{});
    };
    if (cb == 16)      disp(std::integral_constant<int, 16>{});
    else if (cb == 32) disp(std::integral_constant<int, 32>{});
    else if (cb == 64) disp(std::integral_constant<int, 64>{});
    else               disp(std::integral_constant<int, 128>{});
}

void launch_w6_colscan(
    const uint8_t* cnt_buf, uint16_t* base_buf, int* hist_out,
    int n_blk, int wgs, void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    if (wgs == 112) {
        if (n_blk <= 128)      k_w6_colscan_112wg_swar<1><<<112, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else if (n_blk <= 256) k_w6_colscan_112wg_swar<2><<<112, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else if (n_blk <= 512) k_w6_colscan_112wg_swar<4><<<112, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else                   k_w6_colscan_224wg_gen<<<224, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
    } else {
        if (n_blk <= 64)       k_w6_colscan_224wg_swar<64, 1><<<224, 64, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else if (n_blk <= 128) k_w6_colscan_224wg_swar<128, 1><<<224, 128, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else if (n_blk <= 256) k_w6_colscan_224wg_swar<256, 1><<<224, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else if (n_blk <= 512) k_w6_colscan_224wg_swar<256, 2><<<224, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
        else                   k_w6_colscan_224wg_gen<<<224, 256, 0, stream>>>(cnt_buf, base_buf, hist_out, n_blk);
    }
}

void launch_w6_place_and_map(
    const int* hist_in, const void* irw_in, const uint16_t* base_buf,
    int* offs_raw, int* offs_pad1, int* pid_map1,
    int* offs_pad2, int* pid_map2,
    void* gather_indx, void* scatter_indx, float* gate_scal,
    int n_gates, int cb, int is_u16, int has_map2, int p_cfg, int nt_store,
    // p_cfg: 0 = 128t/QPT2 (256g/WG), 1 = 128t/QPT1 (128g/WG), 2 = 64t/QPT2 (128g/WG), 3 = 64t/QPT4 (256g/WG)
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2,
    void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    auto* irw = reinterpret_cast<const uint2*>(irw_in);
    auto run = [&](auto tag_cb, auto tag_idx, auto tag_m2, auto tag_nt) {
        constexpr int CB = decltype(tag_cb)::value;
        using IdxT = typename decltype(tag_idx)::type;
        constexpr bool M2 = decltype(tag_m2)::value;
        constexpr bool NT = decltype(tag_nt)::value;
        constexpr int N_MAP = M2 ? 8 : 4;
        auto* gi = reinterpret_cast<IdxT*>(gather_indx);
        auto* si = reinterpret_cast<IdxT*>(scatter_indx);
        if (p_cfg == 0) {
            int n_p = (n_gates + 255) / 256;
            k_w6_place_and_map_128<CB, IdxT, M2, 2, NT><<<N_MAP + n_p, 128, 0, stream>>>(
                hist_in, irw, base_buf, offs_raw, offs_pad1, pid_map1, offs_pad2, pid_map2,
                gi, si, gate_scal, n_gates, bm1_log2, fold1, max_n_tiles1, bm2_log2, fold2, max_n_tiles2);
        } else if (p_cfg == 1) {
            int n_p = (n_gates + 127) / 128;
            k_w6_place_and_map_128<CB, IdxT, M2, 1, NT><<<N_MAP + n_p, 128, 0, stream>>>(
                hist_in, irw, base_buf, offs_raw, offs_pad1, pid_map1, offs_pad2, pid_map2,
                gi, si, gate_scal, n_gates, bm1_log2, fold1, max_n_tiles1, bm2_log2, fold2, max_n_tiles2);
        } else if (p_cfg == 2) {
            int n_p = (n_gates + 127) / 128;
            k_w6_place_and_map_64<CB, IdxT, M2, 2, NT><<<N_MAP + n_p, 64, 0, stream>>>(
                hist_in, irw, base_buf, offs_raw, offs_pad1, pid_map1, offs_pad2, pid_map2,
                gi, si, gate_scal, n_gates, bm1_log2, fold1, max_n_tiles1, bm2_log2, fold2, max_n_tiles2);
        } else {
            int n_p = (n_gates + 255) / 256;
            k_w6_place_and_map_64<CB, IdxT, M2, 4, NT><<<N_MAP + n_p, 64, 0, stream>>>(
                hist_in, irw, base_buf, offs_raw, offs_pad1, pid_map1, offs_pad2, pid_map2,
                gi, si, gate_scal, n_gates, bm1_log2, fold1, max_n_tiles1, bm2_log2, fold2, max_n_tiles2);
        }
    };
    auto d_nt = [&](auto tag_cb, auto tag_idx, auto tag_m2) {
        if (nt_store) run(tag_cb, tag_idx, tag_m2, std::true_type{});
        else          run(tag_cb, tag_idx, tag_m2, std::false_type{});
    };
    auto disp = [&](auto tag_cb) {
        if (is_u16) {
            if (has_map2) d_nt(tag_cb, TypeTag<uint16_t>{}, std::true_type{});
            else          d_nt(tag_cb, TypeTag<uint16_t>{}, std::false_type{});
        } else {
            if (has_map2) d_nt(tag_cb, TypeTag<int32_t>{}, std::true_type{});
            else          d_nt(tag_cb, TypeTag<int32_t>{}, std::false_type{});
        }
    };
    if (cb == 16)      disp(std::integral_constant<int, 16>{});
    else if (cb == 32) disp(std::integral_constant<int, 32>{});
    else if (cb == 64) disp(std::integral_constant<int, 64>{});
    else               disp(std::integral_constant<int, 128>{});
}

void launch_w6_direct_map_place_256(
    const uint8_t* cnt_buf, const void* irw_in,
    int* hist_out, int* offs_raw,
    int* offs_pad1, int* pid_map1,
    int* offs_pad2, int* pid_map2,
    void* gather_indx, void* scatter_indx, float* gate_scal,
    int n_gates, int n_blk, int cb, int is_u16, int has_map2,
    int bm1_log2, int fold1, int max_n_tiles1,
    int bm2_log2, int fold2, int max_n_tiles2,
    void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    auto* irw = reinterpret_cast<const uint2*>(irw_in);
    auto run = [&](auto tag_cb, auto tag_idx, auto tag_m2) {
        constexpr int CB = decltype(tag_cb)::value;
        using IdxT = typename decltype(tag_idx)::type;
        constexpr bool M2 = decltype(tag_m2)::value;
        constexpr int N_MAP = M2 ? 8 : 4;
        k_w6_direct_map_place_256<CB, IdxT, M2><<<N_MAP + n_blk, 256, 0, stream>>>(
            cnt_buf, irw, hist_out, offs_raw, offs_pad1, pid_map1, offs_pad2, pid_map2,
            reinterpret_cast<IdxT*>(gather_indx), reinterpret_cast<IdxT*>(scatter_indx),
            gate_scal, n_gates, n_blk, bm1_log2, fold1, max_n_tiles1, bm2_log2, fold2, max_n_tiles2
        );
    };
    auto disp = [&](auto tag_cb) {
        if (is_u16) {
            if (has_map2) run(tag_cb, TypeTag<uint16_t>{}, std::true_type{});
            else          run(tag_cb, TypeTag<uint16_t>{}, std::false_type{});
        } else {
            if (has_map2) run(tag_cb, TypeTag<int32_t>{}, std::true_type{});
            else          run(tag_cb, TypeTag<int32_t>{}, std::false_type{});
        }
    };
    if (cb == 16)      disp(std::integral_constant<int, 16>{});
    else if (cb == 32) disp(std::integral_constant<int, 32>{});
    else if (cb == 64) disp(std::integral_constant<int, 64>{});
    else               disp(std::integral_constant<int, 128>{});
}

} // extern "C"
