// SPDX-License-Identifier: MIT
// Carbon-4 gfx1250 Silicon-First Sparse MLA A8W4 Microkernels
// Target: AMD Instinct MI455X (gfx1250, Wave32, 256 CUs, 320 KiB LDS/CU)

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/amd_detail/amd_gfx1250_TDM.h>
#include <cstdint>
#include <cmath>

using i32x2   = int32_t  __attribute__((ext_vector_type(2)));
using u32x2   = uint32_t __attribute__((ext_vector_type(2)));
using i32x4   = int32_t  __attribute__((ext_vector_type(4)));
using i32x8   = int32_t  __attribute__((ext_vector_type(8)));
using i32x16  = int32_t  __attribute__((ext_vector_type(16)));
using f32x8   = float    __attribute__((ext_vector_type(8)));
using f32x16  = float    __attribute__((ext_vector_type(16)));
using v2i_lds = __attribute__((__vector_size__(2 * sizeof(int)))) int;

static constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int32_t xor16_i32(int32_t v) {
    int lane = threadIdx.x & 31;
    return __builtin_amdgcn_ds_bpermute((lane ^ 16) << 2, v);
}

__device__ __forceinline__ float xor16_f32(float v) {
    return __builtin_bit_cast(float, xor16_i32(__builtin_bit_cast(int32_t, v)));
}

// Issue 1 TDM Indirect Gather (m_gather_mode=1) of 8 rows x (ROW_DWORDS * 4B) into LDS with +16B pad
template <int ROW_DWORDS, int PAD_INTERVAL_ENC, int GLOBAL_STRIDE_DWORDS = ROW_DWORDS>
__device__ __forceinline__ void tdm_gather_8rows_padded_dg(
    const void* global_base,
    uint32_t lds_addr,
    uint32_t total_rows,
    i32x4 dg2,
    i32x4 dg3)
{
    uint64_t gaddr = reinterpret_cast<uint64_t>(global_base);
    uint32_t laddr_u = __builtin_amdgcn_readfirstlane(lds_addr);
    uint32_t td1 = __builtin_amdgcn_readfirstlane(total_rows);

    uint32_t g0_0 = 1u | (1u << 30) | (1u << 31);
    uint32_t g0_2 = static_cast<uint32_t>(gaddr);
    uint32_t g0_3 = static_cast<uint32_t>(gaddr >> 32) | (2u << 30);
    i32x4 dg0 = {(int32_t)g0_0, (int32_t)laddr_u, (int32_t)g0_2, (int32_t)g0_3};

    constexpr uint32_t td0 = GLOBAL_STRIDE_DWORDS;
    constexpr uint32_t rw  = ROW_DWORDS;
    constexpr uint32_t g1_0 = (2u << 16) | (1u << 20) | (uint32_t(PAD_INTERVAL_ENC) << 22) | (3u << 25);
    constexpr uint32_t g1_1 = (td0 & 0xFFFFu) << 16;
    uint32_t g1_2 = ((td0 >> 16) & 0xFFFFu) | ((td1 & 0xFFFFu) << 16);
    uint32_t g1_3 = ((td1 >> 16) & 0xFFFFu) | (rw << 16);
    i32x8 dg1 = {(int32_t)g1_0, (int32_t)g1_1, (int32_t)g1_2, (int32_t)g1_3, 8, GLOBAL_STRIDE_DWORDS, 0, 0};
    i32x8 dg4 = {0, 0, 0, 0, 0, 0, 0, 0};

    __builtin_amdgcn_tensor_load_to_lds(dg0, dg1, dg2, dg3, dg4, 0);
    asm volatile("s_nop 0");
}

template <int ROW_DWORDS, int GLOBAL_STRIDE_DWORDS = ROW_DWORDS>
__device__ __forceinline__ void tdm_gather_8rows_nopad_dg(
    const void* global_base,
    uint32_t lds_addr,
    uint32_t total_rows,
    i32x4 dg2,
    i32x4 dg3)
{
    uint64_t gaddr = reinterpret_cast<uint64_t>(global_base);
    uint32_t laddr_u = __builtin_amdgcn_readfirstlane(lds_addr);
    uint32_t td1 = __builtin_amdgcn_readfirstlane(total_rows);

    uint32_t g0_0 = 1u | (1u << 30) | (1u << 31);
    uint32_t g0_2 = static_cast<uint32_t>(gaddr);
    uint32_t g0_3 = static_cast<uint32_t>(gaddr >> 32) | (2u << 30);
    i32x4 dg0 = {(int32_t)g0_0, (int32_t)laddr_u, (int32_t)g0_2, (int32_t)g0_3};

    constexpr uint32_t td0 = GLOBAL_STRIDE_DWORDS;
    constexpr uint32_t rw  = ROW_DWORDS;
    constexpr uint32_t g1_0 = (2u << 16); // m_data_size=32b, m_pad_enable=0
    constexpr uint32_t g1_1 = (td0 & 0xFFFFu) << 16;
    uint32_t g1_2 = ((td0 >> 16) & 0xFFFFu) | ((td1 & 0xFFFFu) << 16);
    uint32_t g1_3 = ((td1 >> 16) & 0xFFFFu) | (rw << 16);
    i32x8 dg1 = {(int32_t)g1_0, (int32_t)g1_1, (int32_t)g1_2, (int32_t)g1_3, 8, GLOBAL_STRIDE_DWORDS, 0, 0};
    i32x8 dg4 = {0, 0, 0, 0, 0, 0, 0, 0};

    __builtin_amdgcn_tensor_load_to_lds(dg0, dg1, dg2, dg3, dg4, 0);
    asm volatile("s_nop 0");
}

template <int ROW_DWORDS, int PAD_INTERVAL_ENC, int GLOBAL_STRIDE_DWORDS = ROW_DWORDS>
__device__ __forceinline__ void tdm_gather_8rows_padded(
    const void* global_base,
    uint32_t lds_addr,
    uint32_t total_rows,
    const int32_t idx[8])
{
    i32x4 dg2 = {
        __builtin_amdgcn_readfirstlane(idx[0]),
        __builtin_amdgcn_readfirstlane(idx[1]),
        __builtin_amdgcn_readfirstlane(idx[2]),
        __builtin_amdgcn_readfirstlane(idx[3])
    };
    i32x4 dg3 = {
        __builtin_amdgcn_readfirstlane(idx[4]),
        __builtin_amdgcn_readfirstlane(idx[5]),
        __builtin_amdgcn_readfirstlane(idx[6]),
        __builtin_amdgcn_readfirstlane(idx[7])
    };
    tdm_gather_8rows_padded_dg<ROW_DWORDS, PAD_INTERVAL_ENC, GLOBAL_STRIDE_DWORDS>(
        global_base, lds_addr, total_rows, dg2, dg3);
}

__device__ __forceinline__ void async_g2s_b128(uint32_t lds_u32, const void* gptr)
{
    uint64_t gaddr = reinterpret_cast<uint64_t>(gptr);
    asm volatile("global_load_async_to_lds_b128 %0, %1, off"
                 :: "v"(lds_u32), "v"(gaddr) : "memory");
}

__device__ __forceinline__ void async_g2s_b32(uint32_t lds_u32, const void* gptr)
{
    uint64_t gaddr = reinterpret_cast<uint64_t>(gptr);
    asm volatile("global_load_async_to_lds_b32 %0, %1, off"
                 :: "v"(lds_u32), "v"(gaddr) : "memory");
}

__device__ __forceinline__ void wait_tdm_and_async()
{
    __builtin_amdgcn_s_wait_tensorcnt(0);
    asm volatile("s_wait_asynccnt 0" ::: "memory");
}

__device__ __forceinline__ void fast_e8m0_scale(float amax, uint8_t& out_e8, float& out_scale_f)
{
    if (amax <= 0.0f) {
        out_e8 = 119; // 2^-8
        out_scale_f = __builtin_bit_cast(float, 119u << 23);
        return;
    }
    uint32_t bits = __builtin_bit_cast(uint32_t, amax * (1.0f / 448.0f));
    uint32_t eb = (bits + 0x007FFFFFu) >> 23;
    eb = max(1u, min(254u, eb));
    out_e8 = (uint8_t)eb;
    out_scale_f = __builtin_bit_cast(float, eb << 23);
}

__device__ __forceinline__ void quant_mxfp8_block32(
    const float vals[16],
    int32_t out_dw[4],
    uint8_t& out_e8m0)
{
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    amax = fmaxf(amax, xor16_f32(amax));

    if (amax == 0.0f) {
        out_e8m0 = 85;
        out_dw[0] = out_dw[1] = out_dw[2] = out_dw[3] = 0;
        return;
    }
    float scale_f;
    fast_e8m0_scale(amax, out_e8m0, scale_f);

    f32x8 vlo = {vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]};
    f32x8 vhi = {vals[8], vals[9], vals[10], vals[11], vals[12], vals[13], vals[14], vals[15]};
    u32x2 plo = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(vlo, scale_f);
    u32x2 phi = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(vhi, scale_f);
    out_dw[0] = (int32_t)plo[0];
    out_dw[1] = (int32_t)plo[1];
    out_dw[2] = (int32_t)phi[0];
    out_dw[3] = (int32_t)phi[1];
}

__device__ __forceinline__ void quant_nvfp4_block16_pair(
    const float vals[16],
    int32_t out_dw[2],
    uint8_t& out_e4m3)
{
    // Each lane has 16 floats -> 1 NVFP4 16-elem block! (half=0 is blk 2*sub, half=1 is blk 2*sub+1)
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
    float sc_raw = fminf(448.0f, fmaxf(exp2f(-9.0f), amax * (1.0f / 6.0f)));
    // Convert sc_raw to e4m3 byte via HW cvt_scalef32_pk8_fp8_f32(..., 1.0f)
    f32x8 sc_vec = {sc_raw, 0, 0, 0, 0, 0, 0, 0};
    u32x2 sc_pk = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(sc_vec, 1.0f);
    out_e4m3 = (uint8_t)(sc_pk[0] & 0xFF);
    // Exact dequantized e4m3 scale via cvt_scale_pk8_f32_fp8
    u32x2 sc_in = {sc_pk[0] & 0xFFu, 0u};
    f32x8 sc_deq = __builtin_amdgcn_cvt_scale_pk8_f32_fp8(sc_in, 127, 0);
    float sc_exact = fmaxf(sc_deq[0], exp2f(-9.0f));

    f32x8 vlo = {vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]};
    f32x8 vhi = {vals[8], vals[9], vals[10], vals[11], vals[12], vals[13], vals[14], vals[15]};
    out_dw[0] = (int32_t)__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(vlo, sc_exact);
    out_dw[1] = (int32_t)__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(vhi, sc_exact);
}

__device__ __forceinline__ i32x16 pack_prob_128_fp8(const f32x8 p_tiles[8], float p_scale_f)
{
    i32x16 b_reg;
    int half = (threadIdx.x & 31) >> 4;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        u32x2 w_even = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(p_tiles[2 * c + 0], p_scale_f);
        u32x2 w_odd  = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(p_tiles[2 * c + 1], p_scale_f);
        int32_t send0 = (half == 0) ? (int32_t)w_odd[0] : (int32_t)w_even[0];
        int32_t send1 = (half == 0) ? (int32_t)w_odd[1] : (int32_t)w_even[1];
        int32_t recv0 = xor16_i32(send0);
        int32_t recv1 = xor16_i32(send1);

        b_reg[4 * c + 0] = (half == 0) ? (int32_t)w_even[0] : recv0;
        b_reg[4 * c + 1] = (half == 0) ? (int32_t)w_even[1] : recv1;
        b_reg[4 * c + 2] = (half == 0) ? recv0              : (int32_t)w_odd[0];
        b_reg[4 * c + 3] = (half == 0) ? recv1              : (int32_t)w_odd[1];
    }
    return b_reg;
}

__device__ __forceinline__ void epilogue_write_or_partial(
    f32x8 out_acc[32],
    float run_max,
    float run_sum,
    int q_idx,
    int split_id,
    int num_splits,
    int head,
    int half,
    int64_t pos,
    const __hip_bfloat16* cos_tab,
    const __hip_bfloat16* sin_tab,
    const float* attn_sink,
    uint8_t* out_fp8,
    uint8_t* out_scale,
    float* partial_o,
    float* partial_lse)
{
    if (num_splits > 1) {
        int64_t base_h = ((int64_t)q_idx * num_splits + split_id) * 64 + head;
        if (half == 0) {
            partial_lse[base_h * 2 + 0] = run_max;
            partial_lse[base_h * 2 + 1] = run_sum;
        }
        float* po = partial_o + base_h * 512;
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            float4 v_lo = {out_acc[dt][0], out_acc[dt][1], out_acc[dt][2], out_acc[dt][3]};
            float4 v_hi = {out_acc[dt][4], out_acc[dt][5], out_acc[dt][6], out_acc[dt][7]};
            *reinterpret_cast<float4*>(po + dt * 16 + half * 8 + 0) = v_lo;
            *reinterpret_cast<float4*>(po + dt * 16 + half * 8 + 4) = v_hi;
        }
        return;
    }

    float sink = attn_sink[head];
    float final_max = fmaxf(run_max, sink);
    float scale_num = (run_max == -INFINITY) ? 0.0f : exp2f((run_max - final_max) * LOG2E);
    float sink_exp  = (final_max == -INFINITY) ? 0.0f : exp2f((sink - final_max) * LOG2E);
    float denom     = run_sum * scale_num + sink_exp;
    float inv_denom = (denom > 0.0f) ? (scale_num / denom) : 0.0f;

    uint8_t* o_ptr  = out_fp8   + ((int64_t)q_idx * 64 + head) * 512;
    uint8_t* os_ptr = out_scale + ((int64_t)q_idx * 64 + head) * 16;

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        f32x8 a0 = out_acc[2 * g + 0] * inv_denom;
        f32x8 a1 = out_acc[2 * g + 1] * inv_denom;
        float vals[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float send = (half == 0) ? a1[i] : a0[i];
            float recv = xor16_f32(send);
            vals[i]     = (half == 0) ? a0[i] : recv;
            vals[8 + i] = (half == 0) ? recv  : a1[i];
        }
        int d0 = g * 32 + half * 16;
        if (d0 >= 448) {
            int p_base = (d0 - 448) >> 1;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float a = vals[2 * p], b = vals[2 * p + 1];
                float c = float(cos_tab[pos * 32 + p_base + p]);
                float s = -float(sin_tab[pos * 32 + p_base + p]);
                vals[2 * p]     = a * c - b * s;
                vals[2 * p + 1] = a * s + b * c;
            }
        }
        int32_t dw[4];
        uint8_t e8;
        quant_mxfp8_block32(vals, dw, e8);
        *reinterpret_cast<i32x4*>(o_ptr + d0) = {dw[0], dw[1], dw[2], dw[3]};
        if (half == 0) os_ptr[g] = e8;
    }
}

// ============================================================================
// KERNEL 1A: Silicon-First Dual-Axis Native FP8xFP4 + ds_load_tr4_b64 + TDM Gather
//   - Q*K^T: Native v_wmma_scale16_f32_16x16x128_f8f6f4 (FP4 x FP8, E4M3 scale)
//   - P*V:   4x ds_load_tr4_b64 + Native v_wmma_scale16_f32_16x16x128_f8f6f4 (FP4 x FP8)
//   - ZERO v_cvt_scale_pk8_bf16_fp4, ZERO v_wmma_f32_16x16x32_bf16!
// ============================================================================
template <int D_QK>
__global__ __launch_bounds__(128, 2) void c4_mla_native_fp8xfp4_kernel(
    const __hip_bfloat16* __restrict__ q_in,
    const __hip_bfloat16* __restrict__ cos_tab,
    const __hip_bfloat16* __restrict__ sin_tab,
    const int64_t*        __restrict__ positions,
    const uint8_t*        __restrict__ ukv,
    const uint8_t*        __restrict__ ukv_kscale,
    const float*          __restrict__ v_tok_scale,
    const uint8_t*        __restrict__ v_blk_scale,
    const int32_t*        __restrict__ indptr_p,
    const int32_t*        __restrict__ indices_p,
    const float*          __restrict__ attn_sink,
    float                              softmax_scale,
    uint32_t                           total_pages,
    uint8_t*              __restrict__ out_fp8,
    uint8_t*              __restrict__ out_scale,
    float*                __restrict__ partial_o,
    float*                __restrict__ partial_lse,
    int                                paged16_vscale)
{
    static_assert(D_QK == 512 || D_QK == 576, "D_QK must be 512 or 576");
    constexpr int LDS_ROW_STRIDE = 272;
    constexpr int KV_TILE = 128;
    constexpr bool HAS_EXTRA_ROPE64 = (D_QK == 576);
    constexpr int G_ROW_BYTES = (D_QK == 512) ? 256 : 288;
    constexpr int KSC_BYTES   = D_QK / 16; // 32 or 36

    __shared__ __align__(128) uint8_t  s_kv[2][KV_TILE * LDS_ROW_STRIDE];
    __shared__ __align__(128) int64_t  s_ksc[2][KV_TILE][4];
    __shared__ __align__(128) uint8_t  s_krope[2][HAS_EXTRA_ROPE64 ? (KV_TILE * 32) : 128];
    __shared__ __align__(128) uint32_t s_krsc[2][HAS_EXTRA_ROPE64 ? KV_TILE : 32];

    const int split_id   = blockIdx.x;
    const int num_splits = gridDim.x;
    const int q_idx      = blockIdx.y;
    const int tid        = threadIdx.x;
    const int wave       = tid >> 5;
    const int lane       = tid & 31;
    const int lane16     = lane & 15;
    const int half       = lane >> 4;
    const int head       = wave * 16 + lane16;

    const int64_t pos = positions[q_idx];
    const __hip_bfloat16* q_head_ptr = q_in + ((int64_t)q_idx * 64 + head) * D_QK;

    i32x16  q_reg[4];
    int64_t q_sc16[4];
    i32x16  q_rope_reg = {0};
    int64_t q_rope_sc16 = 0x7f7f7f7f7f7f7f7fLL;

    constexpr int ROPE_START = D_QK - 64;
    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        uint64_t sc_pack = 0;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int d0 = dc * 128 + sub * 32 + half * 16;
            float vals[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = float(q_head_ptr[d0 + i]);
            if (d0 >= ROPE_START) {
                int p_base = (d0 - ROPE_START) >> 1;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    float a = vals[2 * p], b = vals[2 * p + 1];
                    float c = float(cos_tab[pos * 32 + p_base + p]);
                    float s = float(sin_tab[pos * 32 + p_base + p]);
                    vals[2 * p]     = a * c - b * s;
                    vals[2 * p + 1] = a * s + b * c;
                }
            }
            int32_t dw[4];
            uint8_t e8;
            quant_mxfp8_block32(vals, dw, e8);
            q_reg[dc][sub * 4 + 0] = dw[0];
            q_reg[dc][sub * 4 + 1] = dw[1];
            q_reg[dc][sub * 4 + 2] = dw[2];
            q_reg[dc][sub * 4 + 3] = dw[3];
            uint64_t e16 = uint64_t(e8) | (uint64_t(e8) << 8);
            sc_pack |= (e16 << (16 * sub));
        }
        q_sc16[dc] = (int64_t)sc_pack;
    }

    if constexpr (HAS_EXTRA_ROPE64) {
        uint64_t sc_pack = 0x7f7f7f7f00000000ULL;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int d0 = 512 + sub * 32 + half * 16;
            float vals[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = float(q_head_ptr[d0 + i]);
            int p_base = sub * 16 + half * 8;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float a = vals[2 * p], b = vals[2 * p + 1];
                float c = float(cos_tab[pos * 32 + p_base + p]);
                float s = float(sin_tab[pos * 32 + p_base + p]);
                vals[2 * p]     = a * c - b * s;
                vals[2 * p + 1] = a * s + b * c;
            }
            int32_t dw[4];
            uint8_t e8;
            quant_mxfp8_block32(vals, dw, e8);
            q_rope_reg[sub * 4 + 0] = dw[0];
            q_rope_reg[sub * 4 + 1] = dw[1];
            q_rope_reg[sub * 4 + 2] = dw[2];
            q_rope_reg[sub * 4 + 3] = dw[3];
            uint64_t e16 = uint64_t(e8) | (uint64_t(e8) << 8);
            sc_pack |= (e16 << (16 * sub));
        }
        q_rope_sc16 = (int64_t)sc_pack;
    }

    const int p_start_all = indptr_p[q_idx];
    const int p_end_all   = indptr_p[q_idx + 1];
    const int total_kv    = p_end_all - p_start_all;
    const int tiles_all   = (total_kv + KV_TILE - 1) / KV_TILE;
    const int tiles_per_s = (tiles_all + num_splits - 1) / num_splits;
    const int t_tile_beg  = split_id * tiles_per_s;
    const int t_tile_end  = min(tiles_all, t_tile_beg + tiles_per_s);

    f32x8 out_acc[32];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) out_acc[dt] = {0,0,0,0,0,0,0,0};

    float run_max = -INFINITY;
    float run_sum = 0.0f;

    auto s_kv_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_kv[buf][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };
    auto s_ksc_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_ksc[buf][0][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };
    auto s_krope_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_krope[buf][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };
    auto s_krsc_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_krsc[buf][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };

    const int vmem_row_sub = tid >> 4;        // 0..7 (8 rows per b128 instruction across 128 threads)
    const int vmem_col16   = (tid & 15) * 16; // 0..240 (16B chunk within 256B row)
    const int ksc_row_sub  = tid >> 1;        // 0..63 (64 rows per b128 instruction across 128 threads)
    const int ksc_half16   = (tid & 1) * 16;  // 0 or 16

    // Dual-Engine Hardware Async Gather:
    //   - TDM Engine (1 tensor_load_to_lds/wave = 2/SIMD <= 6/SIMD HW ring!) gathers rows 0..31 with +16B pad
    //   - Async Global->LDS DMA (global_load_async_to_lds_b128, ZERO VGPR staging!) gathers rows 32..127 + K scales
    auto issue_dual_async_tile = [&](int tile_idx, int buf) {
        int tile_base = p_start_all + tile_idx * KV_TILE;

        int r_base = wave * 8;
        auto load_idx_sgpr = [&](int r) -> int32_t {
            int pos_r = tile_base + r;
            int32_t idx = (pos_r < p_end_all) ? indices_p[pos_r] : (int32_t)total_pages;
            return __builtin_amdgcn_readfirstlane(idx);
        };
        i32x4 dg2 = {load_idx_sgpr(r_base + 0), load_idx_sgpr(r_base + 1), load_idx_sgpr(r_base + 2), load_idx_sgpr(r_base + 3)};
        i32x4 dg3 = {load_idx_sgpr(r_base + 4), load_idx_sgpr(r_base + 5), load_idx_sgpr(r_base + 6), load_idx_sgpr(r_base + 7)};
        tdm_gather_8rows_padded_dg<64, 5, (D_QK == 512 ? 64 : 72)>(
            ukv, s_kv_lds_u32(buf, r_base * LDS_ROW_STRIDE), total_pages, dg2, dg3);

        #pragma unroll 2
        for (int s = 0; s < 12; ++s) {
            int row = 32 + s * 8 + vmem_row_sub;
            int pos_r = tile_base + row;
            int32_t spg = (pos_r < p_end_all) ? indices_p[pos_r] : 0;
            async_g2s_b128(
                s_kv_lds_u32(buf, row * LDS_ROW_STRIDE + vmem_col16),
                ukv + (int64_t)spg * G_ROW_BYTES + vmem_col16);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row = s * 64 + ksc_row_sub;
            int pos_r = tile_base + row;
            int32_t spg = (pos_r < p_end_all) ? indices_p[pos_r] : 0;
            async_g2s_b128(
                s_ksc_lds_u32(buf, row * 32 + ksc_half16),
                ukv_kscale + (int64_t)spg * KSC_BYTES + ksc_half16);
        }
        if constexpr (HAS_EXTRA_ROPE64) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int row = s * 64 + ksc_row_sub;
                int pos_r = tile_base + row;
                int32_t spg = (pos_r < p_end_all) ? indices_p[pos_r] : 0;
                async_g2s_b128(
                    s_krope_lds_u32(buf, row * 32 + ksc_half16),
                    ukv + (int64_t)spg * 288 + 256 + ksc_half16);
            }
            int pos_tid = tile_base + tid;
            int32_t spg_tid = (pos_tid < p_end_all) ? indices_p[pos_tid] : 0;
            async_g2s_b32(
                s_krsc_lds_u32(buf, tid * 4),
                ukv_kscale + (int64_t)spg_tid * 36 + 32);
        }
    };

    if (t_tile_beg < t_tile_end) issue_dual_async_tile(t_tile_beg, 0);

    const int tr4_t0 = (lane & 7) + ((lane >> 4) * 8) + (((lane >> 3) & 1) * 32);

    for (int ti = t_tile_beg; ti < t_tile_end; ++ti) {
        int cur_buf = (ti - t_tile_beg) & 1;
        int nxt_buf = cur_buf ^ 1;
        const int tile_kv_base  = p_start_all + ti * KV_TILE;
        const int valid_in_tile = min(KV_TILE, p_end_all - tile_kv_base);

        wait_tdm_and_async();
        __syncthreads();
        if (ti + 1 < t_tile_end) issue_dual_async_tile(ti + 1, nxt_buf);

        auto s_cur     = (__attribute__((address_space(3))) uint8_t*)(&s_kv[cur_buf][0]);
        auto s_ksc_lds = (__attribute__((address_space(3))) const int64_t*)(&s_ksc[cur_buf][0][0]);
        auto s_ksc_b   = (__attribute__((address_space(3))) const uint8_t*)(&s_ksc[cur_buf][0][0]);

        uint32_t vsc_lo = 0x38383838u, vsc_hi = 0x38383838u;
        if (paged16_vscale != 0) {
            vsc_lo = uint32_t(s_ksc_b[0 * 512 + lane])
                   | (uint32_t(s_ksc_b[1 * 512 + lane]) << 8)
                   | (uint32_t(s_ksc_b[2 * 512 + lane]) << 16)
                   | (uint32_t(s_ksc_b[3 * 512 + lane]) << 24);
            vsc_hi = uint32_t(s_ksc_b[4 * 512 + lane])
                   | (uint32_t(s_ksc_b[5 * 512 + lane]) << 8)
                   | (uint32_t(s_ksc_b[6 * 512 + lane]) << 16)
                   | (uint32_t(s_ksc_b[7 * 512 + lane]) << 24);
        }

        f32x8 qk_acc[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) qk_acc[nt] = {0,0,0,0,0,0,0,0};

        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                i32x16  k_pair[2];
                int64_t ksc_pair[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int tok_row = (ng * 2 + u) * 16 + lane16;
                    auto k_lds = (__attribute__((address_space(3))) const int32_t*)(
                        s_cur + tok_row * LDS_ROW_STRIDE + dc * 64 + half * 16);
                    k_pair[u] = {
                        k_lds[0], k_lds[1], k_lds[2], k_lds[3],
                        k_lds[8], k_lds[9], k_lds[10], k_lds[11],
                        0, 0, 0, 0, 0, 0, 0, 0
                    };
                    ksc_pair[u] = s_ksc_lds[tok_row * 4 + dc];
                }
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int nt = ng * 2 + u;
                    qk_acc[nt] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(
                        4, k_pair[u], 0, q_reg[dc], 0, qk_acc[nt],
                        0, 2, ksc_pair[u], 0, 0, q_sc16[dc], false, false);
                }
            }
        }
        if constexpr (HAS_EXTRA_ROPE64) {
            auto s_kr_cur   = (__attribute__((address_space(3))) const uint8_t*)(&s_krope[cur_buf][0]);
            auto s_krsc_cur = (__attribute__((address_space(3))) const uint32_t*)(&s_krsc[cur_buf][0]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int tok_row = nt * 16 + lane16;
                auto kr_lds = (__attribute__((address_space(3))) const int32_t*)(
                    s_kr_cur + tok_row * 32 + half * 16);
                i32x16 kr_reg = {kr_lds[0], kr_lds[1], kr_lds[2], kr_lds[3], 0,0,0,0, 0,0,0,0, 0,0,0,0};
                int64_t kr_sc = (int64_t)s_krsc_cur[tok_row];
                qk_acc[nt] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(
                    4, kr_reg, 0, q_rope_reg, 0, qk_acc[nt],
                    0, 2, kr_sc, 0, 0, q_rope_sc16, false, false);
            }
        }

        float local_max = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tok_in_tile = nt * 16 + half * 8 + i;
                float s = (tok_in_tile < valid_in_tile) ? (qk_acc[nt][i] * softmax_scale) : -INFINITY;
                qk_acc[nt][i] = s;
                local_max = fmaxf(local_max, s);
            }
        }
        float tile_max = fmaxf(local_max, xor16_f32(local_max));
        float new_max  = fmaxf(run_max, tile_max);
        float alpha    = (run_max == -INFINITY) ? 0.0f : exp2f((run_max - new_max) * LOG2E);
        if (run_max != -INFINITY && new_max > run_max) {
            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) out_acc[dt] *= alpha;
            run_sum *= alpha;
        }
        run_max = new_max;

        f32x8 p_tiles[8];
        float local_sum = 0.0f;
        float max_pv = 0.0f;
        float safe_max = (new_max == -INFINITY) ? 0.0f : new_max;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = exp2f((qk_acc[nt][i] - safe_max) * LOG2E);
                local_sum += p;
                p_tiles[nt][i] = p;
                max_pv = fmaxf(max_pv, p);
            }
        }
        run_sum += local_sum + xor16_f32(local_sum);

        max_pv = fmaxf(max_pv, xor16_f32(max_pv));
        uint8_t p_e8;
        float p_scale_f;
        fast_e8m0_scale(max_pv, p_e8, p_scale_f);
        uint64_t p_sc64 = uint64_t(p_e8) * 0x0101010101010101ULL;

        i32x16 p_reg = pack_prob_128_fp8(p_tiles, p_scale_f);

        // Non-blocking pair-batched ds_load_tr4_b64 (zero VGPR spills at Occupancy=2!)
        #pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
            i32x2 q0[2], q1[2], q2[2], q3[2];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int col_byte = (dg * 2 + sub) * 8;
                auto p0 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 +  0) * LDS_ROW_STRIDE + col_byte);
                auto p1 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 16) * LDS_ROW_STRIDE + col_byte);
                auto p2 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 64) * LDS_ROW_STRIDE + col_byte);
                auto p3 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 80) * LDS_ROW_STRIDE + col_byte);
                q0[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p0);
                q1[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p1);
                q2[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p2);
                q3[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p3);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int dt = dg * 2 + sub;
                i32x16 v_reg = {q0[sub][0], q0[sub][1], q1[sub][0], q1[sub][1],
                                q2[sub][0], q2[sub][1], q3[sub][0], q3[sub][1], 0,0,0,0,0,0,0,0};
                int64_t v_sc = 0x3838383838383838LL;
                if (paged16_vscale != 0) {
                    uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int32_t)vsc_lo, dt);
                    uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int32_t)vsc_hi, dt);
                    v_sc = (int64_t)(uint64_t(lo) | (uint64_t(hi) << 32));
                    asm volatile("" : "+v"(v_sc));
                }
                out_acc[dt] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(
                    4, v_reg, 0, p_reg, 0, out_acc[dt],
                    0, 2, v_sc, 0, 0, (int64_t)p_sc64, false, false);
            }
        }
    }

    epilogue_write_or_partial(
        out_acc, run_max, run_sum, q_idx, split_id, num_splits, head, half, pos,
        cos_tab, sin_tab, attn_sink, out_fp8, out_scale, partial_o, partial_lse);
}

// ============================================================================
// KERNEL 1B: 32x16x128 Native FP4xFP4 QK + ds_load_tr4_b64 FP8xFP4 PV!
// Uses MI455X non-strict __builtin_amdgcn_wmma_scale16_f32_32x16x128_f4:
//   - 4 waves x 16 query heads/wave = 128 threads/WG, ZERO VGPR spills, 2 waves/SIMD
//   - A = 32 KV tokens x 128 dims (FP4), B = 16 Q heads x 128 dims (FP4) -> 16 QK WMMAs/tile (2x fewer!)
//   - Double-buffered TDM Indirect Gather + 4x ds_load_tr4_b64 + Native FP8xFP4 PV!
// ============================================================================
__global__ __launch_bounds__(128, 2) void c4_mla_native_32x16x128_f4_kernel(
    const __hip_bfloat16* __restrict__ q_in,
    const __hip_bfloat16* __restrict__ cos_tab,
    const __hip_bfloat16* __restrict__ sin_tab,
    const int64_t*        __restrict__ positions,
    const uint8_t*        __restrict__ ukv,
    const uint8_t*        __restrict__ ukv_kscale,
    const uint8_t*        __restrict__ v_blk_scale,
    const int32_t*        __restrict__ indptr_p,
    const int32_t*        __restrict__ indices_p,
    const float*          __restrict__ attn_sink,
    float                              softmax_scale,
    uint32_t                           total_pages,
    uint8_t*              __restrict__ out_fp8,
    uint8_t*              __restrict__ out_scale,
    float*                __restrict__ partial_o,
    float*                __restrict__ partial_lse,
    int                                paged16_vscale)
{
    constexpr int LDS_ROW_STRIDE = 272;
    constexpr int KV_TILE = 128;

    __shared__ __align__(128) uint8_t s_kv[2][KV_TILE * LDS_ROW_STRIDE];
    __shared__ __align__(128) int64_t s_ksc[2][KV_TILE][4];

    const int split_id   = blockIdx.x;
    const int num_splits = gridDim.x;
    const int q_idx      = blockIdx.y;
    const int tid        = threadIdx.x; // 0..127 (4 waves)
    const int wave       = tid >> 5;    // 0..3 -> each wave owns 16 query heads!
    const int lane       = tid & 31;
    const int lane16     = lane & 15;
    const int half       = lane >> 4;
    const int head       = wave * 16 + lane16;

    const int64_t pos = positions[q_idx];
    const __hip_bfloat16* q_ptr = q_in + ((int64_t)q_idx * 64 + head) * 512;

    i32x8   q_f4_reg[4];
    int64_t q_f4_sc16[4];

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        uint64_t sc64_local = 0;
        #pragma unroll
        for (int hi64 = 0; hi64 < 2; ++hi64) {
            #pragma unroll
            for (int sub16 = 0; sub16 < 2; ++sub16) {
                int d0 = dc * 128 + hi64 * 64 + half * 32 + sub16 * 16;
                float vals[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) vals[i] = float(q_ptr[d0 + i]);
                if (d0 >= 448) {
                    int p_base = (d0 - 448) >> 1;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        float a = vals[2 * p], b = vals[2 * p + 1];
                        float c = float(cos_tab[pos * 32 + p_base + p]);
                        float s = float(sin_tab[pos * 32 + p_base + p]);
                        vals[2 * p]     = a * c - b * s;
                        vals[2 * p + 1] = a * s + b * c;
                    }
                }
                int32_t dw2[2];
                uint8_t e4;
                quant_nvfp4_block16_pair(vals, dw2, e4);
                int reg_base = hi64 * 4 + sub16 * 2;
                q_f4_reg[dc][reg_base + 0] = dw2[0];
                q_f4_reg[dc][reg_base + 1] = dw2[1];
                int blk_idx = hi64 * 4 + half * 2 + sub16;
                sc64_local |= (uint64_t(e4) << (8 * blk_idx));
            }
        }
        uint64_t other = (uint64_t)(uint32_t)xor16_i32((int32_t)sc64_local)
                       | ((uint64_t)(uint32_t)xor16_i32((int32_t)(sc64_local >> 32)) << 32);
        q_f4_sc16[dc] = (int64_t)(sc64_local | other);
    }

    const int p_start_all = indptr_p[q_idx];
    const int p_end_all   = indptr_p[q_idx + 1];
    const int total_kv    = p_end_all - p_start_all;
    const int tiles_all   = (total_kv + KV_TILE - 1) / KV_TILE;
    const int tiles_per_s = (tiles_all + num_splits - 1) / num_splits;
    const int t_tile_beg  = split_id * tiles_per_s;
    const int t_tile_end  = min(tiles_all, t_tile_beg + tiles_per_s);

    f32x8 out_acc[32];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) out_acc[dt] = {0,0,0,0,0,0,0,0};
    float run_max = -INFINITY, run_sum = 0.0f;

    auto s_kv_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_kv[buf][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };
    auto s_ksc_lds_u32 = [&](int buf, int byte_off) -> uint32_t {
        auto p = (__attribute__((address_space(3))) uint8_t*)(&s_ksc[buf][0][0]);
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p + byte_off));
    };

    const int vmem_row_sub = tid >> 4;
    const int vmem_col16   = (tid & 15) * 16;
    const int ksc_row_sub  = tid >> 1;
    const int ksc_half16   = (tid & 1) * 16;

    auto issue_dual_async_tile = [&](int tile_idx, int buf) {
        int tile_base = p_start_all + tile_idx * KV_TILE;

        int r_base = wave * 8;
        auto load_idx_sgpr = [&](int r) -> int32_t {
            int pos_r = tile_base + r;
            int32_t idx = (pos_r < p_end_all) ? indices_p[pos_r] : (int32_t)total_pages;
            return __builtin_amdgcn_readfirstlane(idx);
        };
        i32x4 dg2 = {load_idx_sgpr(r_base + 0), load_idx_sgpr(r_base + 1), load_idx_sgpr(r_base + 2), load_idx_sgpr(r_base + 3)};
        i32x4 dg3 = {load_idx_sgpr(r_base + 4), load_idx_sgpr(r_base + 5), load_idx_sgpr(r_base + 6), load_idx_sgpr(r_base + 7)};
        tdm_gather_8rows_padded_dg<64, 5>(
            ukv, s_kv_lds_u32(buf, r_base * LDS_ROW_STRIDE), total_pages, dg2, dg3);

        #pragma unroll 2
        for (int s = 0; s < 12; ++s) {
            int row = 32 + s * 8 + vmem_row_sub;
            int pos_r = tile_base + row;
            int32_t spg = (pos_r < p_end_all) ? indices_p[pos_r] : 0;
            async_g2s_b128(
                s_kv_lds_u32(buf, row * LDS_ROW_STRIDE + vmem_col16),
                ukv + (int64_t)spg * 256 + vmem_col16);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int row = s * 64 + ksc_row_sub;
            int pos_r = tile_base + row;
            int32_t spg = (pos_r < p_end_all) ? indices_p[pos_r] : 0;
            async_g2s_b128(
                s_ksc_lds_u32(buf, row * 32 + ksc_half16),
                ukv_kscale + (int64_t)spg * 32 + ksc_half16);
        }
    };

    if (t_tile_beg < t_tile_end) issue_dual_async_tile(t_tile_beg, 0);

    const int tr4_t0 = (lane & 7) + ((lane >> 4) * 8) + (((lane >> 3) & 1) * 32);

    for (int ti = t_tile_beg; ti < t_tile_end; ++ti) {
        int cur_buf = (ti - t_tile_beg) & 1;
        int nxt_buf = cur_buf ^ 1;
        const int tile_kv_base  = p_start_all + ti * KV_TILE;
        const int valid_in_tile = min(KV_TILE, p_end_all - tile_kv_base);

        wait_tdm_and_async();
        __syncthreads();
        if (ti + 1 < t_tile_end) issue_dual_async_tile(ti + 1, nxt_buf);

        auto s_cur     = (__attribute__((address_space(3))) uint8_t*)(&s_kv[cur_buf][0]);
        auto s_ksc_lds = (__attribute__((address_space(3))) const int64_t*)(&s_ksc[cur_buf][0][0]);
        auto s_ksc_b   = (__attribute__((address_space(3))) const uint8_t*)(&s_ksc[cur_buf][0][0]);

        uint32_t vsc_lo = 0x38383838u, vsc_hi = 0x38383838u;
        if (paged16_vscale != 0) {
            vsc_lo = uint32_t(s_ksc_b[0 * 512 + lane])
                   | (uint32_t(s_ksc_b[1 * 512 + lane]) << 8)
                   | (uint32_t(s_ksc_b[2 * 512 + lane]) << 16)
                   | (uint32_t(s_ksc_b[3 * 512 + lane]) << 24);
            vsc_hi = uint32_t(s_ksc_b[4 * 512 + lane])
                   | (uint32_t(s_ksc_b[5 * 512 + lane]) << 8)
                   | (uint32_t(s_ksc_b[6 * 512 + lane]) << 16)
                   | (uint32_t(s_ksc_b[7 * 512 + lane]) << 24);
        }

        f32x16 acc32_all[4] = {{0}, {0}, {0}, {0}};
        #pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            #pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                i32x16  k32_pair[2];
                int64_t k32_sc_pair[2];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int nt2 = ng * 2 + u;
                    int tok0 = nt2 * 32 + lane16;
                    int tok1 = nt2 * 32 + 16 + lane16;
                    auto k0_lds = (__attribute__((address_space(3))) const int32_t*)(s_cur + tok0 * LDS_ROW_STRIDE + dc * 64 + half * 16);
                    auto k1_lds = (__attribute__((address_space(3))) const int32_t*)(s_cur + tok1 * LDS_ROW_STRIDE + dc * 64 + half * 16);
                    k32_pair[u] = {
                        k0_lds[0], k0_lds[1], k0_lds[2], k0_lds[3],
                        k0_lds[8], k0_lds[9], k0_lds[10], k0_lds[11],
                        k1_lds[0], k1_lds[1], k1_lds[2], k1_lds[3],
                        k1_lds[8], k1_lds[9], k1_lds[10], k1_lds[11]
                    };
                    k32_sc_pair[u] = (half == 0) ? s_ksc_lds[tok0 * 4 + dc] : s_ksc_lds[tok1 * 4 + dc];
                }
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    int nt2 = ng * 2 + u;
                    acc32_all[nt2] = __builtin_amdgcn_wmma_scale16_f32_32x16x128_f4(
                        k32_pair[u], q_f4_reg[dc], 0, acc32_all[nt2],
                        0, 2, k32_sc_pair[u], 0, 2, q_f4_sc16[dc], false, false);
                }
            }
        }
        f32x8 qk_acc[8];
        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                qk_acc[2 * nt2 + 0][i] = acc32_all[nt2][i];
                qk_acc[2 * nt2 + 1][i] = acc32_all[nt2][8 + i];
            }
        }

        float local_max = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tok = nt * 16 + half * 8 + i;
                float s = (tok < valid_in_tile) ? (qk_acc[nt][i] * softmax_scale) : -INFINITY;
                qk_acc[nt][i] = s;
                local_max = fmaxf(local_max, s);
            }
        }
        float tile_max = fmaxf(local_max, xor16_f32(local_max));
        float new_max  = fmaxf(run_max, tile_max);
        float alpha    = (run_max == -INFINITY) ? 0.0f : exp2f((run_max - new_max) * LOG2E);
        if (run_max != -INFINITY && new_max > run_max) {
            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) out_acc[dt] *= alpha;
            run_sum *= alpha;
        }
        run_max = new_max;

        f32x8 ptiles[8];
        float lsum = 0.0f, mpv = 0.0f;
        float safe_max = (new_max == -INFINITY) ? 0.0f : new_max;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = exp2f((qk_acc[nt][i] - safe_max) * LOG2E);
                lsum += p;
                ptiles[nt][i] = p;
                mpv = fmaxf(mpv, p);
            }
        }
        run_sum += lsum + xor16_f32(lsum);
        mpv = fmaxf(mpv, xor16_f32(mpv));
        uint8_t p_e8;
        float p_scale_f;
        fast_e8m0_scale(mpv, p_e8, p_scale_f);
        uint64_t p_sc64 = uint64_t(p_e8) * 0x0101010101010101ULL;
        i32x16 p_reg = pack_prob_128_fp8(ptiles, p_scale_f);

        #pragma unroll
        for (int dg = 0; dg < 16; ++dg) {
            i32x2 q0[2], q1[2], q2[2], q3[2];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int col_byte = (dg * 2 + sub) * 8;
                auto p0 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 +  0) * LDS_ROW_STRIDE + col_byte);
                auto p1 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 16) * LDS_ROW_STRIDE + col_byte);
                auto p2 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 64) * LDS_ROW_STRIDE + col_byte);
                auto p3 = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(s_cur + (tr4_t0 + 80) * LDS_ROW_STRIDE + col_byte);
                q0[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p0);
                q1[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p1);
                q2[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p2);
                q3[sub] = __builtin_amdgcn_ds_load_tr4_b64_v2i32(p3);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int dt = dg * 2 + sub;
                i32x16 v_reg = {q0[sub][0], q0[sub][1], q1[sub][0], q1[sub][1],
                                q2[sub][0], q2[sub][1], q3[sub][0], q3[sub][1], 0,0,0,0,0,0,0,0};
                int64_t v_sc = 0x3838383838383838LL;
                if (paged16_vscale != 0) {
                    uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int32_t)vsc_lo, dt);
                    uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int32_t)vsc_hi, dt);
                    v_sc = (int64_t)(uint64_t(lo) | (uint64_t(hi) << 32));
                    asm volatile("" : "+v"(v_sc));
                }
                out_acc[dt] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(
                    4, v_reg, 0, p_reg, 0, out_acc[dt],
                    0, 2, v_sc, 0, 0, (int64_t)p_sc64, false, false);
            }
        }
    }

    epilogue_write_or_partial(
        out_acc, run_max, run_sum, q_idx, split_id, num_splits, head, half, pos,
        cos_tab, sin_tab, attn_sink, out_fp8, out_scale, partial_o, partial_lse);
}

// ============================================================================
// KERNEL 1C: 100% Drop-In Unchanged v41_fp4 Contract (Prefix NVFP4 + Extend FP8)
//   - TDM Gather (m_gather_mode=1) for BOTH Prefix NVFP4 [Pc,256] AND Extend FP8 [Ps,512]!
//   - Native v_wmma_scale16 (FP4xFP8) + v_wmma_scale (FP8xFP8) for Q*K^T!
//   - Converts V in LDS to tile-uniform MXFP8 + ds_load_tr8_b64 + v_wmma_scale (K=128) for P*V
//     -> Replaces 448x BF16 WMMA (K=32) with K=128 FP8 WMMA (4x fewer PV WMMAs, 2x smaller LDS)!
// ============================================================================
__global__ __launch_bounds__(128, 1) void c4_mla_dropin_v41_kernel(
    const __hip_bfloat16* __restrict__ q_nope,     // [N, 64, 512]
    const __hip_bfloat16* __restrict__ cos_tab,    // [P, 32]
    const __hip_bfloat16* __restrict__ sin_tab,    // [P, 32]
    const int64_t*        __restrict__ positions,  // [N]
    const uint8_t*        __restrict__ ukv,        // [Pc, 256] fp4x2
    const uint8_t*        __restrict__ ukv_scale,  // [Pc, 32]  e4m3
    const uint8_t*        __restrict__ ekv,        // [Ps, 512] fp8_e4m3
    const uint8_t*        __restrict__ ekv_scale,  // [Ps, 16]  e8m0
    const int32_t*        __restrict__ indptr_p,
    const int32_t*        __restrict__ indices_p,
    const int32_t*        __restrict__ indptr_e,
    const int32_t*        __restrict__ indices_e,
    const float*          __restrict__ attn_sink,
    float                              softmax_scale,
    uint32_t                           total_pages_p,
    uint32_t                           total_pages_e,
    uint8_t*              __restrict__ out_fp8,
    uint8_t*              __restrict__ out_scale,
    float*                __restrict__ partial_o,
    float*                __restrict__ partial_lse)
{
    constexpr int KV_TILE = 128;
    constexpr int V_FP8_STRIDE = 528; // 512B + 16B pad for bank-conflict-free ds_load_tr8_b64!

    // Shared memory: 128 x 528B = 67,584 B (reused for TDM gather & FP8 V staging!)
    __shared__ __align__(128) uint8_t s_buf[KV_TILE * V_FP8_STRIDE];
    __shared__ __align__(128) int64_t s_ksc[KV_TILE][4];
    __shared__ __align__(128) float   s_row_amax[KV_TILE];

    const int split_id   = blockIdx.x;
    const int num_splits = gridDim.x;
    const int q_idx      = blockIdx.y;
    const int tid        = threadIdx.x;
    const int wave       = tid >> 5;
    const int lane       = tid & 31;
    const int lane16     = lane & 15;
    const int half       = lane >> 4;
    const int head       = wave * 16 + lane16;

    const int64_t pos = positions[q_idx];
    const __hip_bfloat16* q_head_ptr = q_nope + ((int64_t)q_idx * 64 + head) * 512;

    i32x16  q_reg[4];
    int64_t q_sc16[4];
    int32_t q_sc32[4];

    #pragma unroll
    for (int dc = 0; dc < 4; ++dc) {
        uint64_t sc16_pack = 0;
        uint32_t sc32_pack = 0;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int d0 = dc * 128 + sub * 32 + half * 16;
            float vals[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) vals[i] = float(q_head_ptr[d0 + i]);
            if (d0 >= 448) {
                int p_base = (d0 - 448) >> 1;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    float a = vals[2 * p], b = vals[2 * p + 1];
                    float c = float(cos_tab[pos * 32 + p_base + p]);
                    float s = float(sin_tab[pos * 32 + p_base + p]);
                    vals[2 * p]     = a * c - b * s;
                    vals[2 * p + 1] = a * s + b * c;
                }
            }
            int32_t dw[4];
            uint8_t e8;
            quant_mxfp8_block32(vals, dw, e8);
            q_reg[dc][sub * 4 + 0] = dw[0];
            q_reg[dc][sub * 4 + 1] = dw[1];
            q_reg[dc][sub * 4 + 2] = dw[2];
            q_reg[dc][sub * 4 + 3] = dw[3];
            uint64_t e16 = uint64_t(e8) | (uint64_t(e8) << 8);
            sc16_pack |= (e16 << (16 * sub));
            sc32_pack |= (uint32_t(e8) << (8 * sub));
        }
        q_sc16[dc] = (int64_t)sc16_pack;
        q_sc32[dc] = (int32_t)sc32_pack;
    }

    const int p_beg = indptr_p[q_idx], p_end = indptr_p[q_idx + 1];
    const int e_beg = indptr_e[q_idx], e_end = indptr_e[q_idx + 1];
    const int p_tiles = (p_end - p_beg + KV_TILE - 1) / KV_TILE;
    const int e_tiles = (e_end - e_beg + KV_TILE - 1) / KV_TILE;
    const int total_tiles = p_tiles + e_tiles;
    const int tiles_per_s = (total_tiles + num_splits - 1) / num_splits;
    const int t_beg = split_id * tiles_per_s;
    const int t_end = min(total_tiles, t_beg + tiles_per_s);

    f32x8 out_acc[32];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) out_acc[dt] = {0,0,0,0,0,0,0,0};
    float run_max = -INFINITY, run_sum = 0.0f;

    auto s_lds = (__attribute__((address_space(3))) uint8_t*)(&s_buf[0]);
    uint32_t s_u32_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(s_lds));
    auto s_ksc_lds = (__attribute__((address_space(3))) const int64_t*)(&s_ksc[0][0]);

    // ds_load_tr8_b64 lane mapping for 16 tokens x 16 FP8 dims:
    const int tr8_row = ((lane >> 3) << 2) + (lane & 3); // 0..15
    const int tr8_col = ((lane & 7) >> 2) * 8;            // 0 or 8

    for (int ti = t_beg; ti < t_end; ++ti) {
        const bool is_prefix = (ti < p_tiles);
        int valid_in_tile = 0;
        f32x8 qk_acc[8];

        if (is_prefix) {
            const int tile_base = p_beg + ti * KV_TILE;
            valid_in_tile = min(KV_TILE, p_end - tile_base);

            // 1. TDM Gather 128 x 256B NVFP4 rows into first half of s_buf (stride 272B)
            #pragma unroll
            for (int op = 0; op < 4; ++op) {
                int32_t idx8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int pos_k = tile_base + wave * 32 + op * 8 + i;
                    idx8[i] = (pos_k < p_end) ? indices_p[pos_k] : (int32_t)total_pages_p;
                }
                tdm_gather_8rows_padded<64, 5>(
                    ukv, s_u32_base + (wave * 32 + op * 8) * 272, total_pages_p, idx8);
            }
            if (tid < valid_in_tile) {
                int32_t pg = indices_p[tile_base + tid];
                const int64_t* ksc_g = reinterpret_cast<const int64_t*>(ukv_scale + (int64_t)pg * 32);
                s_ksc[tid][0] = ksc_g[0]; s_ksc[tid][1] = ksc_g[1];
                s_ksc[tid][2] = ksc_g[2]; s_ksc[tid][3] = ksc_g[3];
            } else {
                s_ksc[tid][0] = s_ksc[tid][1] = s_ksc[tid][2] = s_ksc[tid][3] = 0LL;
            }
            __builtin_amdgcn_s_wait_tensorcnt(0);
            __syncthreads();

            // 2. Q*K^T via Native v_wmma_scale16 (FP4 x FP8)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                qk_acc[nt] = {0,0,0,0,0,0,0,0};
                int tok_row = nt * 16 + lane16;
                #pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    i32x16 k_reg = {0};
                    auto k_lds = (__attribute__((address_space(3))) const int32_t*)(s_lds + tok_row * 272 + dc * 64 + half * 16);
                    k_reg[0] = k_lds[0]; k_reg[1] = k_lds[1]; k_reg[2] = k_lds[2]; k_reg[3] = k_lds[3];
                    k_reg[4] = k_lds[8]; k_reg[5] = k_lds[9]; k_reg[6] = k_lds[10]; k_reg[7] = k_lds[11];
                    qk_acc[nt] = __builtin_amdgcn_wmma_scale16_f32_16x16x128_f8f6f4(
                        4, k_reg, 0, q_reg[dc], 0, qk_acc[nt],
                        0, 2, s_ksc_lds[tok_row * 4 + dc], 0, 0, q_sc16[dc], false, false);
                }
            }

            // 3. Convert NVFP4 V -> tile-shared E8M0 FP8 V in-place into s_buf[128 x 528B]!
            //    Thread tid owns token row `tid` (128 threads = 128 rows!!)!
            //    Read row `tid`'s 256B FP4 + 32B E4M3 scale into registers before overwriting s_buf!
            uint32_t raw_fp4[64];
            uint8_t  raw_sc[32];
            float row_max = 0.0f;
            if (tid < valid_in_tile) {
                auto row_lds = (__attribute__((address_space(3))) const uint32_t*)(s_lds + tid * 272);
                #pragma unroll
                for (int w = 0; w < 64; ++w) raw_fp4[w] = row_lds[w];
                *reinterpret_cast<int64_t*>(&raw_sc[0])  = s_ksc[tid][0];
                *reinterpret_cast<int64_t*>(&raw_sc[8])  = s_ksc[tid][1];
                *reinterpret_cast<int64_t*>(&raw_sc[16]) = s_ksc[tid][2];
                *reinterpret_cast<int64_t*>(&raw_sc[24]) = s_ksc[tid][3];
                #pragma unroll
                for (int b = 0; b < 32; ++b) {
                    u32x2 si = {raw_sc[b], 0u};
                    f32x8 sd = __builtin_amdgcn_cvt_scale_pk8_f32_fp8(si, 127, 0);
                    row_max = fmaxf(row_max, sd[0] * 6.0f);
                }
            }
            s_row_amax[tid] = row_max;
            __syncthreads();
            float tile_vmax = 0.0f;
            #pragma unroll
            for (int r = 0; r < 128; ++r) tile_vmax = fmaxf(tile_vmax, s_row_amax[r]);
            int v_exp = (tile_vmax > 0.0f) ? max(-126, min(126, (int)ceilf(log2f(tile_vmax * (1.0f / 448.0f))))) : 0;
            uint8_t v_e8 = (uint8_t)(v_exp + 127);
            float v_sc_f = exp2f((float)v_exp);

            auto dst_row = (__attribute__((address_space(3))) uint32_t*)(s_lds + tid * V_FP8_STRIDE);
            if (tid < valid_in_tile) {
                #pragma unroll
                for (int b = 0; b < 32; ++b) {
                    u32x2 si = {raw_sc[b], 0u};
                    float sc_b = __builtin_amdgcn_cvt_scale_pk8_f32_fp8(si, 127, 0)[0];
                    f32x8 f0 = __builtin_amdgcn_cvt_scale_pk8_f32_fp4(raw_fp4[2 * b + 0], 0x7f7f7f7fu, 0) * sc_b;
                    f32x8 f1 = __builtin_amdgcn_cvt_scale_pk8_f32_fp4(raw_fp4[2 * b + 1], 0x7f7f7f7fu, 0) * sc_b;
                    u32x2 p0 = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(f0, v_sc_f);
                    u32x2 p1 = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(f1, v_sc_f);
                    dst_row[4 * b + 0] = p0[0];
                    dst_row[4 * b + 1] = p0[1];
                    dst_row[4 * b + 2] = p1[0];
                    dst_row[4 * b + 3] = p1[1];
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 128; ++w) dst_row[w] = 0u;
            }
            // Store tile-uniform V scale in s_ksc[0][0]
            if (tid == 0) s_ksc[0][0] = (int64_t)(uint64_t(v_e8) * 0x01010101ULL);
            __syncthreads();
        } else {
            // Extend FP8 KV [Ps, 512] + E8M0 [Ps, 16]
            const int et = ti - p_tiles;
            const int tile_base = e_beg + et * KV_TILE;
            valid_in_tile = min(KV_TILE, e_end - tile_base);

            #pragma unroll
            for (int op = 0; op < 4; ++op) {
                int32_t idx8[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int pos_k = tile_base + wave * 32 + op * 8 + i;
                    idx8[i] = (pos_k < e_end) ? indices_e[pos_k] : (int32_t)total_pages_e;
                }
                tdm_gather_8rows_padded<128, 6>(
                    ekv, s_u32_base + (wave * 32 + op * 8) * V_FP8_STRIDE, total_pages_e, idx8);
            }
            uint32_t my_esc[4] = {0,0,0,0};
            uint8_t row_max_e8 = 0;
            if (tid < valid_in_tile) {
                int32_t pg = indices_e[tile_base + tid];
                const uint32_t* esc = reinterpret_cast<const uint32_t*>(ekv_scale + (int64_t)pg * 16);
                my_esc[0] = esc[0]; my_esc[1] = esc[1]; my_esc[2] = esc[2]; my_esc[3] = esc[3];
                const uint8_t* eb = reinterpret_cast<const uint8_t*>(my_esc);
                #pragma unroll
                for (int j = 0; j < 16; ++j) if (eb[j] < 255) row_max_e8 = max(row_max_e8, eb[j]);
            }
            s_ksc[tid][0] = (int64_t)my_esc[0];
            s_ksc[tid][1] = (int64_t)my_esc[1];
            s_ksc[tid][2] = (int64_t)my_esc[2];
            s_ksc[tid][3] = (int64_t)my_esc[3];
            s_row_amax[tid] = (float)row_max_e8;
            __builtin_amdgcn_s_wait_tensorcnt(0);
            __syncthreads();

            // Q*K^T via Native v_wmma_scale_f32_16x16x128_f8f6f4 (FP8 x FP8)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                qk_acc[nt] = {0,0,0,0,0,0,0,0};
                int tok_row = nt * 16 + lane16;
                #pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    i32x16 k_reg;
                    auto k_lds = (__attribute__((address_space(3))) const int32_t*)(s_lds + tok_row * V_FP8_STRIDE + dc * 128 + half * 16);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        k_reg[4 * c + 0] = k_lds[c * 8 + 0];
                        k_reg[4 * c + 1] = k_lds[c * 8 + 1];
                        k_reg[4 * c + 2] = k_lds[c * 8 + 2];
                        k_reg[4 * c + 3] = k_lds[c * 8 + 3];
                    }
                    int32_t k_sc = (int32_t)s_ksc_lds[tok_row * 4 + dc];
                    qk_acc[nt] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                        0, k_reg, 0, q_reg[dc], 0, qk_acc[nt],
                        0, 0, k_sc, 0, 0, q_sc32[dc], false, false);
                }
            }

            // Re-normalize Extend FP8 V rows in-place to single tile-max E8M0 so ds_load_tr8_b64 + K=128 WMMA applies exact scale!
            int max_e8 = 127;
            if (valid_in_tile > 0) {
                max_e8 = 0;
                for (int r = 0; r < valid_in_tile; ++r) max_e8 = max(max_e8, (int)s_row_amax[r]);
            }
            float v_sc_f = exp2f((float)(max_e8 - 127));
            auto row_u32 = (__attribute__((address_space(3))) uint32_t*)(s_lds + tid * V_FP8_STRIDE);
            if (tid < valid_in_tile) {
                const uint8_t* eb = reinterpret_cast<const uint8_t*>(my_esc);
                #pragma unroll
                for (int g = 0; g < 16; ++g) {
                    float b_sc = exp2f((float)((int)eb[g] - 127));
                    if (eb[g] != (uint8_t)max_e8) {
                        #pragma unroll
                        for (int h8 = 0; h8 < 4; ++h8) {
                            u32x2 raw = {row_u32[g * 8 + 2 * h8 + 0], row_u32[g * 8 + 2 * h8 + 1]};
                            f32x8 fv = __builtin_amdgcn_cvt_scale_pk8_f32_fp8(raw, 127, 0) * b_sc;
                            u32x2 rq = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(fv, v_sc_f);
                            row_u32[g * 8 + 2 * h8 + 0] = rq[0];
                            row_u32[g * 8 + 2 * h8 + 1] = rq[1];
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 128; ++w) row_u32[w] = 0u;
            }
            if (tid == 0) s_ksc[0][0] = (int64_t)(uint64_t(max_e8) * 0x01010101ULL);
            __syncthreads();
        }

        // Online Softmax + Permuted-Bijection Zero-Shuffle FP8 P*V!
        // Notice: ds_load_tr8_b64 on nt=2*c (w_even) and nt=2*c+1 (w_odd) WITHOUT xor16 puts
        // [0..7, 16..23] in half=0 and [8..15, 24..31] in half=1 — IDENTICAL to packing p_tiles[2*c]
        // and p_tiles[2*c+1] WITHOUT xor16! Since both scales are tile-uniform across k=0..127,
        // the bijection pi(k) cancels out identically with ZERO ds_bpermute shuffles!
        float local_max = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tok = nt * 16 + half * 8 + i;
                float s = (tok < valid_in_tile) ? (qk_acc[nt][i] * softmax_scale) : -INFINITY;
                qk_acc[nt][i] = s;
                local_max = fmaxf(local_max, s);
            }
        }
        float tile_max = fmaxf(local_max, xor16_f32(local_max));
        float new_max  = fmaxf(run_max, tile_max);
        float alpha    = (run_max == -INFINITY) ? 0.0f : exp2f((run_max - new_max) * LOG2E);
        if (run_max != -INFINITY && new_max > run_max) {
            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) out_acc[dt] *= alpha;
            run_sum *= alpha;
        }
        run_max = new_max;

        i32x16 p_reg_biject;
        float local_sum = 0.0f, max_pv = 0.0f;
        f32x8 p_tiles[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tok = nt * 16 + half * 8 + i;
                float p = (tok < valid_in_tile && new_max > -INFINITY) ? exp2f((qk_acc[nt][i] - new_max) * LOG2E) : 0.0f;
                local_sum += p;
                p_tiles[nt][i] = p;
                max_pv = fmaxf(max_pv, p);
            }
        }
        run_sum += local_sum + xor16_f32(local_sum);
        max_pv = fmaxf(max_pv, xor16_f32(max_pv));
        int p_exp = (max_pv > 0.0f) ? max(-126, min(126, (int)ceilf(log2f(max_pv * (1.0f / 448.0f))))) : -8;
        uint8_t p_e8 = (uint8_t)(p_exp + 127);
        float p_scale_f = exp2f((float)p_exp);
        int32_t p_sc32 = (int32_t)(uint32_t(p_e8) * 0x01010101u);
        int32_t v_sc32 = (int32_t)s_ksc_lds[0];

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            u32x2 w0 = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(p_tiles[2 * c + 0], p_scale_f);
            u32x2 w1 = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(p_tiles[2 * c + 1], p_scale_f);
            p_reg_biject[4 * c + 0] = (int32_t)w0[0];
            p_reg_biject[4 * c + 1] = (int32_t)w0[1];
            p_reg_biject[4 * c + 2] = (int32_t)w1[0];
            p_reg_biject[4 * c + 3] = (int32_t)w1[1];
        }

        // P*V via 8x ds_load_tr8_b64 + 1x v_wmma_scale_f32_16x16x128_f8f6f4 per 16-dim tile!
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            i32x16 v_reg;
            int col_b = dt * 16 + tr8_col;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                auto vp = reinterpret_cast<__attribute__((address_space(3))) v2i_lds*>(
                    s_lds + (nt * 16 + tr8_row) * V_FP8_STRIDE + col_b);
                i32x2 tr = __builtin_amdgcn_ds_load_tr8_b64_v2i32(vp);
                v_reg[2 * nt + 0] = tr[0];
                v_reg[2 * nt + 1] = tr[1];
            }
            out_acc[dt] = __builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(
                0, v_reg, 0, p_reg_biject, 0, out_acc[dt],
                0, 0, v_sc32, 0, 0, p_sc32, false, false);
        }
        __syncthreads();
    }

    epilogue_write_or_partial(
        out_acc, run_max, run_sum, q_idx, split_id, num_splits, head, half, pos,
        cos_tab, sin_tab, attn_sink, out_fp8, out_scale, partial_o, partial_lse);
}

// Fast Split-KV LSE Merge + Inverse-RoPE + MXFP8 Quant
__global__ __launch_bounds__(64, 8) void c4_mla_splitk_merge_kernel(
    const float*          __restrict__ partial_o,
    const float*          __restrict__ partial_lse,
    const __hip_bfloat16* __restrict__ cos_tab,
    const __hip_bfloat16* __restrict__ sin_tab,
    const int64_t*        __restrict__ positions,
    const float*          __restrict__ attn_sink,
    int                                num_splits,
    uint8_t*              __restrict__ out_fp8,
    uint8_t*              __restrict__ out_scale)
{
    const int q_idx = blockIdx.x;
    const int head  = blockIdx.y * 2 + (threadIdx.x >> 5);
    const int lane  = threadIdx.x & 31;
    const int64_t pos = positions[q_idx];

    float g_max = attn_sink[head];
    for (int s = 0; s < num_splits; ++s) {
        int64_t bh = ((int64_t)q_idx * num_splits + s) * 64 + head;
        g_max = fmaxf(g_max, partial_lse[bh * 2 + 0]);
    }
    float g_sum = (g_max == -INFINITY) ? 0.0f : exp2f((attn_sink[head] - g_max) * LOG2E);
    float w_s[16];
    for (int s = 0; s < num_splits; ++s) {
        int64_t bh = ((int64_t)q_idx * num_splits + s) * 64 + head;
        float smax = partial_lse[bh * 2 + 0];
        float ssum = partial_lse[bh * 2 + 1];
        float alpha = (smax == -INFINITY) ? 0.0f : exp2f((smax - g_max) * LOG2E);
        w_s[s] = alpha;
        g_sum += ssum * alpha;
    }
    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    uint8_t* o_ptr  = out_fp8   + ((int64_t)q_idx * 64 + head) * 512;
    uint8_t* os_ptr = out_scale + ((int64_t)q_idx * 64 + head) * 16;

    #pragma unroll
    for (int g = 0; g < 16; ++g) {
        int d = g * 32 + lane;
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            int64_t bh = ((int64_t)q_idx * num_splits + s) * 64 + head;
            acc += partial_o[bh * 512 + d] * w_s[s];
        }
        acc *= inv_sum;
        if (g >= 14) {
            int p_idx = (g - 14) * 16 + (lane >> 1);
            float partner = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(((threadIdx.x ^ 1)) << 2, __builtin_bit_cast(int, acc)));
            float c = float(cos_tab[pos * 32 + p_idx]);
            float sn = -float(sin_tab[pos * 32 + p_idx]);
            acc = ((lane & 1) == 0) ? (acc * c - partner * sn) : (partner * sn + acc * c);
        }
        float amax = fabsf(acc);
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            float oth = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(((threadIdx.x ^ mask)) << 2, __builtin_bit_cast(int, amax)));
            amax = fmaxf(amax, oth);
        }
        uint8_t e8 = 85;
        uint8_t qbyte = 0;
        if (amax > 0.0f) {
            int exp_unb = max(-127, min(127, (int)ceilf(log2f(fmaxf(amax, 1e-10f) * (1.0f / 448.0f)))));
            e8 = (uint8_t)(exp_unb + 127);
            float sc = exp2f((float)exp_unb);
            f32x8 v8 = {acc, 0,0,0,0,0,0,0};
            u32x2 pk = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f32(v8, sc);
            qbyte = (uint8_t)(pk[0] & 0xFF);
        }
        o_ptr[d] = qbyte;
        if (lane == 0) os_ptr[g] = e8;
    }
}

extern "C" {

void launch_c4_mla_native_fp8xfp4(
    const void* q_in, const void* cos_tab, const void* sin_tab, const void* positions,
    const void* ukv, const void* ukv_kscale, const void* v_tok_scale, const void* v_blk_scale,
    const void* indptr_p, const void* indices_p, const void* attn_sink,
    float softmax_scale, int n, int d_qk, uint32_t total_pages, int num_splits, int paged16_vscale,
    void* out_fp8, void* out_scale, void* partial_o, void* partial_lse, hipStream_t stream)
{
    if (n <= 0) return;
    dim3 grid(num_splits, n, 1);
    dim3 block(128, 1, 1);
    if (d_qk == 512) {
        hipLaunchKernelGGL((c4_mla_native_fp8xfp4_kernel<512>), grid, block, 0, stream,
            (const __hip_bfloat16*)q_in, (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
            (const int64_t*)positions, (const uint8_t*)ukv, (const uint8_t*)ukv_kscale,
            (const float*)v_tok_scale, (const uint8_t*)v_blk_scale,
            (const int32_t*)indptr_p, (const int32_t*)indices_p, (const float*)attn_sink,
            softmax_scale, total_pages, (uint8_t*)out_fp8, (uint8_t*)out_scale,
            (float*)partial_o, (float*)partial_lse, paged16_vscale);
    } else {
        hipLaunchKernelGGL((c4_mla_native_fp8xfp4_kernel<576>), grid, block, 0, stream,
            (const __hip_bfloat16*)q_in, (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
            (const int64_t*)positions, (const uint8_t*)ukv, (const uint8_t*)ukv_kscale,
            (const float*)v_tok_scale, (const uint8_t*)v_blk_scale,
            (const int32_t*)indptr_p, (const int32_t*)indices_p, (const float*)attn_sink,
            softmax_scale, total_pages, (uint8_t*)out_fp8, (uint8_t*)out_scale,
            (float*)partial_o, (float*)partial_lse, paged16_vscale);
    }
    if (num_splits > 1) {
        hipLaunchKernelGGL(c4_mla_splitk_merge_kernel, dim3(n, 32, 1), dim3(64, 1, 1), 0, stream,
            (const float*)partial_o, (const float*)partial_lse,
            (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
            (const int64_t*)positions, (const float*)attn_sink, num_splits,
            (uint8_t*)out_fp8, (uint8_t*)out_scale);
    }
}

void launch_c4_mla_native_32x16x128_f4(
    const void* q_in, const void* cos_tab, const void* sin_tab, const void* positions,
    const void* ukv, const void* ukv_kscale, const void* v_blk_scale,
    const void* indptr_p, const void* indices_p, const void* attn_sink,
    float softmax_scale, int n, uint32_t total_pages, int num_splits, int paged16_vscale,
    void* out_fp8, void* out_scale, void* partial_o, void* partial_lse, hipStream_t stream)
{
    if (n <= 0) return;
    hipLaunchKernelGGL(c4_mla_native_32x16x128_f4_kernel, dim3(num_splits, n, 1), dim3(128, 1, 1), 0, stream,
        (const __hip_bfloat16*)q_in, (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
        (const int64_t*)positions, (const uint8_t*)ukv, (const uint8_t*)ukv_kscale,
        (const uint8_t*)v_blk_scale, (const int32_t*)indptr_p, (const int32_t*)indices_p,
        (const float*)attn_sink, softmax_scale, total_pages,
        (uint8_t*)out_fp8, (uint8_t*)out_scale, (float*)partial_o, (float*)partial_lse, paged16_vscale);
    if (num_splits > 1) {
        hipLaunchKernelGGL(c4_mla_splitk_merge_kernel, dim3(n, 32, 1), dim3(64, 1, 1), 0, stream,
            (const float*)partial_o, (const float*)partial_lse,
            (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
            (const int64_t*)positions, (const float*)attn_sink, num_splits,
            (uint8_t*)out_fp8, (uint8_t*)out_scale);
    }
}

void launch_c4_mla_dropin_v41(
    const void* q_nope, const void* cos_tab, const void* sin_tab, const void* positions,
    const void* ukv, const void* ukv_scale, const void* ekv, const void* ekv_scale,
    const void* indptr_p, const void* indices_p, const void* indptr_e, const void* indices_e,
    const void* attn_sink, float softmax_scale, int n, uint32_t total_pages_p, uint32_t total_pages_e,
    int num_splits, void* out_fp8, void* out_scale, void* partial_o, void* partial_lse, hipStream_t stream)
{
    if (n <= 0) return;
    hipLaunchKernelGGL(c4_mla_dropin_v41_kernel, dim3(num_splits, n, 1), dim3(128, 1, 1), 0, stream,
        (const __hip_bfloat16*)q_nope, (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
        (const int64_t*)positions, (const uint8_t*)ukv, (const uint8_t*)ukv_scale,
        (const uint8_t*)ekv, (const uint8_t*)ekv_scale,
        (const int32_t*)indptr_p, (const int32_t*)indices_p,
        (const int32_t*)indptr_e, (const int32_t*)indices_e,
        (const float*)attn_sink, softmax_scale, total_pages_p, total_pages_e,
        (uint8_t*)out_fp8, (uint8_t*)out_scale, (float*)partial_o, (float*)partial_lse);
    if (num_splits > 1) {
        hipLaunchKernelGGL(c4_mla_splitk_merge_kernel, dim3(n, 32, 1), dim3(64, 1, 1), 0, stream,
            (const float*)partial_o, (const float*)partial_lse,
            (const __hip_bfloat16*)cos_tab, (const __hip_bfloat16*)sin_tab,
            (const int64_t*)positions, (const float*)attn_sink, num_splits,
            (uint8_t*)out_fp8, (uint8_t*)out_scale);
    }
}

} // extern "C"
