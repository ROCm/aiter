// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// gfx1201 SageAttention core: INT8 QK^T and FP8 PV on WMMA with FP32 accumulation and online
// softmax, over the tensors written by gfx1201_sage_prepare. Non-causal, head dim 128, BF16 output.
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include <type_traits>

#include "aiter_stream.h"
#include "gfx1201_sage_attention.h"

using int32x2_t   = int __attribute__((ext_vector_type(2)));
using int32x8_t   = int __attribute__((ext_vector_type(8)));
using float32x8_t = float __attribute__((ext_vector_type(8)));

static constexpr int WARP              = 32;
static constexpr int WMMA_M            = 16;
static constexpr int WMMA_N            = 16;
static constexpr int WMMA_K            = 16;
static constexpr int WMMA_LANE_K       = 8;
static constexpr int BLOCK_M           = 512;
static constexpr int BLOCK_N           = 32;
static constexpr int HEAD_DIM          = 128;
static constexpr int ROWS_PER_WAVE     = 32;
static constexpr int ROW_GROUPS        = ROWS_PER_WAVE / WMMA_M;      // 2
static constexpr int NUM_WAVES         = BLOCK_M / ROWS_PER_WAVE;     // 16
static constexpr int BLOCK_SIZE        = NUM_WAVES * WARP;            // 512
static constexpr int K_THREADS_PER_ROW = HEAD_DIM / 16;               // 8
static constexpr int K_LOAD_ITEMS      = BLOCK_N * K_THREADS_PER_ROW; // 256
static constexpr int V_CHUNKS_PER_ROW  = BLOCK_N / 16;                // 2
static constexpr int V_LOAD_ITEMS      = HEAD_DIM * V_CHUNKS_PER_ROW; // 256
static constexpr int K_SUB_N           = 32;
static constexpr int N_SUB_TILES       = BLOCK_N / K_SUB_N; // 1
static constexpr int NUM_S_ACCS        = N_SUB_TILES * 2;   // 2
static constexpr int NUM_S_VALS        = NUM_S_ACCS * 8;    // 16
static constexpr int K_STEPS_QK        = HEAD_DIM / WMMA_K; // 8
static constexpr int D_CHUNKS          = HEAD_DIM / WMMA_N; // 8
static constexpr int PV_K_STEPS        = K_SUB_N / WMMA_K;  // 2
static constexpr int Q_SCALE_ROWS      = 32;
static constexpr int VEC_WIDTH         = 16;
static constexpr int LDS_PAD           = 8;
static constexpr int K_STRIDE          = HEAD_DIM + LDS_PAD;  // 136
static constexpr int V_STRIDE          = BLOCK_N + LDS_PAD;   // 40
static constexpr int LDS_K_TILE        = BLOCK_N * K_STRIDE;  // 4352
static constexpr int LDS_V_TILE        = HEAD_DIM * V_STRIDE; // 5120
static constexpr int LDS_BUFFERS       = 3;
static constexpr int LDS_V_BASE        = LDS_BUFFERS * LDS_K_TILE;
// P = exp2(s - m + log2(448)) so the row maximum lands at the top of the FP8 e4m3 range.
static constexpr float FP8_P_OFFSET = 8.807f;

// One int4 per thread moves a K row chunk (threads < 256) and a V^T row chunk (same threads).
static_assert(K_LOAD_ITEMS == V_LOAD_ITEMS && K_LOAD_ITEMS <= BLOCK_SIZE, "one load per thread");

__device__ __forceinline__ int32x2_t pack_i8x8(const int8_t* p)
{
    int32x2_t out;
    out[0] = *reinterpret_cast<const int32_t*>(p);
    out[1] = *reinterpret_cast<const int32_t*>(p + 4);
    return out;
}

__device__ __forceinline__ int32x8_t wmma_qk_i8(int32x2_t a, int32x2_t b, int32x8_t c)
{
#if defined(__gfx1201__) || defined(__gfx12__)
    // LLVM: (A_signed, A, B_signed, B, C, clamp) — signed to match FlyDSL.
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ float32x8_t wmma_pv_fp8(int32x2_t a, int32x2_t b, float32x8_t c)
{
#if defined(__gfx1201__) || defined(__gfx12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ int32x2_t pack_fp8_prob(const float p[8])
{
    // Pack 8 f32 probabilities into 8 e4m3 bytes (two i32).
    int32_t lo = 0, hi = 0;
#if defined(__gfx1201__) || defined(__gfx12__)
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[0], p[1], lo, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(p[2], p[3], lo, true);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[4], p[5], hi, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(p[6], p[7], hi, true);
#else
    (void)p;
#endif
    int32x2_t out;
    out[0] = lo;
    out[1] = hi;
    return out;
}

__device__ __forceinline__ float shfl_xor_f(float v, int mask) { return __shfl_xor(v, mask, WARP); }

__device__ __forceinline__ float exp2f_fast(float x) { return __builtin_amdgcn_exp2f(x); }

// Split workgroup barrier: signal after the LDS writes of an iteration, wait at the top of the next
// one, so the wait overlaps the WMMA work in between.
__device__ __forceinline__ void lds_barrier_signal()
{
#if defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1");
#endif
}

__device__ __forceinline__ void lds_barrier_wait()
{
#if defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_barrier_wait -1");
#endif
}

// Grid: batch * num_heads * q_tiles (q tile fastest). Block: 512 threads = 16 waves x 32 query
// rows. Three LDS buffers: compute reads buf[cur] while buf[nxt] is published from registers behind
// a split barrier (signal after the writes, wait at the top of the next iteration). The s_setprio
// calls mark the QK/max, exp/sum and PV phases so waves of the two co-resident workgroups overlap.
__global__ __launch_bounds__(BLOCK_SIZE,
                             2) void gfx1201_sage_attention_kernel(const int8_t* __restrict__ Q,
                                                                   const int8_t* __restrict__ K,
                                                                   const int8_t* __restrict__ V,
                                                                   const float* __restrict__ QScale,
                                                                   const float* __restrict__ KScale,
                                                                   const float* __restrict__ VScale,
                                                                   __hip_bfloat16* __restrict__ O,
                                                                   int batch_size,
                                                                   int padded_seq_len,
                                                                   int valid_seq_len,
                                                                   int num_heads)
{
    __shared__ int8_t lds[LDS_BUFFERS * (LDS_K_TILE + LDS_V_TILE)];

    const int tid     = (int)threadIdx.x;
    const int wave_id = tid / WARP;
    const int lane    = tid % WARP;
    const int lane16  = lane % 16;
    const int klane   = lane / 16;

    const int q_tiles          = (valid_seq_len + BLOCK_M - 1) / BLOCK_M;
    const int block_id         = (int)blockIdx.x;
    const int blocks_per_batch = q_tiles * num_heads;
    const int batch_idx        = block_id / blocks_per_batch;
    const int rem              = block_id % blocks_per_batch;
    const int head_idx         = rem / q_tiles;
    const int q_tile_idx       = rem % q_tiles;
    const int q_start          = q_tile_idx * BLOCK_M;
    const int seq              = padded_seq_len;

    int q_row[ROW_GROUPS];
    bool q_ok[ROW_GROUPS];
#pragma unroll
    for(int rg = 0; rg < ROW_GROUPS; ++rg)
    {
        q_row[rg] = q_start + wave_id * ROWS_PER_WAVE + rg * WMMA_M + lane16;
        q_ok[rg]  = q_row[rg] < valid_seq_len;
    }

    auto qk_idx = [&](int token, int col) -> long long {
        return ((((long long)batch_idx * seq + token) * num_heads + head_idx) * HEAD_DIM + col);
    };

    int32x2_t q_frags[ROW_GROUPS][K_STEPS_QK];
#pragma unroll
    for(int rg = 0; rg < ROW_GROUPS; ++rg)
    {
        const int q_safe = q_ok[rg] ? q_row[rg] : 0;
#pragma unroll
        for(int ks = 0; ks < K_STEPS_QK; ++ks)
        {
            const int q_col = ks * WMMA_K + klane * WMMA_LANE_K;
            int8_t tmp[8]   = {0, 0, 0, 0, 0, 0, 0, 0};
            if(q_ok[rg])
            {
                *reinterpret_cast<int64_t*>(tmp) =
                    *reinterpret_cast<const int64_t*>(Q + qk_idx(q_safe, q_col));
            }
            q_frags[rg][ks] = pack_i8x8(tmp);
        }
    }

    const int q_scale_blocks = seq / Q_SCALE_ROWS;
    const int q_safe0        = q_ok[0] ? q_row[0] : 0;
    const float q_scale =
        QScale[((batch_idx * num_heads + head_idx) * q_scale_blocks) + (q_safe0 / Q_SCALE_ROWS)];

    float m_running[ROW_GROUPS], l_running[ROW_GROUPS];
    float32x8_t o_acc[ROW_GROUPS][D_CHUNKS];
#pragma unroll
    for(int rg = 0; rg < ROW_GROUPS; ++rg)
    {
        m_running[rg] = -INFINITY;
        l_running[rg] = 0.f;
#pragma unroll
        for(int dc = 0; dc < D_CHUNKS; ++dc)
            o_acc[rg][dc] = (float32x8_t){0, 0, 0, 0, 0, 0, 0, 0};
    }

    // Threads < 256 each move one int4 of the K tile and one of the V^T tile per iteration.
    const int k_row        = tid / K_THREADS_PER_ROW;
    const int k_col        = (tid % K_THREADS_PER_ROW) * VEC_WIDTH;
    const int d_row        = tid / V_CHUNKS_PER_ROW;
    const int v_off        = (tid % V_CHUNKS_PER_ROW) * VEC_WIDTH;
    const int k_stride_tok = num_heads * HEAD_DIM;
    const int8_t* k_base = K + ((((long long)batch_idx * seq) * num_heads + head_idx) * HEAD_DIM) +
                           (long long)k_row * k_stride_tok + k_col;
    const int8_t* v_base =
        V + ((((long long)batch_idx * num_heads + head_idx) * HEAD_DIM + d_row) * (long long)seq) +
        v_off;
    const int k_lds_off = k_row * K_STRIDE + k_col;
    const int v_lds_off = LDS_V_BASE + d_row * V_STRIDE + v_off;

    auto safe_tile = [&](int tile) -> int { return tile < seq ? tile : 0; };

    // Tile 0 into buf 0; tile 1 stays in regs until the first loop barrier.
    int4 k_pref = make_int4(0, 0, 0, 0);
    int4 v_pref = make_int4(0, 0, 0, 0);
    if(tid < K_LOAD_ITEMS)
    {
        const int4 k0                             = *reinterpret_cast<const int4*>(k_base);
        const int4 v0                             = *reinterpret_cast<const int4*>(v_base);
        *reinterpret_cast<int4*>(lds + k_lds_off) = k0;
        *reinterpret_cast<int4*>(lds + v_lds_off) = v0;
        const int t1                              = safe_tile(BLOCK_N);
        k_pref = *reinterpret_cast<const int4*>(k_base + (long long)t1 * k_stride_tok);
        v_pref = *reinterpret_cast<const int4*>(v_base + t1);
    }
    // Using Q and q_scale here makes the compiler wait for their loads after the K/V prologue
    // loads, not inside the loop.
#pragma unroll
    for(int rg = 0; rg < ROW_GROUPS; ++rg)
#pragma unroll
        for(int ks = 0; ks < K_STEPS_QK; ++ks)
            asm volatile("" ::"v"(q_frags[rg][ks]));
    asm volatile("" ::"v"(q_scale));
    lds_barrier_signal();

    const int k_scale_blocks = seq / BLOCK_N;
    const float* k_scale_base =
        KScale + (long long)(batch_idx * num_heads + head_idx) * k_scale_blocks;

    auto process_tile = [&](int kv_start, int cur, int nxt, auto tail_tag) {
        constexpr bool MASK_TAIL = decltype(tail_tag)::value;
        lds_barrier_wait();
        __builtin_amdgcn_s_setprio(3);
        // Publish the prefetched tile into buf[nxt], then issue the tile two ahead so those
        // global loads overlap this iteration's WMMA.
        if(tid < K_LOAD_ITEMS)
        {
            *reinterpret_cast<int4*>(lds + nxt * LDS_K_TILE + k_lds_off) = k_pref;
            *reinterpret_cast<int4*>(lds + nxt * LDS_V_TILE + v_lds_off) = v_pref;
            const int t_next = safe_tile(kv_start + 2 * BLOCK_N);
            k_pref = *reinterpret_cast<const int4*>(k_base + (long long)t_next * k_stride_tok);
            v_pref = *reinterpret_cast<const int4*>(v_base + t_next);
        }
        lds_barrier_signal();

        const int8_t* k_lds = lds + cur * LDS_K_TILE;
        const int8_t* v_lds = lds + LDS_V_BASE + cur * LDS_V_TILE;

        int32x8_t s_acc[ROW_GROUPS][NUM_S_ACCS];
#pragma unroll
        for(int rg = 0; rg < ROW_GROUPS; ++rg)
#pragma unroll
            for(int i = 0; i < NUM_S_ACCS; ++i)
                s_acc[rg][i] = (int32x8_t){0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
        for(int ks = 0; ks < K_STEPS_QK; ++ks)
        {
            const int k_col_q = ks * WMMA_K + klane * WMMA_LANE_K;
            int8_t ka[8], kb[8];
            *reinterpret_cast<int64_t*>(ka) =
                *reinterpret_cast<const int64_t*>(k_lds + lane16 * K_STRIDE + k_col_q);
            *reinterpret_cast<int64_t*>(kb) =
                *reinterpret_cast<const int64_t*>(k_lds + (lane16 + 16) * K_STRIDE + k_col_q);
            int32x2_t pk_a = pack_i8x8(ka);
            int32x2_t pk_b = pack_i8x8(kb);
#pragma unroll
            for(int rg = 0; rg < ROW_GROUPS; ++rg)
            {
                s_acc[rg][0] = wmma_qk_i8(pk_a, q_frags[rg][ks], s_acc[rg][0]);
                s_acc[rg][1] = wmma_qk_i8(pk_b, q_frags[rg][ks], s_acc[rg][1]);
            }
        }

        const float k_scale     = k_scale_base[kv_start / BLOCK_N];
        const float score_scale = q_scale * k_scale;

        // Both row groups go through each softmax stage together so their cross-lane exchanges
        // share one wait.
        float raw[ROW_GROUPS][NUM_S_VALS];
        float local_max[ROW_GROUPS];
#pragma unroll
        for(int rg = 0; rg < ROW_GROUPS; ++rg)
        {
#pragma unroll
            for(int st = 0; st < NUM_S_ACCS; ++st)
#pragma unroll
                for(int item = 0; item < 8; ++item)
                    raw[rg][st * 8 + item] = (float)s_acc[rg][st][item];
            if constexpr(MASK_TAIL)
            {
#pragma unroll
                for(int item = 0; item < NUM_S_VALS; ++item)
                    if(kv_start + (item / 8) * 16 + klane * 8 + item % 8 >= valid_seq_len)
                        raw[rg][item] = -3.402823466e+38F;
            }
            float mx = raw[rg][0];
#pragma unroll
            for(int i = 1; i < NUM_S_VALS; ++i)
                mx = fmaxf(mx, raw[rg][i]);
            local_max[rg] = mx;
        }
        const float peer_max0 = shfl_xor_f(local_max[0], 16);
        const float peer_max1 = shfl_xor_f(local_max[1], 16);
        local_max[0]          = fmaxf(local_max[0], peer_max0);
        local_max[1]          = fmaxf(local_max[1], peer_max1);

        __builtin_amdgcn_s_setprio(2);

        float corr[ROW_GROUPS], local_sum[ROW_GROUPS];
        float p_vals[ROW_GROUPS][NUM_S_VALS];
#pragma unroll
        for(int rg = 0; rg < ROW_GROUPS; ++rg)
        {
            const float row_max = fmaf(local_max[rg], score_scale, -FP8_P_OFFSET);
            const float m_new   = fmaxf(m_running[rg], row_max);
            corr[rg]            = exp2f_fast(m_running[rg] - m_new);
            const float neg_m   = -m_new;
            m_running[rg]       = m_new;
            float lsum          = 0.f;
            if constexpr(!MASK_TAIL)
            {
#pragma unroll
                for(int i = 0; i < NUM_S_VALS; ++i)
                {
                    const float p = exp2f_fast(fmaf(raw[rg][i], score_scale, neg_m));
                    p_vals[rg][i] = p;
                    lsum += p;
                }
            }
            else
            {
#pragma unroll
                for(int item = 0; item < NUM_S_VALS; ++item)
                {
                    const bool key_valid =
                        kv_start + (item / 8) * 16 + klane * 8 + item % 8 < valid_seq_len;
                    const float p =
                        key_valid ? exp2f_fast(fmaf(raw[rg][item], score_scale, neg_m)) : 0.f;
                    p_vals[rg][item] = p;
                    lsum += p;
                }
            }
            local_sum[rg] = lsum;
        }
        // The sum exchange overlaps the O rescale.
        const float peer_sum0 = shfl_xor_f(local_sum[0], 16);
        const float peer_sum1 = shfl_xor_f(local_sum[1], 16);

#pragma unroll
        for(int rg = 0; rg < ROW_GROUPS; ++rg)
        {
            if(corr[rg] != 1.f)
            {
#pragma unroll
                for(int dc = 0; dc < D_CHUNKS; ++dc)
#pragma unroll
                    for(int i = 0; i < 8; ++i)
                        o_acc[rg][dc][i] *= corr[rg];
            }
        }

        __builtin_amdgcn_s_setprio(1);
        l_running[0] = corr[0] * l_running[0] + (local_sum[0] + peer_sum0);
        l_running[1] = corr[1] * l_running[1] + (local_sum[1] + peer_sum1);

        int32x2_t p_frags[ROW_GROUPS][PV_K_STEPS];
#pragma unroll
        for(int rg = 0; rg < ROW_GROUPS; ++rg)
#pragma unroll
            for(int pks = 0; pks < PV_K_STEPS; ++pks)
                p_frags[rg][pks] = pack_fp8_prob(&p_vals[rg][pks * 8]);

        // Each d chunk loads its two V fragments once and issues the first K step right away.
        int32x2_t v_frag[D_CHUNKS][PV_K_STEPS];
#pragma unroll
        for(int dc = 0; dc < D_CHUNKS; ++dc)
        {
            const int d_pos = dc * WMMA_N + lane16;
#pragma unroll
            for(int pks = 0; pks < PV_K_STEPS; ++pks)
            {
                const int token_pos = pks * WMMA_K + klane * WMMA_LANE_K;
                int8_t vb[8];
                *reinterpret_cast<int64_t*>(vb) =
                    *reinterpret_cast<const int64_t*>(v_lds + d_pos * V_STRIDE + token_pos);
                v_frag[dc][pks] = pack_i8x8(vb);
            }
#pragma unroll
            for(int rg = 0; rg < ROW_GROUPS; ++rg)
                o_acc[rg][dc] = wmma_pv_fp8(v_frag[dc][0], p_frags[rg][0], o_acc[rg][dc]);
        }
        // The last 10 WMMAs run at the lowest priority.
#pragma unroll
        for(int dc = 0; dc < D_CHUNKS; ++dc)
        {
            if(dc == 3)
                __builtin_amdgcn_s_setprio(0);
#pragma unroll
            for(int rg = 0; rg < ROW_GROUPS; ++rg)
                o_acc[rg][dc] = wmma_pv_fp8(v_frag[dc][1], p_frags[rg][1], o_acc[rg][dc]);
        }
    };

    const int full_end = (valid_seq_len / BLOCK_N) * BLOCK_N;
    int cur            = 0;
    for(int tile_start = 0; tile_start < full_end; tile_start += BLOCK_N)
    {
        const int nxt = (cur + 1 == LDS_BUFFERS) ? 0 : (cur + 1);
        process_tile(tile_start, cur, nxt, std::false_type{});
        cur = nxt;
    }
    if(full_end < valid_seq_len)
    {
        const int nxt = (cur + 1 == LDS_BUFFERS) ? 0 : (cur + 1);
        process_tile(full_end, cur, nxt, std::true_type{});
    }
    __builtin_amdgcn_s_setprio(0);

#pragma unroll
    for(int rg = 0; rg < ROW_GROUPS; ++rg)
    {
        if(!q_ok[rg])
            continue;
        const float inv_l = 1.f / l_running[rg];
#pragma unroll
        for(int dc = 0; dc < D_CHUNKS; ++dc)
        {
            const int d_col = dc * WMMA_N + klane * 8;
            const long long scale_index =
                ((long long)batch_idx * num_heads + head_idx) * HEAD_DIM + d_col;
            float vs[8];
            *reinterpret_cast<float4*>(vs) = *reinterpret_cast<const float4*>(VScale + scale_index);
            *reinterpret_cast<float4*>(vs + 4) =
                *reinterpret_cast<const float4*>(VScale + scale_index + 4);
            __hip_bfloat16 outv[8];
#pragma unroll
            for(int i = 0; i < 8; ++i)
                outv[i] = __float2bfloat16(o_acc[rg][dc][i] * inv_l * vs[i]);
            *reinterpret_cast<int4*>(O + qk_idx(q_row[rg], d_col)) = *reinterpret_cast<int4*>(outv);
        }
    }
}

void gfx1201_sage_attention_fwd_hip(const aiter_tensor_t& q_int8,
                                    const aiter_tensor_t& q_scale,
                                    const aiter_tensor_t& k_int8,
                                    const aiter_tensor_t& k_scale,
                                    const aiter_tensor_t& v_fp8,
                                    const aiter_tensor_t& v_scale,
                                    aiter_tensor_t& out,
                                    int64_t seq_len)
{
    const int batch = (int)q_int8.size(0), padded = (int)q_int8.size(1),
              heads   = (int)q_int8.size(2);
    const int q_tiles = ((int)seq_len + BLOCK_M - 1) / BLOCK_M;
    hipLaunchKernelGGL(gfx1201_sage_attention_kernel,
                       dim3(batch * q_tiles * heads),
                       dim3(BLOCK_SIZE),
                       0,
                       aiter::getCurrentHIPStream(),
                       (const int8_t*)q_int8.ptr,
                       (const int8_t*)k_int8.ptr,
                       (const int8_t*)v_fp8.ptr,
                       (const float*)q_scale.ptr,
                       (const float*)k_scale.ptr,
                       (const float*)v_scale.ptr,
                       (__hip_bfloat16*)out.ptr,
                       batch,
                       padded,
                       (int)seq_len,
                       heads);
}
