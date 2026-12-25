// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "aiter_stream.h"
#include "fused_split_gdr_update.h"

namespace aiter {

__device__ __forceinline__ float hip_softplus(float x, float beta, float inv_beta, float threshold)
{
    const float beta_x = beta * x;
    return (beta_x <= threshold) ? inv_beta * logf(1.0f + expf(beta_x)) : x;
}

__device__ __forceinline__ float hip_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void load_bf16x2(
    float* __restrict__ smem, const __hip_bfloat16* __restrict__ src, int base, int K, int BK)
{
    if(base + 1 < K)
    {
        const uint32_t packed   = *reinterpret_cast<const uint32_t*>(src + base);
        const __hip_bfloat16* v = reinterpret_cast<const __hip_bfloat16*>(&packed);
        smem[base]              = static_cast<float>(v[0]);
        smem[base + 1]          = static_cast<float>(v[1]);
    }
    else if(base < K)
    {
        smem[base] = static_cast<float>(src[base]);
        if(base + 1 < BK)
        {
            smem[base + 1] = 0.0f;
        }
    }
    else
    {
        if(base < BK)
        {
            smem[base] = 0.0f;
        }
        if(base + 1 < BK)
        {
            smem[base + 1] = 0.0f;
        }
    }
}

template <int CHUNK>
__device__ __forceinline__ int lds_padded_idx(int idx)
{
    return idx + idx / CHUNK;
}

template <int CHUNK>
__device__ __forceinline__ void
load_bf16x2_padded_fast(float* __restrict__ smem, const __hip_bfloat16* __restrict__ src, int base)
{
    const int p0            = lds_padded_idx<CHUNK>(base);
    const int p1            = lds_padded_idx<CHUNK>(base + 1);
    const uint32_t packed   = *reinterpret_cast<const uint32_t*>(src + base);
    const __hip_bfloat16* v = reinterpret_cast<const __hip_bfloat16*>(&packed);
    smem[p0]                = static_cast<float>(v[0]);
    smem[p1]                = static_cast<float>(v[1]);
}

template <int CHUNK>
__device__ __forceinline__ void load_bf16x2_padded(
    float* __restrict__ smem, const __hip_bfloat16* __restrict__ src, int base, int K, int BK)
{
    // Host enforces K % 4 == 0 and base = 2 * lane is even, so base < K implies base + 1 < K.
    if(base + 1 < K)
    {
        load_bf16x2_padded_fast<CHUNK>(smem, src, base);
    }
    else
    {
        if(base < BK)
        {
            smem[lds_padded_idx<CHUNK>(base)] = 0.0f;
        }
        if(base + 1 < BK)
        {
            smem[lds_padded_idx<CHUNK>(base + 1)] = 0.0f;
        }
    }
}

template <int BK, int BV, bool USE_INITIAL_STATE, bool USE_QK_L2NORM>
__global__ __launch_bounds__(BV) void fused_split_gdr_update_kernel(
    const __hip_bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ dt_bias,
    float softplus_beta,
    float softplus_threshold,
    const __hip_bfloat16* __restrict__ b_gate,
    __hip_bfloat16* __restrict__ o,
    float* __restrict__ h0_source,
    const int32_t* __restrict__ h0_indices,
    int T,
    int key_dim,
    int value_dim,
    int64_t stride_x_batch,
    int64_t stride_x_dim,
    int64_t stride_x_seq,
    int64_t stride_o_batch,
    int64_t stride_o_seq,
    int64_t stride_o_head,
    int64_t stride_o_dim,
    int B,
    int H,
    int HV,
    int K,
    int V_dim,
    float scale)
{
    static_assert(BK % 4 == 0, "BK must be divisible by 4");
    static_assert(BK >= 16, "BK must be >= 16 for K_SPLIT=4");

    constexpr int BK_QTR      = BK / 4;
    constexpr int BK4_QTR     = BK_QTR / 4;
    constexpr int BV_OUT      = BV / 4;
    constexpr int SMEM_PAD    = (BK_QTR % 32 == 0) ? 1 : 0;
    constexpr int SMEM_STRIDE = BK_QTR + SMEM_PAD;
    constexpr int SMEM_SIZE   = SMEM_STRIDE * 4;

    const int i_v  = blockIdx.y;
    const int i_nh = blockIdx.z;
    const int i_n  = i_nh / HV;
    const int i_hv = i_nh % HV;
    const int i_h  = i_hv / (HV / H);
    const int lane = threadIdx.x;

    const int v_idx           = lane & (BV_OUT - 1);
    const int k_split         = lane >> 4;
    const int v_col           = i_v * BV_OUT + v_idx;
    const int k_start_logical = k_split * BK_QTR;
    const int k_start         = k_split * SMEM_STRIDE;

    __shared__ float smem_k[SMEM_SIZE];
    __shared__ float smem_q[SMEM_SIZE];

    const float a_log_val   = A_log[i_hv];
    const float dt_bias_val = static_cast<float>(dt_bias[i_hv]);

    float4 h_vec[BK4_QTR];
#pragma unroll
    for(int i = 0; i < BK4_QTR; i++)
    {
        h_vec[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if constexpr(USE_INITIAL_STATE)
    {
        const int32_t idx = h0_indices[i_n];
        if(idx >= 0)
        {
            const int K4          = K / 4;
            const float4* h0_base = reinterpret_cast<const float4*>(
                h0_source + static_cast<int64_t>(idx) * HV * K4 * V_dim * 4 +
                static_cast<int64_t>(i_hv) * K4 * V_dim * 4);
            const int kg_start = k_start_logical / 4;
#pragma unroll
            for(int i = 0; i < BK4_QTR; i++)
            {
                if(kg_start + i < K4 && v_col < V_dim)
                {
                    h_vec[i] = h0_base[(kg_start + i) * V_dim + v_col];
                }
            }
        }
    }

    const float neg_exp_A_log     = -expf(a_log_val);
    const float inv_softplus_beta = 1.0f / softplus_beta;

    const int q_dim_off = i_h * K;
    const int k_dim_off = key_dim + i_h * K;
    const int v_dim_off = 2 * key_dim + i_hv * V_dim;

    const __hip_bfloat16* x_base = mixed_qkv + static_cast<int64_t>(i_n) * stride_x_batch;
    const __hip_bfloat16* p_a    = a + static_cast<int64_t>(i_n) * T * HV + i_hv;
    const __hip_bfloat16* p_b    = b_gate + static_cast<int64_t>(i_n) * T * HV + i_hv;
    __hip_bfloat16* p_o =
        o + static_cast<int64_t>(i_n) * stride_o_batch + static_cast<int64_t>(i_hv) * stride_o_head;

    const bool use_vec2 = (stride_x_dim == 1);

    for(int t = 0; t < T; t++)
    {
        const __hip_bfloat16* x_t = x_base + static_cast<int64_t>(t) * stride_x_seq;

        if(use_vec2)
        {
            if constexpr(SMEM_PAD)
            {
                if(K == BK)
                {
#pragma unroll
                    for(int base = 2 * lane; base < BK; base += 2 * BV)
                    {
                        load_bf16x2_padded_fast<BK_QTR>(smem_k, x_t + k_dim_off, base);
                        load_bf16x2_padded_fast<BK_QTR>(smem_q, x_t + q_dim_off, base);
                    }
                }
                else
                {
#pragma unroll
                    for(int base = 2 * lane; base < BK; base += 2 * BV)
                    {
                        load_bf16x2_padded<BK_QTR>(smem_k, x_t + k_dim_off, base, K, BK);
                        load_bf16x2_padded<BK_QTR>(smem_q, x_t + q_dim_off, base, K, BK);
                    }
                }
            }
            else
            {
#pragma unroll
                for(int base = 2 * lane; base < BK; base += 2 * BV)
                {
                    load_bf16x2(smem_k, x_t + k_dim_off, base, K, BK);
                    load_bf16x2(smem_q, x_t + q_dim_off, base, K, BK);
                }
            }
        }
        else
        {
            for(int i = lane; i < BK; i += BV)
            {
                const float q_val =
                    (i < K)
                        ? static_cast<float>(x_t[static_cast<int64_t>(q_dim_off + i) * stride_x_dim])
                        : 0.0f;
                const float k_val =
                    (i < K)
                        ? static_cast<float>(x_t[static_cast<int64_t>(k_dim_off + i) * stride_x_dim])
                        : 0.0f;
                if constexpr(SMEM_PAD)
                {
                    smem_q[i + i / BK_QTR] = q_val;
                    smem_k[i + i / BK_QTR] = k_val;
                }
                else
                {
                    smem_q[i] = q_val;
                    smem_k[i] = k_val;
                }
            }
        }

        const __hip_bfloat16 v_raw =
            v_col < V_dim ? x_t[static_cast<int64_t>(v_dim_off + v_col) * stride_x_dim]
                          : __hip_bfloat16{};
        const __hip_bfloat16 a_raw = p_a[static_cast<int64_t>(t) * HV];
        const __hip_bfloat16 b_raw = p_b[static_cast<int64_t>(t) * HV];

        __syncthreads();

        // Phase 1: Pipelined K-L2-norm + Delta dot
        float4 k_cache[BK4_QTR];
        float k_inv_norm = 1.0f;
        float dot_partial;
        {
            float dp   = 0.0f;
            float k_sq = 0.0f;

            float pf0 = smem_k[k_start], pf1 = smem_k[k_start + 1];
            float pf2 = smem_k[k_start + 2], pf3 = smem_k[k_start + 3];

#pragma unroll
            for(int i = 0; i < BK4_QTR; i++)
            {
                const float s0 = pf0, s1 = pf1, s2 = pf2, s3 = pf3;

                if(i + 1 < BK4_QTR)
                {
                    const int k0_next = k_start + (i + 1) * 4;
                    pf0               = smem_k[k0_next];
                    pf1               = smem_k[k0_next + 1];
                    pf2               = smem_k[k0_next + 2];
                    pf3               = smem_k[k0_next + 3];
                }

                k_cache[i] = make_float4(s0, s1, s2, s3);
                dp += h_vec[i].x * s0 + h_vec[i].y * s1 + h_vec[i].z * s2 + h_vec[i].w * s3;
                if constexpr(USE_QK_L2NORM)
                {
                    k_sq += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                }
            }
            dp += __shfl_xor(dp, 16, 64);
            dp += __shfl_xor(dp, 32, 64);
            if constexpr(USE_QK_L2NORM)
            {
                k_sq += __shfl_xor(k_sq, 16, 64);
                k_sq += __shfl_xor(k_sq, 32, 64);
                k_inv_norm = rsqrtf(k_sq + 1e-6f);
            }
            dot_partial = dp;
        }

        float v_local   = static_cast<float>(v_raw);
        const float a_t = static_cast<float>(a_raw);
        const float b_t = static_cast<float>(b_raw);

        const float sp =
            hip_softplus(a_t + dt_bias_val, softplus_beta, inv_softplus_beta, softplus_threshold);
        const float g     = neg_exp_A_log * sp;
        const float exp_g = expf(g);
        const float beta  = hip_sigmoid(b_t);

        v_local -= dot_partial * exp_g * k_inv_norm;
        v_local *= beta;

        // Phase 2: Fused Decay + State update (reuse cached K, no LDS re-read)
        {
            const float kv = k_inv_norm * v_local;
#pragma unroll
            for(int i = 0; i < BK4_QTR; i++)
            {
                h_vec[i].x = h_vec[i].x * exp_g + k_cache[i].x * kv;
                h_vec[i].y = h_vec[i].y * exp_g + k_cache[i].y * kv;
                h_vec[i].z = h_vec[i].z * exp_g + k_cache[i].z * kv;
                h_vec[i].w = h_vec[i].w * exp_g + k_cache[i].w * kv;
            }
        }

        // Phase 3: Pipelined Q-L2-norm + Output dot (Q already in smem_q)
        {
            float out_partial = 0.0f;
            float q_sq        = 0.0f;

            float qf0 = smem_q[k_start], qf1 = smem_q[k_start + 1];
            float qf2 = smem_q[k_start + 2], qf3 = smem_q[k_start + 3];

#pragma unroll
            for(int i = 0; i < BK4_QTR; i++)
            {
                const float s0 = qf0, s1 = qf1, s2 = qf2, s3 = qf3;

                if(i + 1 < BK4_QTR)
                {
                    const int k0_next = k_start + (i + 1) * 4;
                    qf0               = smem_q[k0_next];
                    qf1               = smem_q[k0_next + 1];
                    qf2               = smem_q[k0_next + 2];
                    qf3               = smem_q[k0_next + 3];
                }

                out_partial +=
                    h_vec[i].x * s0 + h_vec[i].y * s1 + h_vec[i].z * s2 + h_vec[i].w * s3;
                if constexpr(USE_QK_L2NORM)
                {
                    q_sq += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                }
            }
            out_partial += __shfl_xor(out_partial, 16, 64);
            out_partial += __shfl_xor(out_partial, 32, 64);
            float q_inv_norm = 1.0f;
            if constexpr(USE_QK_L2NORM)
            {
                q_sq += __shfl_xor(q_sq, 16, 64);
                q_sq += __shfl_xor(q_sq, 32, 64);
                q_inv_norm = rsqrtf(q_sq + 1e-6f);
            }
            const float o_local = out_partial * q_inv_norm * scale;

            if(k_split == 0 && v_col < V_dim)
            {
                p_o[static_cast<int64_t>(t) * stride_o_seq +
                    static_cast<int64_t>(v_col) * stride_o_dim] =
                    static_cast<__hip_bfloat16>(o_local);
            }
        }
    }

    if constexpr(USE_INITIAL_STATE)
    {
        const int32_t idx = h0_indices[i_n];
        if(idx >= 0)
        {
            const int K4    = K / 4;
            float4* h0_base = reinterpret_cast<float4*>(
                h0_source + static_cast<int64_t>(idx) * HV * K4 * V_dim * 4 +
                static_cast<int64_t>(i_hv) * K4 * V_dim * 4);
            const int kg_start = k_start_logical / 4;
#pragma unroll
            for(int i = 0; i < BK4_QTR; i++)
            {
                if(kg_start + i < K4 && v_col < V_dim)
                {
                    h0_base[(kg_start + i) * V_dim + v_col] = h_vec[i];
                }
            }
        }
    }
}

#define LAUNCH_KS(BK_CT, USE_INIT, USE_L2)                                                       \
    hipLaunchKernelGGL(                                                                          \
        (fused_split_gdr_update_kernel<BK_CT, BV_VAL, USE_INIT, USE_L2>),                        \
        dim3(grid),                                                                              \
        dim3(block),                                                                             \
        0,                                                                                       \
        stream,                                                                                  \
        reinterpret_cast<const __hip_bfloat16*>(mixed_qkv.data_ptr()),                           \
        reinterpret_cast<float*>(A_log.data_ptr()),                                              \
        reinterpret_cast<const __hip_bfloat16*>(a.data_ptr()),                                   \
        reinterpret_cast<const __hip_bfloat16*>(dt_bias.data_ptr()),                             \
        softplus_beta,                                                                           \
        softplus_threshold,                                                                      \
        reinterpret_cast<const __hip_bfloat16*>(b_gate.data_ptr()),                              \
        reinterpret_cast<__hip_bfloat16*>(o.data_ptr()),                                         \
        use_initial_state ? reinterpret_cast<float*>(initial_state_source.data_ptr()) : nullptr, \
        reinterpret_cast<int32_t*>(initial_state_indices_ptr.data_ptr()),                        \
        T,                                                                                       \
        key_dim,                                                                                 \
        value_dim,                                                                               \
        stride_x_batch,                                                                          \
        stride_x_dim,                                                                            \
        stride_x_seq,                                                                            \
        stride_o_batch,                                                                          \
        stride_o_seq,                                                                            \
        stride_o_head,                                                                           \
        stride_o_dim,                                                                            \
        B,                                                                                       \
        H,                                                                                       \
        HV,                                                                                      \
        K,                                                                                       \
        V,                                                                                       \
        scale)

#define DISPATCH_KS_BOOL(BK_CT)                            \
    if(use_initial_state && use_qk_l2norm_in_kernel)       \
    {                                                      \
        LAUNCH_KS(BK_CT, true, true);                      \
    }                                                      \
    else if(use_initial_state && !use_qk_l2norm_in_kernel) \
    {                                                      \
        LAUNCH_KS(BK_CT, true, false);                     \
    }                                                      \
    else if(!use_initial_state && use_qk_l2norm_in_kernel) \
    {                                                      \
        LAUNCH_KS(BK_CT, false, true);                     \
    }                                                      \
    else                                                   \
    {                                                      \
        LAUNCH_KS(BK_CT, false, false);                    \
    }

void fused_split_gdr_update(aiter_tensor_t& mixed_qkv,
                            aiter_tensor_t& A_log,
                            aiter_tensor_t& a,
                            aiter_tensor_t& dt_bias,
                            aiter_tensor_t& b_gate,
                            aiter_tensor_t& initial_state_source,
                            aiter_tensor_t& initial_state_indices,
                            int key_dim,
                            int value_dim,
                            int num_heads_qk,
                            int num_heads_v,
                            int head_dim,
                            float softplus_beta,
                            float softplus_threshold,
                            float scale,
                            bool use_qk_l2norm_in_kernel,
                            aiter_tensor_t& output)
{
    AITER_CHECK(mixed_qkv.is_gpu(), "mixed_qkv must be CUDA/HIP tensor");
    AITER_CHECK(A_log.is_gpu(), "A_log must be CUDA/HIP tensor");
    AITER_CHECK(a.is_gpu(), "a must be CUDA/HIP tensor");
    AITER_CHECK(dt_bias.is_gpu(), "dt_bias must be CUDA/HIP tensor");
    AITER_CHECK(b_gate.is_gpu(), "b_gate must be CUDA/HIP tensor");
    AITER_CHECK(mixed_qkv.dtype() == AITER_DTYPE_bf16, "mixed_qkv must be bfloat16");
    AITER_CHECK(A_log.dtype() == AITER_DTYPE_fp32, "A_log must be float32");
    AITER_CHECK(a.dtype() == AITER_DTYPE_bf16, "a must be bfloat16");
    AITER_CHECK(dt_bias.dtype() == AITER_DTYPE_bf16, "dt_bias must be bfloat16");
    AITER_CHECK(b_gate.dtype() == AITER_DTYPE_bf16, "b_gate must be bfloat16");
    AITER_CHECK(mixed_qkv.dim() == 3, "mixed_qkv must be 3-D (B, dim, T)");

    HipDeviceGuard device_guard(mixed_qkv.device_id);

    const int B   = mixed_qkv.size(0);
    const int dim = mixed_qkv.size(1);
    const int T   = mixed_qkv.size(2);
    const int H   = num_heads_qk;
    const int HV  = num_heads_v;
    const int K   = head_dim;
    const int V   = head_dim;

    AITER_CHECK(H > 0 && HV > 0, "num_heads_qk/num_heads_v must be > 0");
    AITER_CHECK(HV >= H, "num_heads_v must be >= num_heads_qk");
    AITER_CHECK(HV % H == 0, "num_heads_v must be divisible by num_heads_qk");
    AITER_CHECK(dim == 2 * key_dim + value_dim, "mixed_qkv dim mismatch");
    AITER_CHECK(K % 4 == 0, "head_dim must be divisible by 4");
    AITER_CHECK(A_log.numel() == HV, "A_log shape mismatch");
    AITER_CHECK(dt_bias.numel() == HV, "dt_bias shape mismatch");
    AITER_CHECK(a.numel() == static_cast<int64_t>(B) * T * HV, "a shape mismatch");
    AITER_CHECK(b_gate.numel() == static_cast<int64_t>(B) * T * HV, "b_gate shape mismatch");

    bool use_initial_state = initial_state_source.numel() > 0;
    if(use_initial_state)
    {
        AITER_CHECK(initial_state_source.is_gpu(), "initial_state_source must be CUDA/HIP tensor");
        AITER_CHECK(initial_state_source.dtype() == AITER_DTYPE_fp32,
                    "initial_state_source must be float32");
        AITER_CHECK(initial_state_source.dim() == 5,
                    "initial_state_source must be 5-D swizzled tensor");
        AITER_CHECK(initial_state_source.size(1) == HV, "initial_state_source HV mismatch");
        AITER_CHECK(initial_state_source.size(2) * 4 == K, "initial_state_source K/4 mismatch");
        AITER_CHECK(initial_state_source.size(3) == V, "initial_state_source V mismatch");
        AITER_CHECK(initial_state_source.size(4) == 4, "initial_state_source last dim must be 4");
        AITER_CHECK(initial_state_indices.numel() == B,
                    "initial_state_indices must be provided with shape [B]");
        AITER_CHECK(initial_state_indices.is_gpu(),
                    "initial_state_indices must be CUDA/HIP tensor");
        AITER_CHECK(initial_state_indices.dtype() == AITER_DTYPE_i32,
                    "initial_state_indices must be int32");
    }

    if(scale <= 0.0f)
    {
        scale = 1.0f / std::sqrt(static_cast<float>(K));
    }

    // Output is pre-allocated by the Python side and passed in (Python owns
    // all I/O memory; C only computes). The Python wrapper also guarantees
    // initial_state_indices is a valid [B] int32 tensor when initial state is
    // used, so no default allocation happens here.
    aiter_tensor_t& o = output;
    AITER_CHECK(o.is_gpu(), "output must be CUDA/HIP tensor");
    AITER_CHECK(o.dtype() == AITER_DTYPE_bf16, "output must be bfloat16");
    AITER_CHECK(o.size(0) == B && o.size(1) == T && o.size(2) == HV && o.size(3) == V,
                "output shape mismatch");

    aiter_tensor_t& initial_state_indices_ptr = initial_state_indices;

    int bk_runtime = 1;
    while(bk_runtime < K)
    {
        bk_runtime <<= 1;
    }
    AITER_CHECK((K + bk_runtime - 1) / bk_runtime == 1, "NK > 1 unsupported");

    constexpr int BV_VAL = 64;
    constexpr int BV_OUT = BV_VAL / 4;
    dim3 grid(1, (V + BV_OUT - 1) / BV_OUT, B * HV);
    dim3 block(BV_VAL);

    const int64_t stride_x_batch = mixed_qkv.stride(0);
    const int64_t stride_x_dim   = mixed_qkv.stride(1);
    const int64_t stride_x_seq   = mixed_qkv.stride(2);
    const int64_t stride_o_batch = o.stride(0);
    const int64_t stride_o_seq   = o.stride(1);
    const int64_t stride_o_head  = o.stride(2);
    const int64_t stride_o_dim   = o.stride(3);
    auto stream                  = aiter::getCurrentHIPStream();

    if(bk_runtime == 128)
    {
        DISPATCH_KS_BOOL(128);
    }
    else if(bk_runtime == 64)
    {
        DISPATCH_KS_BOOL(64);
    }
    else if(bk_runtime == 256)
    {
        DISPATCH_KS_BOOL(256);
    }
    else if(bk_runtime == 32)
    {
        DISPATCH_KS_BOOL(32);
    }
    else
    {
        AITER_CHECK(false, "Unsupported BK: ", bk_runtime);
    }
}

#undef DISPATCH_KS_BOOL
#undef LAUNCH_KS

} // namespace aiter
