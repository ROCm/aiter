// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// FP8 (e4m3) blockwise-scaled GEMM for RDNA4 (gfx1201 / gfx1200), written on OPUS.
//
//   Y[M, N] = X[M, K] @ W[N, K]^T
//
// Host router only: shape-driven kid selection, the split-K heuristic, the kid dispatch
// table and the extern "C" entry points.  The device code lives in include/gfx1201/,
// mirroring how csrc/opus_gemm/opus_gemm.cu sits on top of include/gfx950|gfx942|gfx1250/.
//
// Hardware notes (gfx1201, Navi 48):
//   * wave32, wmma-128b: v_wmma_f32_16x16x16_fp8_fp8 (K = 16 per instruction)
//   * 64 KB LDS per CU, no vmem-to-lds async copy -> global->LDS goes through VGPRs
//   * no scaled mma (gfx1250 only), so blockwise scaling needs a second accumulator
//
// Two-pass convention: the device pass compiles the kernels from the header, the host pass
// defines the router, so the .so can be driven from Python through ctypes (no torch/pybind
// headers needed).
#include "gfx1201/opus_a8w8_fp8_fold_kernels_gfx1201.cuh"
#include "gfx1201/opus_a8w8_fp8_fold_arch_gfx1201.cuh"


// ---------------------------------------------------------------------------
// split-K reduction with bf16 partials: halves the partial traffic, which is 18% (256x1024)
// to 27% (128x512) of the total time for tiny shapes.  bf16 -> fp32 is exact (high half).
struct alignas(16) b8 { unsigned short x0,x1,x2,x3,x4,x5,x6,x7; };

static __device__ __forceinline__ float b2f(unsigned short h) {
    return __builtin_bit_cast(float, (unsigned int)h << 16);
}

template<typename TD>
__global__ void reduce_kernel16(const b8* __restrict__ part, TD* __restrict__ Y,
                                long n8, int spk, long gsz)
{
    for (long i = (long)__builtin_amdgcn_workgroup_id_x() * (long)__builtin_amdgcn_workgroup_size_x()
                  + (long)__builtin_amdgcn_workitem_id_x(); i < n8; i += gsz) {
        b8 cur = part[i];
        float a[8];
        a[0]=b2f(cur.x0); a[1]=b2f(cur.x1); a[2]=b2f(cur.x2); a[3]=b2f(cur.x3);
        a[4]=b2f(cur.x4); a[5]=b2f(cur.x5); a[6]=b2f(cur.x6); a[7]=b2f(cur.x7);
        for (int s = 1; s < spk; s++) {
            const b8 v = part[(long)s * n8 + i];
            a[0]+=b2f(v.x0); a[1]+=b2f(v.x1); a[2]+=b2f(v.x2); a[3]+=b2f(v.x3);
            a[4]+=b2f(v.x4); a[5]+=b2f(v.x5); a[6]+=b2f(v.x6); a[7]+=b2f(v.x7);
        }
        TD* o = Y + 8 * i;
        #pragma unroll
        for (int j = 0; j < 8; j++) o[j] = TD(a[j]);
    }
}

// Fused fold: out = fp8(t * s) in one pass.  When amax is non-null it holds
// ceil(nvec / (256 * blocks)) ... in practice fold_grid(nvec) entries, one partial max per
// workgroup; the caller reduces them (<= 4096 floats) to decide whether to raise.
extern "C" long bs_fold_grid(long nvec)
{
    long gr = (nvec + 255) / 256;
    if (gr > 4096) gr = 4096;
    return gr < 1 ? 1 : gr;
}

extern "C" int bs_fold_scale(const void* t, const void* s, void* o, long rows, int K,
                               int blk, int blk_rows, int nblk_k, float* amax,
                               void* stream)
{
    // No BS_GEMM_GFX12 guard here: that macro is 0 in the host pass, so gating the launcher
    // on it made every call fall through to the slow path.  The kernel body itself is a stub
    // on non-gfx12 targets, which is the same contract bs_gemm_launch relies on.
    const int vk = 16;                     // fp8 elements per thread (one 16 B transaction)
    const long nvec = rows * (long)(K / vk);
    const int th = 256;
    const long gr = bs_fold_grid(nvec);
    hipLaunchKernelGGL((bs_gemm::fold_kernel<bs_gemm::fp8_t>), dim3((unsigned)gr), dim3(th), 0,
                       reinterpret_cast<hipStream_t>(stream),
                       (const bs_gemm::fp8_t*)t, (const bs_gemm::fp32_t*)s,
                       (bs_gemm::fp8_t*)o, nvec, (int)(K / vk), vk, blk, blk_rows, nblk_k,
                       amax, gr, th);
    return 0;
}

extern "C" int bs_gemm_reduce16(const void* part, void* Y, long n, int spk,
                                int out_dtype, void* stream)
{
    const long n8 = n / 8;
    if (n8 <= 0) return 0;
    long gr = (n8 + 256 - 1) / 256;
    if (gr < 1) gr = 1;
    if (gr > 512) gr = 512;
    if (out_dtype == 1) {
        reduce_kernel16<bs_gemm::bf16_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::bf16_t*)Y, n8, spk, gr * 256);
    } else if (out_dtype == 2) {
        reduce_kernel16<bs_gemm::fp16_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::fp16_t*)Y, n8, spk, gr * 256);
    } else {
        reduce_kernel16<bs_gemm::fp32_t><<<gr, 256, 0, (hipStream_t)stream>>>(
            (const b8*)part, (bs_gemm::fp32_t*)Y, n8, spk, gr * 256);
    }
    return 0;
}

// split-K reduction: sum the `spk` fp32 partial tiles and write the output type
struct alignas(16) f4 { float x, y, z, w; };

template<typename TD>
__global__ void reduce_kernel(const f4* __restrict__ part, TD* __restrict__ Y,
                              long n4, int spk, long gsz)
{
    // one thread per 4 outputs: 16 B loads and an 8 B store instead of scalar traffic
    // grid-stride: a small grid keeps the launch/dispatch overhead down on tiny shapes
    for (long i = (long)__builtin_amdgcn_workgroup_id_x() * (long)__builtin_amdgcn_workgroup_size_x()
                  + (long)__builtin_amdgcn_workitem_id_x(); i < n4; i += gsz) {
        f4 acc = part[i];
        for (int s = 1; s < spk; s++) {
            const f4 v = part[(long)s * n4 + i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        TD* o = Y + 4 * i;
        o[0] = TD(acc.x); o[1] = TD(acc.y); o[2] = TD(acc.z); o[3] = TD(acc.w);
    }
}

template __global__ void reduce_kernel<bs_gemm::bf16_t>(const f4*, bs_gemm::bf16_t*, long, int, long);
template __global__ void reduce_kernel<bs_gemm::fp16_t>(const f4*, bs_gemm::fp16_t*, long, int, long);
template __global__ void reduce_kernel<float>(const f4*, float*, long, int, long);

// ============================================================================
// host pass
// ============================================================================
#ifndef __HIP_DEVICE_COMPILE__

extern "C" void bs_gemm_reduce(const void* part, void* Y, long total, int spk,
                               int out_dtype, void* stream)
{
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    const int th = 256;
    const long n4 = total / 4;                 // total is always M*N (a multiple of 4)
    // Measured: ~16 loads per thread is the sweet spot (fewer threads -> memory latency
    // bound, more -> block-dispatch bound).  On 8.4 MB this is 8.4 us vs 17.7 us for the
    // naive one-element-per-thread grid (which lands on 16k or 64k threads).
    int ept = 16 / (spk > 0 ? spk : 1);
    if (ept < 1) ept = 1;
    if (ept > 8) ept = 8;
    long gr = (n4 + (long)ept * th - 1) / ((long)ept * th);
    while (gr > 512 && ept < 16) { ept *= 2; gr = (n4 + (long)ept * th - 1) / ((long)ept * th); }
    // Floor the grid at 64 blocks, not 8.  At 8, 56 of the 64 CUs sit idle on exactly the
    // small outputs split-K exists for, and the reduce becomes latency bound rather than
    // bandwidth bound (measured 0.26 MB of partials taking 3.5 us = 73 GB/s).  Spreading the
    // same work over 64 blocks costs nothing where the partials are large and cuts the
    // marginal cost by up to 25% where they are small:
    //   128x512x7168  6.01 -> 4.49 us (-25%)      16x1024x1024  3.65 -> 3.07 us (-16%)
    //   16x1024x2048  3.66 -> 3.07 us (-16%)      256x1024x2048 6.42 -> 6.34 us (-1%)
    //   16x512x7168   2.99 -> 3.03 us (  -1%, noise)
    const long gr_min = 64;
    if (gr < gr_min) gr = gr_min;
    const long gsz = gr * th;                  // threads in flight (grid-stride step)
    using namespace bs_gemm;
    if (out_dtype == 1)
        hipLaunchKernelGGL((reduce_kernel<bf16_t>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (bf16_t*)Y, n4, spk, gsz);
    else if (out_dtype == 2)
        hipLaunchKernelGGL((reduce_kernel<fp16_t>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (fp16_t*)Y, n4, spk, gsz);
    else
        hipLaunchKernelGGL((reduce_kernel<float>), dim3((unsigned)gr), dim3(th), 0, st, (const f4*)part, (float*)Y, n4, spk, gsz);
}

// how many K splits to use for a shape (1 = no split).  Splitting pays only when the tile
// grid cannot fill the machine; measured speedups vs s=1: 256x1024x7168 s=4 -> 1.72x,
// 512x1024x7168 s=2 -> 1.36x, 1024x1024x1024 s=1 -> 1.00x.
// bf16 partials halve the reduction traffic and are worth it once the output is big
// enough to feed the vectorised reducer (measured 256x1024 +16.2%, 384x1024 +3.9%, but
// 128x512 -12.0%, where the fp32 f4 path is better).
#include "gfx1201/opus_a8w8_fp8_fold_heuristics_gfx1201.h"

using namespace bs_gemm;



extern "C" int bs_gemm_launch(const void* X, const void* W, const void* XS, const void* WS,
                              void* Y, int M, int N, int K, int out_dtype, int group_m,
                              int cfg_id, void* stream, int split_k,
                              float* /*amax*/, int* /*unused*/, void* yfinal, int /*unused2*/)
{
    using namespace bs_gemm;
    if ((M <= 0) || (N <= 0) || (K <= 0)) return -1;
    if ((K % 16) || (N % 16)) return -2;    // wmma K granularity; K/N tails are masked
    // cfg_id == -1: auto, X is row-major.  cfg_id == -3: auto, X is already packed.
    const OpusA8W8FoldPlan plan = opus_a8w8_fp8_fold_select_plan(M, N, K, cfg_id, group_m, split_k);
    cfg_id = plan.cfg_id;
    group_m = plan.group_m;

    hipStream_t s = reinterpret_cast<hipStream_t>(stream);

// `tail` is a runtime flag; K/N-multiple shapes take the unmasked (faster) instantiation

    const opus_a8w8_fp8_fold_detail::OpusA8W8FoldArgs args{
        X, W, XS, WS, Y, yfinal, M, N, K, out_dtype, group_m, split_k, s};
    {
        const opus_a8w8_fp8_fold_detail::OpusA8W8FoldKidEntry* e =
            opus_a8w8_fp8_fold_detail::fold_entry(cfg_id);
        if (e == nullptr) return -3;          // unknown kid: surface it, the Python layer raises
        const int rc = e->func(args);
        if (rc != 0) return rc;
    }
    return (int)hipGetLastError();
}

// Resolve the tile the launcher would use, without launching.  Mirrors the OPUS pattern where the
// tuned CSV stores an exact kernelId and the caller passes it back in: this is what fills that
// column, and what lets a shape -> kid table be the fast path with the compiled rules as fallback.
extern "C" int bs_gemm_recommend_cfg(int M, int N, int K, int cfg_id, int group_m, int split_k)
{
    using namespace bs_gemm;
    if ((M <= 0) || (N <= 0) || (K <= 0)) return -1;
    if ((K % 16) || (N % 16)) return -2;
    const OpusA8W8FoldPlan plan = opus_a8w8_fp8_fold_select_plan(M, N, K, cfg_id, group_m, split_k);
    return plan.cfg_id;
}

#endif  // host pass
