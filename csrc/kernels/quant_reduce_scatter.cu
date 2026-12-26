// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Two-rank first-dim reduce-scatter with an FP6 payload (QuantReduceScatter).
//
// Each rank holds its partial of all 2R rows, inp [2R, H] bf16, and gets
// out [R, H] = inp_self[rank rows] + inp_peer[rank rows]. Only the peer's half
// crosses the link: each rank quantizes the rows its peer owns (OCP FP6 e2m3,
// one bf16 scale a 64 values) into its own IPC staging buffer; after one
// barrier the peer reads them, dequantizes, adds its own exact bf16 half in
// fp32 and rounds once to bf16.
//
// Ordering. The barrier is end_sync<2, false> of the CustomAllreduce signal
// protocol: a system-scope release store of the block's flag to both ranks,
// then a system-scope acquire fence after the peer's flag is seen (LLVM
// AMDGPUUsage, "Memory Model GFX942" / GFX950: the release writes back and
// waits for the block's earlier global stores, the acquire invalidates the
// caches the later loads use). The staging buffers are uncached IPC memory.
//
// Slots. The staging buffer has two slots; block b uses slot
// (self_sg->_flag[b] & 1), the parity of its signal counter, which every sync
// on block b advances once on both ranks. Block b writes a slot again only
// after its counter advanced by two, i.e. after a later sync of block b that
// the peer's block b also reached; on the peer that sync is in a later kernel
// of the same stream, so the peer has finished reading the slot. This needs
// every kernel that uses this CustomAllreduce's signals to run in one stream
// order on each rank: do not call it on a side stream while other kernels on
// the same signals run on another stream. Unit j (1024 values of a row)
// always maps to block j % 80, whatever R.
//
// Non-finite inputs give non-finite or arbitrary outputs in their 64-value
// block. A block whose max magnitude is below about 7.5 * 2^-126 has a scale
// whose inverse overflows: its values come out wrong by up to twice that max
// (an absolute error below 2^-122).
#include "custom_all_reduce.cuh"
#include "aiter_stream.h"
#include "aiter_tensor.h"

using fptr_t = int64_t;

namespace aiter {
namespace quant_rs {

constexpr int kRowBlocks = kMaxBlocks; // unit j -> block j % kRowBlocks

DINLINE float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DINLINE float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
DINLINE uint32_t f2bf(float f)
{
    // round to nearest even (inputs are finite sums of finite bf16 values)
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}
DINLINE uint32_t pack_bf(float lo, float hi) { return f2bf(lo) | (f2bf(hi) << 16); }

DINLINE float absmax4(uint4 v)
{
    float m = fmaxf(fmaxf(fabsf(bf_lo(v.x)), fabsf(bf_hi(v.x))), fmaxf(fabsf(bf_lo(v.y)), fabsf(bf_hi(v.y))));
    float n = fmaxf(fmaxf(fabsf(bf_lo(v.z)), fabsf(bf_hi(v.z))), fmaxf(fabsf(bf_lo(v.w)), fabsf(bf_hi(v.w))));
    return fmaxf(m, n);
}

// ---------------------------------------------------------------------------
// FP6 codec (OCP e2m3: 1 sign, 2 exponent bits with bias 1, 3 mantissa bits,
// max 7.5, subnormal step 1/8, no inf / nan) with one bf16 scale a 64 values
// (amax / 7.5, rounded UP to bf16 so the block max never clips): 6.25 bits a
// value, 800 B a 1024-value unit. Unit layout: 64 lanes x 12 B (16 six-bit
// codes a lane) at u * 768, scales (16 bf16) at scale_off + u * 32. The
// software codec rounds RNE (rintf on a power-of-two step).
constexpr float kFp6Max = 7.5f;
// The hardware fp6 converts are gfx950 instructions; elsewhere the HW variant
// compiles to the software codec (the same numbers in another bit layout,
// which both ranks share).
#if defined(__gfx950__)
constexpr bool kHasFp6Cvt = true;
#else
constexpr bool kHasFp6Cvt = false;
#endif

DINLINE uint32_t fp6_code(float v)
{
    float a       = fminf(fabsf(v), kFp6Max);
    uint32_t eb   = max(__float_as_uint(a) >> 23, 127u); // exponent field, >= 2^0
    float step    = __uint_as_float((eb - 3u) << 23);    // 2^(e-3)
    float istep   = __uint_as_float((257u - eb) << 23);  // 2^(3-e)
    float r       = rintf(a * istep) * step;             // RNE to the e2m3 grid
    uint32_t c    = r < 1.f ? static_cast<uint32_t>(r * 8.f) : (__float_as_uint(r) >> 20) - 1008u;
    uint32_t sgn  = (v < 0.f && c != 0u) ? 32u : 0u;
    return c | sgn;
}

DINLINE float fp6_val(uint32_t c)
{
    uint32_t m = c & 31u;
    float f    = m < 8u ? static_cast<float>(m) * 0.125f : __uint_as_float((m + 1008u) << 20);
    return (c & 32u) ? -f : f;
}

// 4 values (2 bf16 words) -> 24 bits
DINLINE uint32_t q6x4(uint32_t w0, uint32_t w1, float inv)
{
    return fp6_code(bf_lo(w0) * inv) | (fp6_code(bf_hi(w0) * inv) << 6) | (fp6_code(bf_lo(w1) * inv) << 12) |
           (fp6_code(bf_hi(w1) * inv) << 18);
}

// 24 bits (4 values) + 2 local bf16 words -> 2 output bf16 words
DINLINE void add6x4(uint32_t g, uint32_t l0, uint32_t l1, float s, uint32_t& o0, uint32_t& o1)
{
    o0 = pack_bf(bf_lo(l0) + fp6_val(g) * s, bf_hi(l0) + fp6_val(g >> 6) * s);
    o1 = pack_bf(bf_lo(l1) + fp6_val(g >> 12) * s, bf_hi(l1) + fp6_val(g >> 18) * s);
}

struct __attribute__((aligned(4))) u32x3
{
    uint32_t x, y, z;
};

typedef float qrs_v16f __attribute__((ext_vector_type(16)));
typedef float qrs_v32f __attribute__((ext_vector_type(32)));
typedef unsigned qrs_v6u __attribute__((ext_vector_type(6)));

DINLINE float clamp6(float v) { return fminf(fmaxf(v, -kFp6Max), kFp6Max); }

// HW: gfx950's v_cvt_scalef32_2xpk16_fp6_f32 / v_cvt_scalef32_pk32_f32_fp6
// (scale 1.0: the bf16 scale is applied in fp32 around them, as in the
// software codec; RNE, the input clamped to +-7.5 first). The encoder
// interleaves its two sources (code 2k = src0[k], 2k+1 = src1[k]; measured on
// gfx950), so a lane's even values go in src0[0..7], its odd values in
// src1[0..7], zeros above: their 16 codes are the low 96 bits (value i at
// bits 6i), the 12 B a lane stores; the decoder is sequential (value k from
// bits 6k) and runs with the high 3 dwords zero.
template <int U, bool HW>
__global__ void __launch_bounds__(1024, 1) qrs_fp6_kernel(RankSignals sg,
                                                         Signal* self_sg,
                                                         const uint4* __restrict__ inp,
                                                         uint4* __restrict__ out,
                                                         uint8_t* self_buf,
                                                         uint8_t* peer_buf,
                                                         int rank,
                                                         int R,
                                                         int64_t scale_off,
                                                         int64_t slot_bytes)
{
    constexpr int H     = U * 1024;
    constexpr int rowU4 = H / 8;
    constexpr int segU4 = 128;
    const int NU        = R * U;
    const int lane      = threadIdx.x & 63;
    const int wave      = threadIdx.x >> 6;
    const int W         = blockDim.x >> 6;
    const int peer      = rank ^ 1;
    {
        // the slot: the parity of this block's signal counter, read before this
        // kernel's own sync advances it (only block b writes _flag[b])
        const int64_t off = (self_sg->_flag[blockIdx.x] & 1u) ? slot_bytes : 0;
        self_buf += off;
        peer_buf += off;
    }

    // ---- phase 1: quantize the peer's rows into my staging buffer ----
    {
        u32x3* dq        = reinterpret_cast<u32x3*>(self_buf);
        uint16_t* dscale = reinterpret_cast<uint16_t*>(self_buf + scale_off);
        for(int j = blockIdx.x + kRowBlocks * wave; j < NU; j += kRowBlocks * W)
        {
            const uint4* src = inp + (size_t)(peer * R + j / U) * rowU4 + (j % U) * segU4;
            uint4 v0         = src[2 * lane];
            uint4 v1         = src[2 * lane + 1];
            float m          = fmaxf(absmax4(v0), absmax4(v1));
            m                = fmaxf(m, __shfl_xor(m, 1, 64));
            m                = fmaxf(m, __shfl_xor(m, 2, 64)); // 4 lanes = 64 values
            uint32_t sb      = __float_as_uint(m * (1.f / kFp6Max));
            if(sb & 0xffffu)
                sb = (sb + 0x10000u) & 0xffff0000u; // round up to bf16 (positive, finite)
            float s   = __uint_as_float(sb);
            float inv = s > 0.f ? 1.f / s : 0.f;
            u32x3 q;
            if constexpr(HW && kHasFp6Cvt)
            {
                const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                qrs_v16f x, z;
#pragma unroll
                for(int i = 0; i < 8; ++i)
                {
                    // the encoder interleaves its sources: code 2k = x[k], 2k+1 = z[k]
                    x[i]     = clamp6(bf_lo(w[i]) * inv); // value 2i
                    z[i]     = clamp6(bf_hi(w[i]) * inv); // value 2i+1
                    x[i + 8] = 0.f;
                    z[i + 8] = 0.f;
                }
                qrs_v6u r = __builtin_amdgcn_cvt_scalef32_2xpk16_fp6_f32(x, z, 1.0f);
                q.x = r[0];
                q.y = r[1];
                q.z = r[2];
            }
            else
            {
                uint32_t g0 = q6x4(v0.x, v0.y, inv);
                uint32_t g1 = q6x4(v0.z, v0.w, inv);
                uint32_t g2 = q6x4(v1.x, v1.y, inv);
                uint32_t g3 = q6x4(v1.z, v1.w, inv);
                q.x = g0 | (g3 << 24);
                q.y = g1 | ((g3 >> 8) << 24);
                q.z = g2 | ((g3 >> 16) << 24);
            }
            dq[(size_t)j * 64 + lane] = q;
            if((lane & 3) == 0)
                dscale[(size_t)j * 16 + (lane >> 2)] = static_cast<uint16_t>(sb >> 16);
        }
    }

    end_sync<2, false>(sg, self_sg, rank);

    // ---- phase 2: my rows = my exact half + the peer's dequantized half ----
    {
        const u32x3* sq        = reinterpret_cast<const u32x3*>(peer_buf);
        const uint16_t* sscale = reinterpret_cast<const uint16_t*>(peer_buf + scale_off);
        for(int j = blockIdx.x + kRowBlocks * wave; j < NU; j += kRowBlocks * W)
        {
            const int seg    = (j % U) * segU4;
            const uint4* loc = inp + (size_t)(rank * R + j / U) * rowU4 + seg;
            u32x3 q          = sq[(size_t)j * 64 + lane];
            uint32_t sbits   = sscale[(size_t)j * 16 + (lane >> 2)];
            uint4 l0         = loc[2 * lane];
            uint4 l1         = loc[2 * lane + 1];
            float s          = __uint_as_float(sbits << 16);
            uint4 o0, o1;
            if constexpr(HW && kHasFp6Cvt)
            {
                qrs_v6u r;
                r[0] = q.x;
                r[1] = q.y;
                r[2] = q.z;
                r[3] = 0u;
                r[4] = 0u;
                r[5] = 0u;
                qrs_v32f f = __builtin_amdgcn_cvt_scalef32_pk32_f32_fp6(r, 1.0f);
                o0.x = pack_bf(bf_lo(l0.x) + f[0] * s, bf_hi(l0.x) + f[1] * s);
                o0.y = pack_bf(bf_lo(l0.y) + f[2] * s, bf_hi(l0.y) + f[3] * s);
                o0.z = pack_bf(bf_lo(l0.z) + f[4] * s, bf_hi(l0.z) + f[5] * s);
                o0.w = pack_bf(bf_lo(l0.w) + f[6] * s, bf_hi(l0.w) + f[7] * s);
                o1.x = pack_bf(bf_lo(l1.x) + f[8] * s, bf_hi(l1.x) + f[9] * s);
                o1.y = pack_bf(bf_lo(l1.y) + f[10] * s, bf_hi(l1.y) + f[11] * s);
                o1.z = pack_bf(bf_lo(l1.z) + f[12] * s, bf_hi(l1.z) + f[13] * s);
                o1.w = pack_bf(bf_lo(l1.w) + f[14] * s, bf_hi(l1.w) + f[15] * s);
            }
            else
            {
                uint32_t g0 = q.x & 0xffffffu, g1 = q.y & 0xffffffu, g2 = q.z & 0xffffffu;
                uint32_t g3 = (q.x >> 24) | ((q.y >> 24) << 8) | ((q.z >> 24) << 16);
                add6x4(g0, l0.x, l0.y, s, o0.x, o0.y);
                add6x4(g1, l0.z, l0.w, s, o0.z, o0.w);
                add6x4(g2, l1.x, l1.y, s, o1.x, o1.y);
                add6x4(g3, l1.z, l1.w, s, o1.z, o1.w);
            }
            uint4* orow       = out + (size_t)(j / U) * rowU4 + seg;
            orow[2 * lane]     = o0;
            orow[2 * lane + 1] = o1;
        }
    }

}

template <int U, bool HW>
static void launch_fp6(dim3 grid, dim3 block, hipStream_t stream, aiter::CustomAllreduce* fa, const uint4* inp,
                       uint4* out, uint8_t* self_buf, uint8_t* peer_buf, int R, int64_t scale_off,
                       int64_t slot_bytes)
{
    qrs_fp6_kernel<U, HW><<<grid, block, 0, stream>>>(
        fa->sg_, fa->self_sg_, inp, out, self_buf, peer_buf, fa->rank_, R, scale_off, slot_bytes);
}

} // namespace quant_rs

// inp [2R, H] bf16, out [R, H] bf16 (contiguous, 16-B aligned, H 4096 / 5120 /
// 7168 / 8192); self_buf / peer_buf: this rank's and the peer's IPC staging
// buffer, each two slots slot_bytes apart; a slot holds the codes (768 B a
// 1024-value unit) and, from scale_off, the scales (32 B a unit).
// hw_cvt: gfx950's hardware fp6 converts (another bit layout of the same
// numbers; the software codec on other targets); false: the software codec.
void two_rank_quant_reduce_scatter(fptr_t _fa,
                                   const aiter_tensor_t& inp,
                                   const aiter_tensor_t& out,
                                   int64_t self_buf,
                                   int64_t peer_buf,
                                   int64_t scale_off,
                                   int64_t slot_bytes,
                                   bool hw_cvt)
{
    auto fa = reinterpret_cast<aiter::CustomAllreduce*>(_fa);
    if(fa->world_size_ != 2)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: two ranks only");
    if(inp.dtype() != AITER_DTYPE_bf16 || out.dtype() != AITER_DTYPE_bf16 ||
       !inp.is_contiguous() || !out.is_contiguous() || inp.dim() != 2 || out.dim() != 2)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: 2-D contiguous bf16 only");
    // the kernel runs on the current device's stream with the communicator's
    // signals: both tensors must be on that GPU (not the CPU, not another GPU)
    int dev = -1;
    if(!inp.is_gpu() || out.device_id != inp.device_id || hipGetDevice(&dev) != hipSuccess ||
       inp.device_id != dev)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: inp and out must be on the current GPU");
    int64_t R = out.size(0), H = out.size(1);
    if(inp.size(0) != 2 * R || inp.size(1) != H)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: inp must be [2R, H], out [R, H]");
    const int64_t U = H / 1024;
    if(scale_off < R * U * 768 || scale_off % 16 != 0)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: scale_off too small or unaligned");
    if(slot_bytes < scale_off + R * U * 32 || slot_bytes % 16 != 0)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: slot_bytes too small or unaligned");
    if(reinterpret_cast<uintptr_t>(inp.data_ptr()) % 16 || reinterpret_cast<uintptr_t>(out.data_ptr()) % 16)
        throw std::invalid_argument("two_rank_quant_reduce_scatter: 16-B aligned tensors only");
    if(R == 0)
        return;
    const int64_t NU = R * U;
    const int W      = static_cast<int>(std::min<int64_t>(16, (NU + quant_rs::kRowBlocks - 1) / quant_rs::kRowBlocks));
    dim3 grid(static_cast<unsigned>(std::min<int64_t>(NU, quant_rs::kRowBlocks)));
    dim3 block(64 * W);
    HipDeviceGuard guard(inp.device_id);
    hipStream_t stream = aiter::getCurrentHIPStream();
    auto* ip = reinterpret_cast<const uint4*>(inp.data_ptr());
    auto* op = reinterpret_cast<uint4*>(out.data_ptr());
    auto* sb = reinterpret_cast<uint8_t*>(self_buf);
    auto* pb = reinterpret_cast<uint8_t*>(peer_buf);
#define QRS_CASE(P)                                                                                           \
    case P * 1024:                                                                                            \
        if(hw_cvt)                                                                                            \
            quant_rs::launch_fp6<P, true>(grid, block, stream, fa, ip, op, sb, pb, R, scale_off, slot_bytes);  \
        else                                                                                                  \
            quant_rs::launch_fp6<P, false>(grid, block, stream, fa, ip, op, sb, pb, R, scale_off, slot_bytes); \
        break;
    switch(H)
    {
        QRS_CASE(4)
        QRS_CASE(5)
        QRS_CASE(7)
        QRS_CASE(8)
    default: throw std::invalid_argument("two_rank_quant_reduce_scatter: H must be 4096, 5120, 7168 or 8192");
    }
#undef QRS_CASE
}

} // namespace aiter
