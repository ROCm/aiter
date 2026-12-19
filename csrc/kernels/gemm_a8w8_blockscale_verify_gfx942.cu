// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx942 FP8 blockscale GEMM for small M (33 to 192 rows: the verify batches of speculative decoding, 1 + K rows
// per sequence), 1 x 128 activation and 128 x 128 weight scale blocks, BF16 out. One workgroup per 128-row block
// of W holds every row of X, so each weight byte is read once per call; the device code is in
// gemm_a8w8_blockscale_verify_gfx942_kernel.inc, compiled once per MT (row tiles of 32, 2 to 6).
//
// MI300X (304 CUs), the six projections of Gemma 4 31B at M 66-192, against AITER's CK gemm_a8w8_blockscale with
// its tuned gfx942 rows: 15-25% less time over the 240 GEMMs of a decode step; in a server replaying coding-agent
// traces at 16 concurrent sessions (MTP, K = 5) the FP8 GEMMs of a batch-32 decode step 27.7 -> 21.3 ms and the
// decode step -10.2%.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <type_traits>

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "aiter_tensor.h"
#include "gemm_a8w8_blockscale_verify_gfx942.h"

namespace aiter {

namespace {

#define MT 2
namespace mt2 {
#include "gemm_a8w8_blockscale_verify_gfx942_kernel.inc"
}  // namespace mt2
#undef MT
#define MT 3
namespace mt3 {
#include "gemm_a8w8_blockscale_verify_gfx942_kernel.inc"
}  // namespace mt3
#undef MT
#define MT 4
namespace mt4 {
#include "gemm_a8w8_blockscale_verify_gfx942_kernel.inc"
}  // namespace mt4
#undef MT
#define MT 5
namespace mt5 {
#include "gemm_a8w8_blockscale_verify_gfx942_kernel.inc"
}  // namespace mt5
#undef MT
#define MT 6
namespace mt6 {
#include "gemm_a8w8_blockscale_verify_gfx942_kernel.inc"
}  // namespace mt6
#undef MT
#undef TW
#undef WM

constexpr int MAX_M = 192;

using gemm_fn = void (*)(const uint8_t*, const uint8_t*, const float*, const float*, uint16_t*, float*, int, int,
                         int, int, int, int, int, int, int*);
using reduce_fn = void (*)(const float*, uint16_t*, int, int);

void kernels(int mt, gemm_fn& gemm, reduce_fn& reduce)
{
    switch(mt)
    {
    case 2: gemm = mt2::gemm_kernel, reduce = mt2::reduce_kernel; break;
    case 3: gemm = mt3::gemm_kernel, reduce = mt3::reduce_kernel; break;
    case 4: gemm = mt4::gemm_kernel, reduce = mt4::reduce_kernel; break;
    case 5: gemm = mt5::gemm_kernel, reduce = mt5::reduce_kernel; break;
    default: gemm = mt6::gemm_kernel, reduce = mt6::reduce_kernel; break;
    }
}

}  // namespace

void gemm_a8w8_blockscale_verify_gfx942_out(const aiter_tensor_t& out,
                                            const aiter_tensor_t& XQ,
                                            const aiter_tensor_t& WQ,
                                            const aiter_tensor_t& x_scale,
                                            const aiter_tensor_t& w_scale,
                                            const aiter_tensor_t& workspace,
                                            const aiter_tensor_t& counters,
                                            int splits,
                                            int grid)
{
    const char* op = "gemm_a8w8_blockscale_verify_gfx942_out";
    AITER_CHECK(XQ.dtype() == AITER_DTYPE_fp8 && WQ.dtype() == AITER_DTYPE_fp8, op, ": FP8 X and W only");
    AITER_CHECK(x_scale.dtype() == AITER_DTYPE_fp32 && w_scale.dtype() == AITER_DTYPE_fp32, op, ": FP32 scales only");
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16, op, ": BF16 out only");
    AITER_CHECK(XQ.dim() == 2 && WQ.dim() == 2 && x_scale.dim() == 2 && w_scale.dim() == 2 && out.dim() == 2,
                op, ": 2-d operands");
    const int M = int(XQ.size(0)), K = int(XQ.size(1)), N = int(WQ.size(0));
    AITER_CHECK(M > 32 && M <= MAX_M, op, ": M in [33, 192] only");
    AITER_CHECK(N % 128 == 0 && K % 128 == 0 && WQ.size(1) == K, op, ": N and K multiples of 128, W [N, K]");
    AITER_CHECK(XQ.is_contiguous(), op, ": contiguous X");
    AITER_CHECK(WQ.stride(1) == 1 && WQ.stride(0) >= K, op, ": W rows contiguous (any row stride >= K)");
    AITER_CHECK(x_scale.size(0) == M && x_scale.size(1) == K / 128 && x_scale.stride(1) == 1,
                op, ": x_scale [M, K/128] with contiguous K blocks");
    AITER_CHECK(w_scale.size(0) == N / 128 && w_scale.size(1) == K / 128 && w_scale.is_contiguous(),
                op, ": contiguous w_scale [N/128, K/128]");
    AITER_CHECK(out.size(0) == M && out.size(1) == N && out.is_contiguous(), op, ": contiguous out [M, N]");
    AITER_CHECK(int64_t(M) * K < (int64_t(1) << 31) && int64_t(128) * WQ.stride(0) < (int64_t(1) << 31),
                op, ": X and a 128-row block of W in 32-bit offsets");
    AITER_CHECK(splits >= 0, op, ": splits >= 0 (0: stream-K)");

    const int mt  = (M + 31) / 32;  // row tiles of 32
    const int KB  = K / 128;
    // the extent of x_scale: the kernel's buffer loads past it (rows past M, K blocks past the end) read 0
    const int xs_bytes = int(((M - 1) * x_scale.stride(0) + KB) * 4);
    gemm_fn gemm;
    reduce_fn reduce;
    kernels(mt, gemm, reduce);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    uint16_t* o = static_cast<uint16_t*>(out.data_ptr());
    const uint8_t* x = static_cast<const uint8_t*>(XQ.data_ptr());
    const uint8_t* w = static_cast<const uint8_t*>(WQ.data_ptr());
    const float* xs = static_cast<const float*>(x_scale.data_ptr());
    const float* ws = static_cast<const float*>(w_scale.data_ptr());

    if(splits == 0)
    {
        // stream-K: grid workgroups over the (tile, K block) units; a shared tile's partials in the workspace
        AITER_CHECK(grid > 0, op, ": stream-K needs grid > 0");
        const int g = std::min(grid, (N / 128) * KB);
        AITER_CHECK(workspace.dtype() == AITER_DTYPE_fp32 && workspace.is_contiguous() &&
                        workspace.numel() >= size_t(g) * 2 * mt * 32 * 128,
                    op, ": stream-K workspace of grid x 2 x 32 MT x 128 FP32");
        AITER_CHECK(counters.dtype() == AITER_DTYPE_i32 && counters.is_contiguous() &&
                        counters.numel() >= size_t(N / 128),
                    op, ": stream-K counters, one zeroed int32 per 128 columns (the kernel leaves them zero)");
        gemm<<<dim3(g, 1), dim3(256), 0, stream>>>(x, w, xs, ws, o, static_cast<float*>(workspace.data_ptr()), M, N,
                                                    K, int(WQ.stride(0)), int(x_scale.stride(0)), 1, xs_bytes, 0,
                                                    static_cast<int*>(counters.data_ptr()));
        return;
    }
    const int kps = (KB + splits - 1) / splits;
    const int s   = (KB + kps - 1) / kps;
    float* part   = nullptr;
    if(s > 1)
    {
        AITER_CHECK(workspace.dtype() == AITER_DTYPE_fp32 && workspace.is_contiguous() &&
                        workspace.numel() >= size_t(s) * M * N,
                    op, ": split-K workspace of splits x M x N FP32");
        part = static_cast<float*>(workspace.data_ptr());
    }
    gemm<<<dim3(N / 128, s), dim3(256), 0, stream>>>(x, w, xs, ws, o, part, M, N, K, int(WQ.stride(0)),
                                                      int(x_scale.stride(0)), 1, xs_bytes, kps, nullptr);
    if(s > 1)
    {
        const int mn4 = M * N / 4;
        reduce<<<dim3((mn4 + 255) / 256), dim3(256), 0, stream>>>(part, o, mn4, s);
    }
}

}  // namespace aiter
