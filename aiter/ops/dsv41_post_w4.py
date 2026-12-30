# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""0-ULP Wave-4 Post/Tap seam fusions for DeepSeek-V4.1 on gfx1250:
- P1: ``mhc_post_reduce_mxfp8_tap`` (stream_mean + 32-elem MXFP8 quant in 1 launch)
- P2: ``rmsnorm_mxfp8_bf16`` (BlockSize=256, td=24 RMSNorm + BF16 RNE + 32-elem MXFP8 quant)
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import os
import threading
from pathlib import Path

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

_HIP_SRC = r"""
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr float kAmaxFloor = 1e-10f;

__device__ __forceinline__ float dpp_add_wave32(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xb1, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4e, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x167, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x16f, 15, 15, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, true, true));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    // Matches csrc/include/hip_reduce.h block_reduce<float, sum_f, 256, true> to the bit:
    // lane 31 of each wave stages to smem[wave_id], then 8-lane DPP balanced tree.
    float w = dpp_add_wave32(val);
    int wave_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    if (lane_id == 31) {
        smem[wave_id] = w;
    }
    __syncthreads();
    float acc = smem[lane_id & 7];
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0xb1, 15, 15, false));
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x4e, 15, 15, false));
    acc += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(acc), 0x167, 15, 15, false));
    return acc;
}

__device__ __forceinline__ uint16_t f32_to_bf16_opus5_bits(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
    const uint32_t res = ((bits & 0x7fffffffu) > 0x7f800000u) ? 0x7fff0000u : rounded;
    return static_cast<uint16_t>(res >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void quant_store_group32_lane8(
    const uint32_t words[4],
    uint8_t* __restrict__ row_codes,
    uint8_t* __restrict__ row_scales,
    int col_base
) {
    #pragma clang fp contract(off) reassociate(off)
    float amax = kAmaxFloor;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a0 = __uint_as_float((words[k] & 0x7fffu) << 16);
        float a1 = __uint_as_float(words[k] & 0x7fff0000u);
        amax = (a0 > amax || isnan(a0)) ? a0 : amax;
        amax = (a1 > amax || isnan(a1)) ? a1 : amax;
    }
    float d1 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0xb1, 15, 15, false));
    amax = (d1 > amax || isnan(d1)) ? d1 : amax;
    float d2 = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x4e, 15, 15, false));
    amax = (d2 > amax || isnan(d2)) ? d2 : amax;

    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    int exponent = static_cast<int>((bits >> 23) + ((bits & 0x7fffffu) != 0u ? 1u : 0u));
    exponent = min(max(exponent, 0), 255);
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(max(254 - exponent, 0)) << 23);

    uint32_t packed[2] = {0u, 0u};
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        uint32_t w0 = words[2 * d + 0];
        uint32_t w1 = words[2 * d + 1];
        auto scale_clamp = [&](uint32_t b16_shifted) -> float {
            float v = __uint_as_float(b16_shifted) * inv_scale;
            if (v < -448.0f) v = -448.0f;
            if (v >  448.0f) v =  448.0f;
            return v;
        };
        float f0 = scale_clamp((w0 & 0xffffu) << 16);
        float f1 = scale_clamp(w0 & 0xffff0000u);
        float f2 = scale_clamp((w1 & 0xffffu) << 16);
        float f3 = scale_clamp(w1 & 0xffff0000u);
        int p = 0;
        p = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, p, false);
        p = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, p, true);
        packed[d] = static_cast<uint32_t>(p);
    }
    *reinterpret_cast<uint64_t*>(row_codes + col_base) =
        static_cast<uint64_t>(packed[0]) | (static_cast<uint64_t>(packed[1]) << 32);
    if ((threadIdx.x & 3) == 0) {
        row_scales[col_base >> 5] = static_cast<uint8_t>(exponent);
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_mxfp8_bf16_round_kernel(
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint16_t* __restrict__ input,
    const uint16_t* __restrict__ weight,
    double epsilon,
    int m,
    int n,
    int64_t input_stride,
    int64_t code_stride,
    int64_t scale_stride
) {
    __shared__ union {
        float reduce_smem[8];
        uint16_t row_bf16[6144];
    } smem;

    const int64_t row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int base_warp_col = warp_id * 768 + lane_id * 8;
    const uint16_t* in_row = input + row * input_stride;

    float x_f32[24];
    float w_f32[24];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int col0 = base_warp_col + c * 256;
        if (col0 + 8 <= n) {
            const uint32_t* ip = reinterpret_cast<const uint32_t*>(in_row + col0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(weight + col0);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t iw = ip[k], ww = wp[k];
                x_f32[c * 8 + 2 * k + 0] = __uint_as_float((iw & 0xffffu) << 16);
                x_f32[c * 8 + 2 * k + 1] = __uint_as_float(iw & 0xffff0000u);
                w_f32[c * 8 + 2 * k + 0] = __uint_as_float((ww & 0xffffu) << 16);
                w_f32[c * 8 + 2 * k + 1] = __uint_as_float(ww & 0xffff0000u);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = col0 + e;
                x_f32[c * 8 + e] = (col < n) ? bf16_bits_to_f32(in_row[col]) : 0.0f;
                w_f32[c * 8 + e] = (col < n) ? bf16_bits_to_f32(weight[col]) : 0.0f;
            }
        }
    }

    float sq_sum = 0.0f;
    for (int i = 0; i < 24; ++i) {
        sq_sum += (x_f32[i] * x_f32[i]);
    }
    float total_sq = block_reduce_sum_256(sq_sum, smem.reduce_smem);
    float rcp = rsqrtf(total_sq / n + epsilon);
    __syncthreads();

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int col0 = base_warp_col + c * 256;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int col = col0 + e;
            if (col < n) {
                float val = (x_f32[c * 8 + e] * rcp) * w_f32[c * 8 + e];
                smem.row_bf16[col] = f32_to_bf16_opus5_bits(val);
            }
        }
    }
    __syncthreads();

    uint8_t* c_row = out_codes + row * code_stride;
    uint8_t* s_row = out_scales + row * scale_stride;
    for (int base = tid * 8; base < n; base += 256 * 8) {
        uint32_t words[4];
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(smem.row_bf16 + base);
        #pragma unroll
        for (int k = 0; k < 4; ++k) words[k] = src32[k];
        quant_store_group32_lane8(words, c_row, s_row, base);
    }
}

__global__ __launch_bounds__(128)
void mhc_post_reduce_mxfp8_tap_kernel(
    uint16_t* __restrict__ out_bf16,
    uint8_t* __restrict__ out_codes,
    uint8_t* __restrict__ out_scales,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    int m,
    int hidden,
    int64_t code_row_stride,
    int64_t scale_row_stride,
    int tap_col_offset
) {
    #pragma clang fp contract(off) reassociate(off)
    const int64_t idx = blockIdx.x;
    if (idx >= m) return;
    const int col = blockIdx.y * 1024 + threadIdx.x * 8;
    if (col >= hidden) return;

    float pm[4];
    float cm[16];
    #pragma unroll
    for (int s = 0; s < 4; ++s) pm[s] = post_mix[idx * 4 + s];
    #pragma unroll
    for (int i = 0; i < 16; ++i) cm[i] = comb_mix[idx * 16 + i];

    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x + idx * hidden + col);
    uint32_t xw[4] = {x32[0], x32[1], x32[2], x32[3]};
    float xf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        xf[2 * k + 0] = __uint_as_float((xw[k] & 0xffffu) << 16);
        xf[2 * k + 1] = __uint_as_float(xw[k] & 0xffff0000u);
    }

    float rf[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint32_t* r32 = reinterpret_cast<const uint32_t*>(residual + (idx * 4 + h) * hidden + col);
        uint32_t rw[4] = {r32[0], r32[1], r32[2], r32[3]};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            rf[h][2 * k + 0] = __uint_as_float((rw[k] & 0xffffu) << 16);
            rf[h][2 * k + 1] = __uint_as_float(rw[k] & 0xffff0000u);
        }
    }

    float acc_mean[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = __builtin_fmaf(xf[e], pm[s], rf[0][e] * cm[0 * 4 + s]);
            #pragma unroll
            for (int h = 1; h < 4; ++h) {
                v = __builtin_fmaf(rf[h][e], cm[h * 4 + s], v);
            }
            uint16_t sb = f32_to_bf16_opus5_bits(v);
            acc_mean[e] += bf16_bits_to_f32(sb);
        }
    }

    uint16_t out_b[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        out_b[e] = f32_to_bf16_opus5_bits(acc_mean[e] * 0.25f);
    }

    uint32_t out_words[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_words[k] = static_cast<uint32_t>(out_b[2 * k]) | (static_cast<uint32_t>(out_b[2 * k + 1]) << 16);
    }
    if (out_bf16 != nullptr) {
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_bf16 + idx * hidden + col);
        dst32[0] = out_words[0]; dst32[1] = out_words[1]; dst32[2] = out_words[2]; dst32[3] = out_words[3];
    }
    const int dst_col = tap_col_offset + col;
    quant_store_group32_lane8(
        out_words,
        out_codes + idx * code_row_stride,
        out_scales + idx * scale_row_stride,
        dst_col
    );
}

} // namespace

void launch_rmsnorm_mxfp8_bf16(
    torch::Tensor out_codes,
    torch::Tensor out_scales,
    torch::Tensor input,
    torch::Tensor weight,
    double eps
) {
    int m = input.size(0);
    int n = input.size(1);
    if (m <= 0) return;
    auto stream = at::hip::getCurrentHIPStream();
    rmsnorm_mxfp8_bf16_round_kernel<<<dim3(m), dim3(256), 0, stream>>>(
        reinterpret_cast<uint8_t*>(out_codes.data_ptr()),
        reinterpret_cast<uint8_t*>(out_scales.data_ptr()),
        reinterpret_cast<const uint16_t*>(input.data_ptr()),
        reinterpret_cast<const uint16_t*>(weight.data_ptr()),
        eps,
        m, n,
        input.stride(0),
        out_codes.stride(0),
        out_scales.stride(0)
    );
}

void launch_mhc_post_reduce_mxfp8_tap(
    c10::optional<torch::Tensor> out_bf16,
    torch::Tensor out_codes,
    torch::Tensor out_scales,
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor post_mix,
    torch::Tensor comb_mix,
    int64_t tap_col_offset
) {
    int m = x.size(0);
    int hidden = x.size(1);
    if (m <= 0) return;
    auto stream = at::hip::getCurrentHIPStream();
    dim3 grid(m, (hidden + 1023) / 1024);
    mhc_post_reduce_mxfp8_tap_kernel<<<grid, dim3(128), 0, stream>>>(
        out_bf16.has_value() ? reinterpret_cast<uint16_t*>(out_bf16->data_ptr()) : nullptr,
        reinterpret_cast<uint8_t*>(out_codes.data_ptr()),
        reinterpret_cast<uint8_t*>(out_scales.data_ptr()),
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        post_mix.data_ptr<float>(),
        comb_mix.data_ptr<float>(),
        m, hidden,
        out_codes.stride(0),
        out_scales.stride(0),
        static_cast<int>(tap_col_offset)
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_mxfp8_bf16", &launch_rmsnorm_mxfp8_bf16);
    m.def("mhc_post_reduce_mxfp8_tap", &launch_mhc_post_reduce_mxfp8_tap);
}
"""

_LOCK = threading.Lock()
_EXT = None
_COMPILE_FAILED = False
_STATS = {"p1_hits": 0, "p2_hits": 0}
_CFLAGS = ["-O3", "-ffast-math", "-fno-finite-math-only"]


def post_w4_stats() -> dict[str, int]:
    return dict(_STATS)


def _load_direct_so(so_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _default_jit_dir() -> Path:
    env_dir = os.environ.get("AITER_JIT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "aiter_jit_w4"


def get_post_w4_ext(allow_compile: bool = True):
    global _EXT, _COMPILE_FAILED
    if _EXT is not None:
        return _EXT
    if _COMPILE_FAILED:
        return None
    with _LOCK:
        if _EXT is not None:
            return _EXT
        if _COMPILE_FAILED:
            return None
        abi_sig = (
            f"{_HIP_SRC}|{torch.__version__}|{torch.version.hip}|{' '.join(_CFLAGS)}"
        )
        src_hash = hashlib.sha256(abi_sig.encode("utf-8")).hexdigest()[:12]
        mod_name = f"module_dsv41_post_w4_{src_hash}"
        jit_root = _default_jit_dir()
        bdir = jit_root / mod_name
        so_path = bdir / f"{mod_name}.so"
        ready_marker = bdir / f"{mod_name}.ready"
        # Only take the lock-free fast path after the writer rank atomically published .ready!
        if ready_marker.is_file() and so_path.is_file():
            try:
                _EXT = _load_direct_so(so_path, mod_name)
                return _EXT
            except Exception:
                logging.getLogger("aiter").warning(
                    "dsv41_post_w4 load failed", exc_info=True
                )
                _COMPILE_FAILED = True
                return None
        if not allow_compile or torch.cuda.is_current_stream_capturing():
            return None
        try:
            jit_root.mkdir(parents=True, mode=0o700, exist_ok=True)
            bdir.mkdir(parents=True, mode=0o700, exist_ok=True)
            lock_file = jit_root / f"{mod_name}.lock"
            with open(lock_file, "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    if ready_marker.is_file() and so_path.is_file():
                        _EXT = _load_direct_so(so_path, mod_name)
                        return _EXT
                    from torch.utils.cpp_extension import load_inline

                    _EXT = load_inline(
                        name=mod_name,
                        cpp_sources="",
                        cuda_sources=_HIP_SRC,
                        extra_cuda_cflags=list(_CFLAGS),
                        build_directory=str(bdir),
                        verbose=False,
                    )
                    tmp_ready = bdir / f".{mod_name}.ready.{os.getpid()}"
                    tmp_ready.write_text("ok\n", encoding="utf-8")
                    os.replace(tmp_ready, ready_marker)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            logging.getLogger("aiter").warning(
                "dsv41_post_w4 build failed: %s", exc, exc_info=True
            )
            _COMPILE_FAILED = True
            return None
        return _EXT


def _is_gfx1250(dev: torch.device) -> bool:
    if dev.type != "cuda" or torch.version.hip is None:
        return False
    return get_gfx_runtime() == "gfx1250"


def try_rmsnorm_mxfp8_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if os.environ.get("AITER_DSV41_POST_W4", "1") != "1":
        return None
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or weight.ndim != 1
        or not weight.is_contiguous()
        or x.shape[-1] != weight.shape[0]
        or x.shape[-1] % 32 != 0
        or not (4096 < x.shape[-1] <= 6144)
        or x.stride(-1) != 1
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or not _is_gfx1250(x.device)
    ):
        return None
    flat = x.reshape(-1, x.shape[-1]) if x.is_contiguous() else None
    if flat is None:
        return None
    with torch.cuda.device(x.device):
        ext = get_post_w4_ext(
            allow_compile=not torch.cuda.is_current_stream_capturing()
        )
        if ext is None:
            return None
        _m, n = flat.shape
        out_q = torch.empty(
            (*x.shape[:-1], n), dtype=torch.float8_e4m3fn, device=x.device
        )
        out_s = torch.empty(
            (*x.shape[:-1], n // 32), dtype=torch.float8_e8m0fnu, device=x.device
        )
        ext.rmsnorm_mxfp8_bf16(
            out_q.view(-1, n).view(torch.uint8),
            out_s.view(-1, n // 32).view(torch.uint8),
            flat,
            weight,
            float(eps),
        )
    _STATS["p2_hits"] += 1
    return out_q, out_s


def try_mhc_post_reduce_mxfp8_tap(
    *,
    out_bf16: torch.Tensor | None,
    out_codes: torch.Tensor,
    out_scales: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    tap_col_offset: int,
) -> bool:
    if os.environ.get("AITER_DSV41_POST_W4", "1") != "1":
        return False
    outputs = (out_codes, out_scales) + (() if out_bf16 is None else (out_bf16,))
    if (
        not all(
            isinstance(t, torch.Tensor)
            for t in (x, residual, post_mix, comb_mix, *outputs)
        )
        or x.ndim < 2
        or x.shape[-1] != 5120
        or type(tap_col_offset) is not int
        or tap_col_offset not in (0, 5120, 10240)
    ):
        return False
    hidden = x.shape[-1]
    m = x.numel() // hidden
    if (
        not x.is_cuda
        or any(
            t.device != x.device
            for t in (residual, post_mix, comb_mix, out_codes, out_scales)
            + (() if out_bf16 is None else (out_bf16,))
        )
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or post_mix.dtype != torch.float32
        or comb_mix.dtype != torch.float32
        or not 1 <= m <= 2048
        or not x.is_contiguous()
        or not residual.is_contiguous()
        or not post_mix.is_contiguous()
        or not comb_mix.is_contiguous()
        or residual.shape[-2:] != (4, hidden)
        or residual.numel() != m * 4 * hidden
        or post_mix.numel() != m * 4
        or comb_mix.numel() != m * 16
        or out_codes.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or out_scales.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or out_codes.ndim != 2
        or out_scales.ndim != 2
        or out_codes.shape[0] < m
        or out_scales.shape[0] < m
        or out_codes.shape[-1] < tap_col_offset + hidden
        or out_scales.shape[-1] < (tap_col_offset + hidden) // 32
        or out_codes.stride(0) < out_codes.shape[1]
        or out_scales.stride(0) < out_scales.shape[1]
        or out_codes.stride(0) % 16 != 0
        or out_codes.stride(-1) != 1
        or out_scales.stride(-1) != 1
        or any(t.data_ptr() % 16 for t in (x, residual, out_codes))
        or (
            out_bf16 is not None
            and (
                out_bf16.dtype != torch.bfloat16
                or out_bf16.numel() != m * hidden
                or not out_bf16.is_contiguous()
                or out_bf16.data_ptr() % 16 != 0
            )
        )
        or not _is_gfx1250(x.device)
    ):
        return False
    with torch.cuda.device(x.device):
        ext = get_post_w4_ext(
            allow_compile=not torch.cuda.is_current_stream_capturing()
        )
        if ext is None:
            return False
        ext.mhc_post_reduce_mxfp8_tap(
            None if out_bf16 is None else out_bf16.view(m, hidden),
            out_codes.view(torch.uint8),
            out_scales.view(torch.uint8),
            x.view(m, hidden),
            residual.view(m, 4, hidden),
            post_mix.view(m, 4),
            comb_mix.view(m, 4, 4),
            int(tap_col_offset),
        )
    _STATS["p1_hits"] += 1
    return True
