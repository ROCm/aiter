# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 value conversions and scaled-store half-type fallback (HIP, no CK).

Run with --compile-only to instantiate every path without allocating a GPU.
The runtime check covers all BF16 bit patterns, FP16 controls and RNE ties.
"""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

SOURCE = r"""
#include <hip/hip_runtime.h>
#include "aiter_opus_plus.h"

template <typename T>
__global__ void widen(const T* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = opus::cast<opus::fp32_t>(input[i]);
}

__global__ void narrow(const float* input, opus::bf16_t* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = opus::cast<opus::bf16_t>(input[i], opus::number<0>{});
}

template <typename T>
__global__ void scaled(const T* input, unsigned char* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 2 + 1 < n) {
        opus::vector_t<T, 2> v{input[i * 2], input[i * 2 + 1]};
        auto result = aiter::scaled_cast<opus::fp8_t>(v, 1.0f);
        output[i * 2] = __builtin_bit_cast(unsigned char, result[0]);
        output[i * 2 + 1] = __builtin_bit_cast(unsigned char, result[1]);
    }
}

template __global__ void widen<opus::bf16_t>(const opus::bf16_t*, float*, int);
template __global__ void widen<opus::fp16_t>(const opus::fp16_t*, float*, int);
template __global__ void widen<opus::fp32_t>(const opus::fp32_t*, float*, int);
template __global__ void scaled<opus::bf16_t>(const opus::bf16_t*, unsigned char*, int);
template __global__ void scaled<opus::fp16_t>(const opus::fp16_t*, unsigned char*, int);
template __global__ void scaled<opus::fp32_t>(const opus::fp32_t*, unsigned char*, int);

#ifndef AITER_CAST_COMPILE_ONLY
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>

torch::Tensor convert(torch::Tensor input, int operation) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 1);
    const int n = input.numel();
    auto stream = c10::hip::getCurrentHIPStream();
    auto output = torch::empty_like(input, input.options().dtype(
        operation == 0 ? torch::kFloat32 : operation == 1 ? torch::kBFloat16 : torch::kUInt8));
    if (operation == 1) {
        TORCH_CHECK(input.scalar_type() == torch::kFloat32);
        narrow<<<(n + 255) / 256, 256, 0, stream>>>(input.data_ptr<float>(),
            reinterpret_cast<opus::bf16_t*>(output.data_ptr()), n);
    } else {
        TORCH_CHECK(operation == 0 || operation == 2);
        TORCH_CHECK(n % 2 == 0);
#define LAUNCH(T) if (operation == 0) { widen<T><<<(n + 255) / 256, 256, 0, stream>>>( \
    reinterpret_cast<const T*>(input.data_ptr()), output.data_ptr<float>(), n); } \
    else { scaled<T><<<(n + 255) / 256, 256, 0, stream>>>( \
    reinterpret_cast<const T*>(input.data_ptr()), output.data_ptr<unsigned char>(), n); }
        if (input.scalar_type() == torch::kBFloat16) { LAUNCH(opus::bf16_t); }
        else if (input.scalar_type() == torch::kFloat16) { LAUNCH(opus::fp16_t); }
        else { TORCH_CHECK(input.scalar_type() == torch::kFloat32); LAUNCH(opus::fp32_t); }
#undef LAUNCH
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess);
    return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("convert", &convert); }
#endif
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--clang", default="/opt/rocm/llvm/bin/clang++")
    parser.add_argument("--arch", default="gfx942")
    args = parser.parse_args()
    include = Path(__file__).resolve().parents[1] / "csrc/include"
    if args.compile_only:
        with tempfile.TemporaryDirectory(prefix="opus-cast-") as tmp:
            source = Path(tmp) / "probe.hip"
            source.write_text(SOURCE)
            subprocess.run(
                [
                    args.clang,
                    "-x",
                    "hip",
                    "--offload-arch=" + args.arch,
                    "--cuda-device-only",
                    "-nogpulib",
                    "-std=c++20",
                    "-fsyntax-only",
                    "-DAITER_CAST_COMPILE_ONLY=1",
                    "-I" + str(include),
                    str(source),
                ],
                check=True,
            )
        print("PASS: BF16/FP16/FP32 loads, RNE store and scaled vector stores compile")
        return

    import torch
    from torch.utils.cpp_extension import load_inline

    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("Runtime checks require a ROCm GPU; use --compile-only on CPU")
    os.environ.setdefault("MAX_JOBS", "2")
    module = load_inline(
        name="opus_bf16_cast_regression",
        cpp_sources="",
        cuda_sources=SOURCE,
        extra_include_paths=[str(include)],
        extra_cuda_cflags=["-std=c++20"],
        with_cuda=True,
    )
    # Exhaustive BF16 and FP16 encodings include signed zero, subnormals, infinities
    # and NaNs. Compare NaN classification separately from numeric equality.
    for dtype in (torch.bfloat16, torch.float16):
        encoded = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        x = encoded.view(dtype).cuda()
        expected = x.float()
        actual = module.convert(x, 0)
        assert torch.equal(torch.isnan(actual), torch.isnan(expected))
        finite = ~torch.isnan(expected)
        assert torch.equal(
            actual[finite].view(torch.int32), expected[finite].view(torch.int32)
        )
    x = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.00390625,
            1.01171875,
            -1.00390625,
            -1.01171875,
            float("inf"),
            -float("inf"),
        ],
        device="cuda",
    )
    assert torch.equal(module.convert(x, 0).view(torch.int32), x.view(torch.int32))
    assert torch.equal(
        module.convert(x, 1).view(torch.int16), x.bfloat16().view(torch.int16)
    )
    # Exact values in all three input dtypes isolate the scaled-store fallback.
    x = torch.tensor([0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0], device="cuda")
    expected = module.convert(x, 2)
    assert torch.equal(module.convert(x.bfloat16(), 2), expected)
    assert torch.equal(module.convert(x.half(), 2), expected)
    torch.cuda.synchronize()
    print(
        "PASS: 65536 BF16 + 65536 FP16 encodings, 10 FP32/RNE values, 8 scaled values"
    )


if __name__ == "__main__":
    main()
