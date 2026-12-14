// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// Check one gfx950 FP8 x FP4 GEMM code object against a host reference.
//
//   verify <code object> <symbol> <block_m> <block_n> <threads> [nt|nn] [splits]
//
// NN kernels read B as [K, N/2]. N is rounded up to a multiple of 32 for them.
// A splits argument launches a split-K kernel with that many K ranges; -1
// launches a stream-K kernel, on min(CUs, iterations) and then on 7 workgroups.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "gfx950/opus_gemm_a8w4_nt_gfx950.cuh"

using opus_a8w4_nt::Args;

static void hip_check(hipError_t error) {
    if (error != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(error));
        std::exit(1);
    }
}

template<class T>
static T* device_buffer(size_t count, const T* input = nullptr) {
    T* result;
    hip_check(hipMalloc(&result, count * sizeof(T)));
    if (input) hip_check(hipMemcpy(result, input, count * sizeof(T), hipMemcpyHostToDevice));
    return result;
}

// Independent hardware reference: one wave and direct global loads, with
// scalar row-major scales. This isolates MFMA numerics from LDS and scale packing.
__global__ void direct_mfma_reference(Args args, const uint8_t* sa, const uint8_t* sb) {
#if defined(__gfx950__)
    using namespace opus_a8w4_nt;
    const int lane = threadIdx.x;
    const int row = blockIdx.y * 16 + lane % 16;
    const int col = blockIdx.x * 16 + lane % 16;
    const int group = lane / 16;
    F32x4 accum{};
    for (int chunk = 0; chunk < args.k; chunk += 128) {
        I32x8 fp8_regs{}, fp4_regs{};
        int32_t scale8 = 127, scale4 = 127;
        if (row < args.m) {
            const auto* ptr = args.a + int64_t(row) * args.k + chunk + group * 16;
            const auto low = *reinterpret_cast<const I32x4*>(ptr);
            const auto high = *reinterpret_cast<const I32x4*>(ptr + 64);
            fp8_regs = {low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3]};
            scale8 = sa[row * (args.k / 32) + chunk / 32 + group];
        }
        if (col < args.n) {
            const auto* ptr = args.b + int64_t(col) * (args.k / 2) + chunk / 2 + group * 16;
            const auto value = *reinterpret_cast<const I32x4*>(ptr);
            fp4_regs = {value[0], value[1], value[2], value[3], 0, 0, 0, 0};
            scale4 = sb[col * (args.k / 32) + chunk / 32 + group];
        }
        accum = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
            fp4_regs, fp8_regs, accum, 4, 0, 0, scale4, 0, scale8);
    }
    const int out_col = blockIdx.x * 16 + group * 4;
    if (row < args.m && out_col < args.n) {
        for (int i = 0; i < 4; ++i) args.out[int64_t(row) * args.n + out_col + i] = hip_bfloat16(accum[i]);
    }
#endif
}

static float fp8(uint8_t value) {
    const int exponent = (value >> 3) & 15;
    const int fraction = value & 7;
    const float magnitude = exponent == 0 ? std::ldexp(float(fraction), -9)
                                          : std::ldexp(float(8 + fraction), exponent - 10);
    return value & 128 ? -magnitude : magnitude;
}

static float fp4(uint8_t value) {
    constexpr float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return value & 8 ? -magnitude[value & 7] : magnitude[value & 7];
}

static std::vector<int32_t> pack_scales(const std::vector<uint8_t>& source, int rows, int k) {
    const int groups = (rows + 63) / 64;
    std::vector<int32_t> output((k / 128) * groups * 64);
    for (int kt = 0; kt < k / 128; ++kt) {
        for (int g = 0; g < groups; ++g) {
            for (int lane = 0; lane < 64; ++lane) {
                uint32_t packed = 0;
                for (int f = 0; f < 4; ++f) {
                    const int row = g * 64 + f * 16 + lane % 16;
                    uint32_t scale = 127;
                    if (row < rows) scale = source[row * (k / 32) + kt * 4 + lane / 16];
                    packed |= scale << (8 * f);
                }
                output[(kt * groups + g) * 64 + lane] = packed;
            }
        }
    }
    return output;
}

struct Kernel {
    hipFunction_t function;
    int block_m;
    int block_n;
    int threads;
    bool nn;
    int splits;
    hipFunction_t reduce;
    // Stream-K (splits == -1): workgroups to launch, 0 for min(CUs, iterations).
    int stream_k_groups;
};

// [N, K/2] with K packed to [K, N/2] with N packed.
static std::vector<uint8_t> to_nn(const std::vector<uint8_t>& b, int n, int k) {
    std::vector<uint8_t> output(size_t(k) * n / 2, 0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) {
            const int value = (b[size_t(i) * (k / 2) + j / 2] >> (4 * (j % 2))) & 15;
            output[size_t(j) * (n / 2) + i / 2] |= value << (4 * (i % 2));
        }
    return output;
}

enum class Inputs { Normal, Basis, SubnormalMix };

static size_t run_gemm(const Kernel& kernel, int m, int n, int k, Inputs inputs = Inputs::Normal) {
    if (kernel.nn) n = (n + 31) / 32 * 32;
    std::mt19937 random(17);
    constexpr uint8_t f8_codes[] = {0, 0x28, 0x30, 0x34, 0x38, 0x3d, 0x42, 0x49, 0x52};
    std::vector<uint8_t> a(size_t(m) * k), b(size_t(n) * k / 2);
    std::vector<uint8_t> sa(size_t(m) * k / 32), sb(size_t(n) * k / 32);
    for (auto& value : a) {
        const int index = random() % 9;
        const uint8_t code = inputs == Inputs::SubnormalMix && index == 1 ? 0x01 : f8_codes[index];
        value = code | ((random() & 1) << 7);
    }
    for (auto& value : b) value = static_cast<uint8_t>(random());
    for (auto& value : sa) value = 125 + random() % 5;
    for (auto& value : sb) value = 125 + random() % 5;
    if (inputs == Inputs::Basis) {
        std::fill(a.begin(), a.end(), 0);
        // Hit both ends of every FP8 K16 fragment, including a subnormal input.
        for (int i = 0; i < m; ++i) {
            const int col = 16 * ((i / 2) % 8) + 15 * (i % 2);
            a[size_t(i) * k + col] = i == 0 ? 0x01 : 0x38;
        }
    }
    const auto pack_a = pack_scales(sa, m, k);
    const auto pack_b = pack_scales(sb, n, k);
    const auto b_kernel = kernel.nn ? to_nn(b, n, k) : b;
    Args params = {
        device_buffer(a.size(), a.data()), device_buffer(b_kernel.size(), b_kernel.data()),
        device_buffer(pack_a.size(), pack_a.data()), device_buffer(pack_b.size(), pack_b.data()),
        device_buffer<hip_bfloat16>(size_t(m) * n), m, n, k,
    };
    const unsigned grid_x = (n + kernel.block_n - 1) / kernel.block_n;
    const unsigned grid_y = (m + kernel.block_m - 1) / kernel.block_m;
    std::vector<hip_bfloat16> observed(size_t(m) * n);
    size_t split_mismatches = 0;
    if (kernel.splits < 0) {
        // Two launches over the same workspace: the flags must be zero again
        // and the K-order reduction must give identical bits.
        hipDeviceProp_t prop;
        hip_check(hipGetDeviceProperties(&prop, 0));
        const int64_t total = int64_t(grid_x) * grid_y * (k / 128);
        const int limit = kernel.stream_k_groups ? kernel.stream_k_groups : prop.multiProcessorCount;
        const int groups = int(std::min<int64_t>(limit, total));
        opus_a8w4_nt::StreamKArgs sk{params, device_buffer<float>(size_t(groups) * kernel.block_m * kernel.block_n),
                                     device_buffer<int32_t>(groups)};
        hip_check(hipMemset(sk.flags, 0, groups * sizeof(int32_t)));
        size_t size = sizeof(sk);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &sk, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        std::vector<hip_bfloat16> first(observed.size());
        for (int launch = 0; launch < 2; ++launch) {
            hip_check(hipMemset(params.out, 0xff, observed.size() * sizeof(observed[0])));
            hip_check(hipModuleLaunchKernel(kernel.function, groups, 1, 1, kernel.threads, 1, 1, 0, nullptr, nullptr, extra));
            hip_check(hipMemcpy(launch ? observed.data() : first.data(), params.out,
                                observed.size() * sizeof(observed[0]), hipMemcpyDeviceToHost));
        }
        split_mismatches = std::memcmp(first.data(), observed.data(), observed.size() * sizeof(observed[0])) != 0;
        hip_check(hipFree(sk.partials));
        hip_check(hipFree(sk.flags));
    } else if (kernel.splits) {
        // Two launches over the same workspace must give identical bits.
        const int k_tiles = k / 128;
        const int per_split = (k_tiles + std::min(kernel.splits, k_tiles) - 1) / std::min(kernel.splits, k_tiles);
        const int splits = (k_tiles + per_split - 1) / per_split;
        opus_a8w4_nt::SplitArgs split{params, device_buffer<float>(size_t(splits) * m * n)};
        opus_a8w4_nt::SplitReduceArgs reduce{split.partials, params.out, m, n, splits};
        size_t size = sizeof(split), reduce_size = sizeof(reduce);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &split, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        void* reduce_extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &reduce, HIP_LAUNCH_PARAM_BUFFER_SIZE, &reduce_size,
                                HIP_LAUNCH_PARAM_END};
        std::vector<hip_bfloat16> first(observed.size());
        for (int launch = 0; launch < 2; ++launch) {
            hip_check(hipMemset(params.out, 0xff, observed.size() * sizeof(observed[0])));
            hip_check(hipModuleLaunchKernel(kernel.function, grid_x, grid_y, splits, kernel.threads, 1, 1,
                                            0, nullptr, nullptr, extra));
            if (splits > 1)
                hip_check(hipModuleLaunchKernel(kernel.reduce, unsigned((size_t(m) * n / 4 + 255) / 256), 1, 1,
                                                256, 1, 1, 0, nullptr, nullptr, reduce_extra));
            hip_check(hipMemcpy(launch ? observed.data() : first.data(), params.out,
                                observed.size() * sizeof(observed[0]), hipMemcpyDeviceToHost));
        }
        split_mismatches = std::memcmp(first.data(), observed.data(), observed.size() * sizeof(observed[0])) != 0;
        hip_check(hipFree(split.partials));
    } else {
        size_t size = sizeof(params);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &params, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        hip_check(hipModuleLaunchKernel(kernel.function, grid_x, grid_y, 1, kernel.threads, 1, 1,
                                        0, nullptr, nullptr, extra));
        hip_check(hipMemcpy(observed.data(), params.out, observed.size() * sizeof(observed[0]), hipMemcpyDeviceToHost));
    }

    size_t errors = split_mismatches;
    if (split_mismatches) std::fprintf(stderr, "split/stream-K: the second launch differs from the first\n");
    size_t direct_mismatches = 0;
    float worst = 0;
    double error_sq = 0;
    double reference_sq = 0;
    if (inputs == Inputs::SubnormalMix) {
        auto reference_args = params;
        reference_args.b = device_buffer(b.size(), b.data());
        reference_args.out = device_buffer<hip_bfloat16>(observed.size());
        auto* device_sa = device_buffer(sa.size(), sa.data());
        auto* device_sb = device_buffer(sb.size(), sb.data());
        direct_mfma_reference<<<dim3((n + 15) / 16, (m + 15) / 16), 64>>>(reference_args, device_sa, device_sb);
        hip_check(hipGetLastError());
        std::vector<hip_bfloat16> direct(observed.size());
        hip_check(hipMemcpy(direct.data(), reference_args.out, direct.size() * sizeof(direct[0]), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < direct.size(); ++i)
            direct_mismatches += float(direct[i]) != float(observed[i]);
        hip_check(hipFree(reference_args.out));
        hip_check(hipFree(const_cast<uint8_t*>(reference_args.b)));
        hip_check(hipFree(device_sa));
        hip_check(hipFree(device_sb));
    }
    std::vector<float> af(size_t(m) * k), bf(size_t(n) * k);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            af[size_t(i) * k + j] = std::ldexp(fp8(a[size_t(i) * k + j]), sa[i * (k / 32) + j / 32] - 127);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) {
            const int value = b[size_t(i) * (k / 2) + j / 2] >> (4 * (j % 2));
            bf[size_t(i) * k + j] = std::ldexp(fp4(value), sb[i * (k / 32) + j / 32] - 127);
        }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0;
            for (int x = 0; x < k; ++x) acc += double(af[size_t(i) * k + x]) * bf[size_t(j) * k + x];
            const float expected = float(hip_bfloat16(float(acc)));
            const float got = float(observed[size_t(i) * n + j]);
            const float error = std::abs(expected - got);
            error_sq += double(error) * error;
            reference_sq += double(expected) * expected;
            worst = std::max(worst, error);
            // The basis test is exact. For a random reduction the GPU and
            // host sum in different orders, with BF16 output rounding.
            const float tolerance = inputs == Inputs::Basis ? 0 : 0.01f + 0.008f * std::abs(expected);
            if (!std::isfinite(got) || error > tolerance) {
                if (errors == 0 && inputs != Inputs::SubnormalMix)
                    std::fprintf(stderr, "first mismatch %d,%d: got %g expected %g\n", i, j, got, expected);
                ++errors;
            }
        }
    }
    const double relative_l2 = reference_sq ? std::sqrt(error_sq / reference_sq) : 0;
    std::printf("gemm,%d,%d,%d,%d,%zu,%g,%.8g,%zu\n", m, n, k, int(inputs), errors, worst, relative_l2,
                direct_mismatches);
    hip_check(hipFree(const_cast<uint8_t*>(params.a)));
    hip_check(hipFree(const_cast<uint8_t*>(params.b)));
    hip_check(hipFree(const_cast<int32_t*>(params.a_scale)));
    hip_check(hipFree(const_cast<int32_t*>(params.b_scale)));
    hip_check(hipFree(params.out));
    if (inputs == Inputs::SubnormalMix)
        return split_mismatches || direct_mismatches || !std::isfinite(relative_l2) || relative_l2 > 0.002;
    return errors;
}

int main(int argc, char** argv) {
    const bool layout_ok = argc < 7 || !std::strcmp(argv[6], "nt") || !std::strcmp(argv[6], "nn");
    if (argc < 6 || argc > 8 || !layout_ok) {
        std::fprintf(stderr, "usage: verify <code object> <symbol> <block_m> <block_n> <threads> [nt|nn] [splits]\n");
        return 2;
    }
    hipModule_t module;
    Kernel kernel{};
    hip_check(hipModuleLoad(&module, argv[1]));
    hip_check(hipModuleGetFunction(&kernel.function, module, argv[2]));
    kernel.block_m = std::atoi(argv[3]);
    kernel.block_n = std::atoi(argv[4]);
    kernel.threads = std::atoi(argv[5]);
    kernel.nn = argc >= 7 && !std::strcmp(argv[6], "nn");
    kernel.splits = argc == 8 ? std::atoi(argv[7]) : 0;
    if (kernel.splits > 0)
        hip_check(hipModuleGetFunction(&kernel.reduce, module, (std::string(argv[2]) + "_reduce").c_str()));
    auto run_all = [&]() {
        return run_gemm(kernel, 16, 16, 128, Inputs::Basis) +
               run_gemm(kernel, 1, 16, 128) +
               run_gemm(kernel, 193, 144, 384) +
               run_gemm(kernel, 271, 272, 640) +
               run_gemm(kernel, 512, 512, 1024) +
               run_gemm(kernel, 143, 272, 7168) +
               run_gemm(kernel, 271, 272, 640, Inputs::SubnormalMix);
    };
    size_t errors = run_all();
    if (kernel.splits < 0) {
        // Few workgroups: each one also runs whole tiles and two partial ones.
        kernel.stream_k_groups = 7;
        errors += run_all();
    }
    hip_check(hipModuleUnload(module));
    std::printf("%s: %s\n", argv[2], errors ? "FAIL" : "PASS");
    return errors != 0;
}
