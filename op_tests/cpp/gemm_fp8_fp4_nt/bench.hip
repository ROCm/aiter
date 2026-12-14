// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// Time and check gfx950 FP8 x FP4 GEMM code objects on a shape list.
//
//   bench <kernels.txt> <shapes.txt> [--check] [--ms N]
//
// kernels.txt: "name path symbol block_m block_n threads [nt|nn] [splits]" per line.
// NN kernels get the same B transposed to [K, N/2] and skip shapes with N % 32.
// A splits column marks a split-K kernel, launched with that many K ranges
// and followed by its <symbol>_reduce kernel; the timing covers both.
// Splits -1 marks a stream-K kernel, launched on min(CUs, iterations) workgroups.
// shapes.txt:  "m n k [name,name,...]" per line. Without names every kernel runs.
// Output: "RESULT,m,n,k,name,us,tflops,status".

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Args {
    const uint8_t* a;
    const uint8_t* b;
    const int32_t* a_scale;
    const int32_t* b_scale;
    hip_bfloat16* out;
    int32_t m;
    int32_t n;
    int32_t k;
};
static_assert(sizeof(Args) == 56);

#define CHECK(x)                                                                    \
    do {                                                                            \
        hipError_t e_ = (x);                                                        \
        if(e_ != hipSuccess) {                                                      \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            std::exit(1);                                                           \
        }                                                                           \
    } while(0)

__device__ uint32_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return uint32_t(x);
}

// Mode 0: E4M3FN without NaN. Mode 1: any byte. Mode 2: E8M0 words in [124, 130].
__global__ void fill(uint8_t* p, size_t count, uint64_t seed, int mode) {
    for(size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
        i += size_t(gridDim.x) * blockDim.x) {
        uint32_t v = mix(seed * 0x9e3779b97f4a7c15ull + i);
        if(mode == 0) {
            v &= 0xff;
            if((v & 0x7f) == 0x7f) v ^= 1;
        } else if(mode == 2) {
            v = 124 + v % 7;
        }
        p[i] = uint8_t(v);
    }
}

// [N, K/2] with K packed to [K, N/2] with N packed, one output byte per thread.
__global__ void to_nn(const uint8_t* b, uint8_t* out, int n, int k) {
    const size_t count = size_t(k) * (n / 2);
    for(size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count;
        i += size_t(gridDim.x) * blockDim.x) {
        const int kk = int(i / (n / 2));
        const int col = int(i % (n / 2)) * 2;
        const int shift = 4 * (kk % 2);
        const int lo = (b[size_t(col) * (k / 2) + kk / 2] >> shift) & 15;
        const int hi = (b[size_t(col + 1) * (k / 2) + kk / 2] >> shift) & 15;
        out[i] = uint8_t(lo | (hi << 4));
    }
}

using I32x4 = int32_t __attribute__((ext_vector_type(4)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));
using F32x4 = float __attribute__((ext_vector_type(4)));

// One wave per 16x16 output, global loads, K tiles in order. Uses the packed
// scale layout [K/128][ceil(rows/64)][64] like the kernels.
__global__ void reference(Args args) {
#if defined(__gfx950__)
    const int lane = threadIdx.x;
    const int q = lane / 16;
    const int row = blockIdx.y * 16 + lane % 16;
    const int col = blockIdx.x * 16 + lane % 16;
    const int ga = (args.m + 63) / 64;
    const int gb = (args.n + 63) / 64;
    const int shift_a = (blockIdx.y * 16 % 64) / 16 * 8;
    const int shift_b = (blockIdx.x * 16 % 64) / 16 * 8;
    F32x4 acc{};
    for(int kt = 0; kt < args.k / 128; ++kt) {
        I32x8 fa{}, fb{};
        if(row < args.m) {
            const auto* p = args.a + int64_t(row) * args.k + kt * 128 + q * 16;
            const auto lo = *reinterpret_cast<const I32x4*>(p);
            const auto hi = *reinterpret_cast<const I32x4*>(p + 64);
            fa = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
        }
        if(col < args.n) {
            const auto v = *reinterpret_cast<const I32x4*>(args.b + int64_t(col) * (args.k / 2) + kt * 64 + q * 16);
            fb = {v[0], v[1], v[2], v[3], 0, 0, 0, 0};
        }
        const uint32_t sa = uint32_t(args.a_scale[(int64_t(kt) * ga + row / 64) * 64 + lane]) >> shift_a;
        const uint32_t sb = uint32_t(args.b_scale[(int64_t(kt) * gb + col / 64) * 64 + lane]) >> shift_b;
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(fb, fa, acc, 4, 0, 0, sb, 0, sa);
    }
    const int out_col = blockIdx.x * 16 + q * 4;
    if(row < args.m && out_col < args.n)
        for(int i = 0; i < 4; ++i) args.out[int64_t(row) * args.n + out_col + i] = hip_bfloat16(acc[i]);
#endif
}

struct Kernel {
    std::string name;
    std::string path;
    std::string symbol;
    int bm = 0;
    int bn = 0;
    int threads = 0;
    bool nn = false;
    // Split-K kernels take SplitArgs, stream-K kernels (-1) StreamKArgs;
    // 0 for the plain Args kernels.
    int splits = 0;
    hipFunction_t fn = nullptr;
    // <symbol>_reduce, which sums the split-K partials.
    hipFunction_t reduce = nullptr;
};

struct SplitArgs {
    Args base;
    float* partials;
};
static_assert(sizeof(SplitArgs) == 64);

struct StreamKArgs {
    Args base;
    float* partials;
    int32_t* flags;
};
static_assert(sizeof(StreamKArgs) == 72);

struct SplitReduceArgs {
    const float* partials;
    hip_bfloat16* out;
    int32_t m;
    int32_t n;
    int32_t splits;
};
static_assert(sizeof(SplitReduceArgs) == 32);

// The kernel gives every split ceil(tiles / splits) K tiles; drop splits that would be empty.
static int effective_splits(int requested, int k) {
    const int tiles = k / 128;
    const int splits = std::max(1, std::min(requested, tiles));
    const int per_split = (tiles + splits - 1) / splits;
    return (tiles + per_split - 1) / per_split;
}

struct Workspace {
    float* partials = nullptr;
    int32_t* flags = nullptr;
};

static int cu_count() {
    static int cus = [] {
        hipDeviceProp_t prop;
        CHECK(hipGetDeviceProperties(&prop, 0));
        return prop.multiProcessorCount;
    }();
    return cus;
}

// Resident stream-K workgroups: at most one per CU, never more than the work.
static int stream_k_workgroups(const Kernel& kernel, int m, int n, int k) {
    const int64_t total = int64_t((m + kernel.bm - 1) / kernel.bm) * ((n + kernel.bn - 1) / kernel.bn) * (k / 128);
    return int(std::min<int64_t>(cu_count(), total));
}

static void launch(const Kernel& kernel, Args args, Workspace ws = {}) {
    const unsigned gx = (args.n + kernel.bn - 1) / kernel.bn;
    const unsigned gy = (args.m + kernel.bm - 1) / kernel.bm;
    if(kernel.splits < 0) {
        StreamKArgs sk{args, ws.partials, ws.flags};
        size_t size = sizeof(sk);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &sk, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                         HIP_LAUNCH_PARAM_END};
        const unsigned g = stream_k_workgroups(kernel, args.m, args.n, args.k);
        CHECK(hipModuleLaunchKernel(kernel.fn, g, 1, 1, kernel.threads, 1, 1, 0, nullptr, nullptr, extra));
        return;
    }
    if(kernel.splits) {
        SplitArgs split{args, ws.partials};
        size_t size = sizeof(split);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &split, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                         HIP_LAUNCH_PARAM_END};
        const int gz = effective_splits(kernel.splits, args.k);
        CHECK(hipModuleLaunchKernel(kernel.fn, gx, gy, gz, kernel.threads, 1, 1, 0, nullptr, nullptr, extra));
        if(gz > 1) {
            SplitReduceArgs reduce{ws.partials, args.out, args.m, args.n, gz};
            size_t reduce_size = sizeof(reduce);
            void* reduce_extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &reduce, HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                    &reduce_size, HIP_LAUNCH_PARAM_END};
            const unsigned blocks = unsigned((int64_t(args.m) * args.n / 4 + 255) / 256);
            CHECK(hipModuleLaunchKernel(kernel.reduce, blocks, 1, 1, 256, 1, 1, 0, nullptr, nullptr, reduce_extra));
        }
        return;
    }
    size_t size = sizeof(args);
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                     HIP_LAUNCH_PARAM_END};
    CHECK(hipModuleLaunchKernel(kernel.fn, gx, gy, 1, kernel.threads, 1, 1, 0, nullptr, nullptr, extra));
}

static float time_kernel(const Kernel& kernel, Args args, Workspace ws, float target_ms) {
    hipEvent_t start, end;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&end));
    for(int i = 0; i < 2; ++i) launch(kernel, args, ws);
    CHECK(hipEventRecord(start));
    for(int i = 0; i < 3; ++i) launch(kernel, args, ws);
    CHECK(hipEventRecord(end));
    CHECK(hipEventSynchronize(end));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, start, end));
    const int iters = std::clamp(int(target_ms / std::max(ms / 3, 1e-4f)), 3, 4000);
    float best = 1e30f;
    for(int rep = 0; rep < 3; ++rep) {
        CHECK(hipEventRecord(start));
        for(int i = 0; i < iters; ++i) launch(kernel, args, ws);
        CHECK(hipEventRecord(end));
        CHECK(hipEventSynchronize(end));
        CHECK(hipEventElapsedTime(&ms, start, end));
        best = std::min(best, 1000 * ms / iters);
    }
    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(end));
    return best;
}

static float to_float(hip_bfloat16 v) { return float(v); }

int main(int argc, char** argv) {
    if(argc < 3) {
        std::fprintf(stderr, "usage: bench <kernels.txt> <shapes.txt> [--check] [--ms N]\n");
        return 2;
    }
    bool check = false;
    float target_ms = 10;
    for(int i = 3; i < argc; ++i) {
        if(!std::strcmp(argv[i], "--check")) check = true;
        else if(!std::strcmp(argv[i], "--ms") && i + 1 < argc) target_ms = std::atof(argv[++i]);
    }
    std::vector<Kernel> kernels;
    std::map<std::string, hipModule_t> modules;
    {
        std::ifstream in(argv[1]);
        std::string line;
        while(std::getline(in, line)) {
            if(line.empty() || line[0] == '#') continue;
            std::istringstream s(line);
            Kernel kernel;
            s >> kernel.name >> kernel.path >> kernel.symbol >> kernel.bm >> kernel.bn >> kernel.threads;
            std::string layout;
            s >> layout >> kernel.splits;
            kernel.nn = layout == "nn";
            if(!modules.count(kernel.path)) CHECK(hipModuleLoad(&modules[kernel.path], kernel.path.c_str()));
            CHECK(hipModuleGetFunction(&kernel.fn, modules[kernel.path], kernel.symbol.c_str()));
            if(kernel.splits > 0)
                CHECK(hipModuleGetFunction(&kernel.reduce, modules[kernel.path], (kernel.symbol + "_reduce").c_str()));

            kernels.push_back(kernel);
        }
    }
    std::ifstream shapes(argv[2]);
    std::string line;
    int failures = 0;
    while(std::getline(shapes, line)) {
        if(line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        int m, n, k;
        std::string names;
        s >> m >> n >> k >> names;
        std::vector<const Kernel*> selected;
        bool any_nn = false;
        for(const auto& kernel : kernels) {
            if(kernel.nn && n % 32) continue;
            // Split-K partials take splits * M * N floats; skip shapes where that is absurd.
            if(kernel.splits > 0 && size_t(effective_splits(kernel.splits, k)) * m * n * 4 > (size_t(4) << 30)) continue;
            if(names.empty() || names == "*" || ("," + names + ",").find("," + kernel.name + ",") != std::string::npos) {
                selected.push_back(&kernel);
                any_nn |= kernel.nn;
            }
        }
        if(selected.empty()) continue;
        const int ga = (m + 63) / 64;
        const int gb = (n + 63) / 64;
        const size_t a_size = size_t(m) * k;
        const size_t b_size = size_t(n) * k / 2;
        const size_t sa_size = size_t(k / 128) * ga * 64;
        const size_t sb_size = size_t(k / 128) * gb * 64;
        const size_t c_size = size_t(m) * n;
        uint8_t *a, *b, *b_nn = nullptr;
        int32_t *sa, *sb;
        hip_bfloat16 *c, *ref = nullptr;
        CHECK(hipMalloc(&a, a_size));
        CHECK(hipMalloc(&b, b_size));
        CHECK(hipMalloc(&sa, sa_size * 4));
        CHECK(hipMalloc(&sb, sb_size * 4));
        CHECK(hipMalloc(&c, c_size * 2));
        fill<<<1024, 256>>>(a, a_size, 1 + m, 0);
        fill<<<1024, 256>>>(b, b_size, 2 + n, 1);
        fill<<<1024, 256>>>(reinterpret_cast<uint8_t*>(sa), sa_size * 4, 3 + k, 2);
        fill<<<1024, 256>>>(reinterpret_cast<uint8_t*>(sb), sb_size * 4, 4 + k, 2);
        if(any_nn) {
            CHECK(hipMalloc(&b_nn, b_size));
            to_nn<<<1024, 256>>>(b, b_nn, n, k);
            CHECK(hipGetLastError());
        }
        Args args{a, b, sa, sb, c, m, n, k};
        std::vector<hip_bfloat16> expected, observed;
        if(check) {
            CHECK(hipMalloc(&ref, c_size * 2));
            Args r = args;
            r.out = ref;
            reference<<<dim3((n + 15) / 16, (m + 15) / 16), 64>>>(r);
            CHECK(hipGetLastError());
            expected.resize(c_size);
            observed.resize(c_size);
            CHECK(hipMemcpy(expected.data(), ref, c_size * 2, hipMemcpyDeviceToHost));
        }
        for(const Kernel* kernel : selected) {
            Args kargs = args;
            if(kernel->nn) kargs.b = b_nn;
            Workspace ws;
            if(kernel->splits > 0) CHECK(hipMalloc(&ws.partials, size_t(effective_splits(kernel->splits, k)) * m * n * 4));
            if(kernel->splits < 0) {
                const int g = stream_k_workgroups(*kernel, m, n, k);
                CHECK(hipMalloc(&ws.partials, size_t(g) * kernel->bm * kernel->bn * 4));
                CHECK(hipMalloc(&ws.flags, size_t(g) * 4));
                CHECK(hipMemset(ws.flags, 0, size_t(g) * 4));
            }
            std::string status = "-";
            if(check) {
                CHECK(hipMemset(c, 0xff, c_size * 2));
                launch(*kernel, kargs, ws);
                CHECK(hipDeviceSynchronize());
                CHECK(hipMemcpy(observed.data(), c, c_size * 2, hipMemcpyDeviceToHost));
                size_t exact = 0, bad = 0;
                double err2 = 0, ref2 = 0;
                for(size_t i = 0; i < c_size; ++i) ref2 += double(to_float(expected[i])) * to_float(expected[i]);
                const double rms = std::sqrt(ref2 / std::max<size_t>(c_size, 1));
                for(size_t i = 0; i < c_size; ++i) {
                    const float e = to_float(expected[i]);
                    const float o = to_float(observed[i]);
                    const float d = std::fabs(e - o);
                    exact += std::memcmp(&expected[i], &observed[i], 2) != 0;
                    err2 += double(d) * d;
                    if(!std::isfinite(o) || d > std::fabs(e) / 128 + 0.01 * rms) ++bad;
                }
                char text[96];
                std::snprintf(text, sizeof(text), "diff=%zu|bad=%zu|rel=%.3g", exact, bad,
                              ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0);
                status = text;
                if(bad) ++failures;
            }
            const float us = time_kernel(*kernel, kargs, ws, target_ms);
            std::printf("RESULT,%d,%d,%d,%s,%.3f,%.1f,%s\n", m, n, k, kernel->name.c_str(), us,
                        2.0 * m * n * k / us * 1e-6, status.c_str());
            std::fflush(stdout);
            if(ws.partials) CHECK(hipFree(ws.partials));
            if(ws.flags) CHECK(hipFree(ws.flags));
        }
        CHECK(hipFree(a));
        CHECK(hipFree(b));
        if(b_nn) CHECK(hipFree(b_nn));
        CHECK(hipFree(sa));
        CHECK(hipFree(sb));
        CHECK(hipFree(c));
        if(ref) CHECK(hipFree(ref));
    }
    for(auto& [path, module] : modules) CHECK(hipModuleUnload(module));
    return failures != 0;
}
