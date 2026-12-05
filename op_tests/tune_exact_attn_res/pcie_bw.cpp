// Can host memory add bandwidth to the exact all-reduce at TP4? Kernel-driven PCIe traffic of all visible GPUs at once
// (run with HIP_VISIBLE_DEVICES=4,5,6,7 under numactl --membind=1: GPUs 4-7 sit on NUMA node 1), alone and concurrent
// with the xGMI pull pattern of the reduce-scatter (aiter CA layout, 48 x 512 threads, the link ceiling of xgmi_bw2).
//   W  : GPU g stores BYTES into its pinned host region H[g]            (device -> host, PCIe upstream)
//   R  : GPU g loads BYTES from H[(g+1) % n] and stores them locally     (host -> device, PCIe downstream)
//   WR : W and R at once (two streams per GPU)
//   X  : xGMI pull, every GPU pulls XCHUNK from each peer (CA layout)
//   X+R, X+W, X+WR : the same, concurrently with X (separate streams)
// Host memory: 0 hipHostMalloc default (coherent), 1 hipHostMallocNonCoherent. Grids for W/R: NB blocks x 512 thr,
// U 16-byte accesses in flight per thread. Reports per-GPU GB/s of each stream from its own events (slowest GPU).
// Build: hipcc -O3 --offload-arch=gfx950 pcie_bw.cpp -o pcie_bw
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>
#include <cstring>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct Ptrs { uint4* p[8]; };

template <int U>
__global__ void __launch_bounds__(512) copy_k(const uint4* __restrict__ src, uint4* __restrict__ dst, long n16) {
    const long stride = (long)gridDim.x * blockDim.x;
    for (long b = (long)blockIdx.x * blockDim.x + threadIdx.x; b < n16; b += stride * U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) { long i = b + u * stride; if (i < n16) v[u] = src[i]; }
#pragma unroll
        for (int u = 0; u < U; ++u) { long i = b + u * stride; if (i < n16) dst[i] = v[u]; }
    }
}

// xGMI pull, CA layout: world groups of blockDim/world threads, group k reads rank k's slice g
__global__ void __launch_bounds__(512) xpull(Ptrs src, uint4* out, int g, int world, long n16) {
    const int tg = blockDim.x / world;
    const int k = threadIdx.x / tg;
    const int lt = threadIdx.x % tg;
    const long stride = (long)gridDim.x * tg;
    const uint4* s = src.p[k] + (long)g * n16;
    uint4* d = out + (long)k * n16;
    for (long i = (long)blockIdx.x * tg + lt; i < n16; i += stride) d[i] = s[i];
}

typedef void (*CFn)(const uint4*, uint4*, long);
static CFn pick(int U) { return U == 1 ? copy_k<1> : U == 2 ? copy_k<2> : U == 4 ? copy_k<4> : copy_k<8>; }

int main(int argc, char** argv) {
    long bytes = argc > 1 ? atol(argv[1]) : 3L * 14680064L / 4;   // host relay bytes per GPU per launch
    long xchunk = argc > 2 ? atol(argv[2]) : 14680064L;           // xGMI bytes per directed link per launch
    int iters = argc > 3 ? atoi(argv[3]) : 10;
    int world = 0; CK(hipGetDeviceCount(&world));
    for (int a = 0; a < world; ++a) {
        CK(hipSetDevice(a));
        for (int b = 0; b < world; ++b) if (a != b) {
            hipError_t e = hipDeviceEnablePeerAccess(b, 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
        }
    }
    long n16 = bytes / 16, x16 = xchunk / 16;
    // device buffers
    Ptrs xs{}; std::vector<uint4*> xd(world), dl(world), ds(world);
    std::vector<hipStream_t> s0(world), s1(world), s2(world);
    std::vector<hipEvent_t> a0(world), a1(world), b0(world), b1(world), c0(world), c1(world);
    for (int g = 0; g < world; ++g) {
        CK(hipSetDevice(g));
        CK(hipExtMallocWithFlags((void**)&xs.p[g], (size_t)x16 * 16 * world, hipDeviceMallocUncached));
        CK(hipMalloc(&xd[g], (size_t)x16 * 16 * world));
        CK(hipMalloc(&dl[g], (size_t)n16 * 16));
        CK(hipMalloc(&ds[g], (size_t)n16 * 16));
        CK(hipMemset(xs.p[g], g + 1, (size_t)x16 * 16 * world));
        CK(hipMemset(ds[g], 0x40 + g, (size_t)n16 * 16));
        CK(hipStreamCreateWithFlags(&s0[g], hipStreamNonBlocking));
        CK(hipStreamCreateWithFlags(&s1[g], hipStreamNonBlocking));
        CK(hipStreamCreateWithFlags(&s2[g], hipStreamNonBlocking));
        for (auto* ev : {&a0[g], &a1[g], &b0[g], &b1[g], &c0[g], &c1[g]}) CK(hipEventCreate(ev));
    }
    for (int hm = 0; hm < 2; ++hm) {
        std::vector<uint4*> H(world);
        CK(hipSetDevice(0));
        for (int g = 0; g < world; ++g) {
            unsigned fl = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocNumaUser | (hm ? hipHostMallocNonCoherent : 0);
            CK(hipHostMalloc((void**)&H[g], (size_t)n16 * 16, fl));
            memset(H[g], 0x20 + g, (size_t)n16 * 16);
        }
        struct Cfg { std::string m; int nb, U; };
        std::vector<Cfg> cfgs;
        cfgs.push_back({"X", 48, 1});
        for (const char* m : {"W", "R", "WR"})
            for (int nb : {16, 32, 64, 128})
                for (int U : {1, 4}) cfgs.push_back({m, nb, U});
        for (const char* m : {"X+R", "X+W", "X+WR"})
            for (int nb : {16, 32, 64})
                for (int U : {1, 4}) cfgs.push_back({m, nb, U});
        for (auto& c : cfgs) {
            bool doX = c.m[0] == 'X', doW = c.m.find('W') != std::string::npos, doR = c.m.find('R') != std::string::npos;
            CFn fn = pick(c.U);
            auto launch = [&](int g) {
                if (doX) hipLaunchKernelGGL(xpull, dim3(48), dim3(512), 0, s0[g], xs, xd[g], g, world, x16);
                if (doW) hipLaunchKernelGGL(fn, dim3(c.nb), dim3(512), 0, s1[g], (const uint4*)ds[g], H[g], n16);
                if (doR) hipLaunchKernelGGL(fn, dim3(c.nb), dim3(512), 0, s2[g], (const uint4*)H[(g + 1) % world], dl[g], n16);
            };
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipDeviceSynchronize()); }
            for (int g = 0; g < world; ++g) {
                CK(hipSetDevice(g));
                CK(hipEventRecord(a0[g], s0[g])); CK(hipEventRecord(b0[g], s1[g])); CK(hipEventRecord(c0[g], s2[g]));
            }
            for (int it = 0; it < iters; ++it)
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
            for (int g = 0; g < world; ++g) {
                CK(hipSetDevice(g));
                CK(hipEventRecord(a1[g], s0[g])); CK(hipEventRecord(b1[g], s1[g])); CK(hipEventRecord(c1[g], s2[g]));
            }
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipDeviceSynchronize()); }
            float wx = 0, ww = 0, wr = 0;
            for (int g = 0; g < world; ++g) {
                float ms;
                if (doX) { CK(hipEventElapsedTime(&ms, a0[g], a1[g])); wx = std::max(wx, ms); }
                if (doW) { CK(hipEventElapsedTime(&ms, b0[g], b1[g])); ww = std::max(ww, ms); }
                if (doR) { CK(hipEventElapsedTime(&ms, c0[g], c1[g])); wr = std::max(wr, ms); }
            }
            // check one element of the read and of the write
            bool ok = true;
            if (doR) { uint4 h{}; CK(hipSetDevice(0)); CK(hipMemcpy(&h, dl[0] + n16 / 2, 16, hipMemcpyDeviceToHost));
                       ok &= (doW ? true : h.x == (unsigned)(0x20 + 1) * 0x01010101u); }
            if (doW) ok &= ((unsigned*)(H[1] + n16 / 2))[0] == (unsigned)(0x40 + 1) * 0x01010101u;
            printf("host=%-11s %-5s nb=%3d U=%d | ", hm ? "noncoherent" : "coherent", c.m.c_str(), c.nb, c.U);
            if (doX) printf("X %7.1f us %5.1f GB/s/link  ", wx * 1000 / iters, xchunk / (wx * 1000 / iters) / 1e3);
            if (doW) printf("W %7.1f us %5.1f GB/s  ", ww * 1000 / iters, bytes / (ww * 1000 / iters) / 1e3);
            if (doR) printf("R %7.1f us %5.1f GB/s  ", wr * 1000 / iters, bytes / (wr * 1000 / iters) / 1e3);
            printf("%s\n", ok ? "ok" : "BAD");
            fflush(stdout);
        }
        for (int g = 0; g < world; ++g) CK(hipHostFree(H[g]));
    }
    return 0;
}
