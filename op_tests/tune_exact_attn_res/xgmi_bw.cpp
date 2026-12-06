// xGMI pull vs push bandwidth in the 2-stage all-reduce traffic pattern, all visible GPUs at once (run with
// HIP_VISIBLE_DEVICES=4,5,6,7). Each GPU g moves one CHUNK to/from every peer p != g:
//   pull: g reads src_p[chunk g] (remote) and stores it into its local dst_g[slot p]   (= reduce-scatter loads)
//   push: g reads its local src_g[chunk p] and stores it into dst_p[slot g] (remote)  (= aiter write mode)
//   local: g copies 3 chunks locally (HBM reference)
// Peers are interleaved per 16-byte element so all links run at once. Memory: 0 hipMalloc, 1 uncached, 2 finegrained.
// Prints GB/s per link direction = bytes over one directed link / time, time = wall time of ITERS back-to-back
// launches on every GPU / ITERS (launch skew amortized), and the slowest GPU's event time per launch.
// Build: hipcc -O3 --offload-arch=gfx950 xgmi_bw.cpp -o xgmi_bw
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct Ptrs { uint4* p[8]; };

// mode 0 pull, 1 push, 2 local. n16 = 16-byte elements per chunk. Element i of the 3*n16 work items:
// peer slot j = i % NP, offset o = i / NP.
template <int U>
__global__ void __launch_bounds__(256) move(Ptrs src, Ptrs dst, int g, int world, long n16, int mode) {
    const int np = world - 1;
    const long total = n16 * np;
    const long stride = (long)gridDim.x * blockDim.x;
    long i0 = (long)blockIdx.x * blockDim.x + threadIdx.x;
    for (long base = i0; base < total; base += stride * U) {
        uint4 v[U]; long idx[U]; int pr[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            long i = base + (long)u * stride;
            idx[u] = i;
            if (i < total) {
                int j = (int)(i % np); long o = i / np;
                int p = j < g ? j : j + 1;
                pr[u] = p;
                if (mode == 0) v[u] = src.p[p][(long)g * n16 + o];
                else v[u] = src.p[g][(long)p * n16 + o];
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            long i = idx[u];
            if (i < total) {
                long o = i / np; int p = pr[u];
                if (mode == 0) dst.p[g][(long)p * n16 + o] = v[u];
                else if (mode == 1) dst.p[p][(long)g * n16 + o] = v[u];
                else dst.p[g][(long)p * n16 + o] = v[u];
            }
        }
    }
}

int main(int argc, char** argv) {
    long chunk_bytes = argc > 1 ? atol(argv[1]) : 14680064L;   // M=4096 H=7168 bf16 / 4
    int iters = argc > 2 ? atoi(argv[2]) : 20;
    int world = 0; CK(hipGetDeviceCount(&world));
    if (world < 2 || world > 8) { fprintf(stderr, "world %d\n", world); return 1; }
    long n16 = chunk_bytes / 16;
    for (int a = 0; a < world; ++a) {
        CK(hipSetDevice(a));
        for (int b = 0; b < world; ++b) if (a != b) {
            int ok = 0; CK(hipDeviceCanAccessPeer(&ok, a, b));
            if (!ok) { fprintf(stderr, "no peer access %d->%d\n", a, b); return 1; }
            hipError_t e = hipDeviceEnablePeerAccess(b, 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
        }
    }
    const char* memname[3] = {"hipMalloc", "uncached", "finegrained"};
    const char* modename[3] = {"pull", "push", "local"};
    for (int mem = 0; mem < 3; ++mem) {
        Ptrs src{}, dst{};
        std::vector<hipStream_t> st(world);
        std::vector<hipEvent_t> e0(world), e1(world);
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            size_t bytes = (size_t)n16 * 16 * world;
            void *s, *d;
            if (mem == 0) { CK(hipMalloc(&s, bytes)); CK(hipMalloc(&d, bytes)); }
            else {
                unsigned fl = mem == 1 ? hipDeviceMallocUncached : hipDeviceMallocFinegrained;
                CK(hipExtMallocWithFlags(&s, bytes, fl)); CK(hipExtMallocWithFlags(&d, bytes, fl));
            }
            CK(hipMemset(s, g + 1, bytes)); CK(hipMemset(d, 0, bytes));
            src.p[g] = (uint4*)s; dst.p[g] = (uint4*)d;
            CK(hipStreamCreateWithFlags(&st[g], hipStreamNonBlocking));
            CK(hipEventCreate(&e0[g])); CK(hipEventCreate(&e1[g]));
        }
        for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipDeviceSynchronize()); }
        for (int mode = 0; mode < 3; ++mode)
        for (int unroll : {1, 4})
        for (int nblk : {64, 128, 256, 512, 1024}) {
            auto launch = [&](int g) {
                if (unroll == 1) hipLaunchKernelGGL(move<1>, dim3(nblk), dim3(256), 0, st[g], src, dst, g, world, n16, mode);
                else hipLaunchKernelGGL(move<4>, dim3(nblk), dim3(256), 0, st[g], src, dst, g, world, n16, mode);
            };
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }   // warm-up
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(st[g])); }
            auto t0 = std::chrono::steady_clock::now();
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e0[g], st[g])); }
            for (int it = 0; it < iters; ++it)
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e1[g], st[g])); }
            for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(st[g])); }
            auto t1 = std::chrono::steady_clock::now();
            double wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            float worst = 0;
            for (int g = 0; g < world; ++g) { float ms; CK(hipEventElapsedTime(&ms, e0[g], e1[g])); worst = ms > worst ? ms : worst; }
            double ev_us = worst * 1000.0 / iters;
            // check one element of every slot once
            uint4 h{};
            int g0 = 0, p0 = 1;
            if (mode == 1) CK(hipMemcpy(&h, dst.p[p0] + (long)g0 * n16 + n16 / 2, 16, hipMemcpyDeviceToHost));
            else CK(hipMemcpy(&h, dst.p[g0] + (long)p0 * n16 + n16 / 2, 16, hipMemcpyDeviceToHost));
            unsigned want = mode == 0 ? (p0 + 1) * 0x01010101u : mode == 1 ? (g0 + 1) * 0x01010101u : (g0 + 1) * 0x01010101u;
            double gbps = chunk_bytes / ev_us / 1e3;   // one chunk per directed link per launch
            printf("mem=%-11s mode=%-5s unroll=%d nblk=%4d  event %8.1f us  wall %8.1f us  %6.1f GB/s per link dir  %s\n",
                   memname[mem], modename[mode], unroll, nblk, ev_us, wall_us, gbps, h.x == want ? "ok" : "BAD");
            fflush(stdout);
        }
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            if (mem == 0) { CK(hipFree(src.p[g])); CK(hipFree(dst.p[g])); }
            else { CK(hipFree(src.p[g])); CK(hipFree(dst.p[g])); }
            CK(hipStreamDestroy(st[g])); CK(hipEventDestroy(e0[g])); CK(hipEventDestroy(e1[g]));
        }
    }
    return 0;
}
