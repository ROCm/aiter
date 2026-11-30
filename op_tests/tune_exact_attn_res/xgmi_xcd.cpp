// Per-XCD x per-peer xGMI pull bandwidth on one GPU (run with HIP_VISIBLE_DEVICES=4,5,6,7; device 0 pulls).
// Question: does a workgroup's XCD (XCC) matter for which peer it reads from? The fused kernel with row_map=2 and
// NWG % 4 == 0 pins every workgroup, hence (round-robin dispatch) every XCD, to one owner rank; rotating the owner
// per turn costs +90..150 us at M=4096 nvb 8 (runs/1130_015211_exact_ab9d_cpin_M4096_v8).
//   1. records the hardware XCC id of every block of a launch (checks block i -> XCC i % 8);
//   2. for each (XCC x, peer p): only blocks on XCC x work (by their real XCC id), pulling CHUNK bytes from peer p;
//   3. all 8 XCCs at once, XCC x pulling from peer map[x], for a few maps (one peer per XCC pair), and all XCCs
//      pulling from all peers interleaved.
// Build: hipcc -O3 --offload-arch=gfx950 xgmi_xcd.cpp -o xgmi_xcd
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

__device__ __forceinline__ int xcc_id() {
    int v;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(v));
    return v & 0xf;
}

__global__ void record_xcc(int* out) {
    if (threadIdx.x == 0) out[blockIdx.x] = xcc_id();
}

struct Map { const uint4* src[8]; };   // per-XCC source (nullptr: XCC idle)

// blocks of XCC x stream n16 16-byte elements from map.src[x] into dst (local); the work of one XCC is split
// over its blocks by their rank among that XCC's blocks (block i is the (i / 8)-th of XCC i % 8 when dispatch is
// round-robin; the kernel uses the real XCC id and the blockIdx / 8 rank, so a non-round-robin dispatch shows up as
// a wrong element count, checked on the host).
__global__ void __launch_bounds__(256) pull_xcc(Map map, uint4* dst, long n16, int blocks_per_xcc, unsigned* done) {
    int x = xcc_id();
    const uint4* src = map.src[x];
    if (src == nullptr) return;
    int r = blockIdx.x / 8;
    long stride = (long)blocks_per_xcc * blockDim.x;
    long cnt = 0;
    for (long i = (long)r * blockDim.x + threadIdx.x; i < n16; i += stride) {
        dst[(long)x * n16 + i] = src[i];
        ++cnt;
    }
    atomicAdd(done, (unsigned)cnt);
}

int main(int argc, char** argv) {
    long chunk = argc > 1 ? atol(argv[1]) : 14680064L / 4;   // bytes per XCC
    int iters = argc > 2 ? atoi(argv[2]) : 10;
    int bpx = argc > 3 ? atoi(argv[3]) : 16;                  // blocks per XCC
    int world = 0; CK(hipGetDeviceCount(&world));
    long n16 = chunk / 16;
    std::vector<uint4*> src(world);
    for (int g = 0; g < world; ++g) {
        CK(hipSetDevice(g));
        CK(hipExtMallocWithFlags((void**)&src[g], n16 * 16 * 8, hipDeviceMallocUncached));
        CK(hipMemset(src[g], g + 1, n16 * 16 * 8));
    }
    CK(hipSetDevice(0));
    for (int b = 1; b < world; ++b) { hipError_t e = hipDeviceEnablePeerAccess(b, 0); if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e); }
    uint4* dst; CK(hipMalloc(&dst, n16 * 16 * 8));
    unsigned* done; CK(hipMalloc(&done, 4));
    int nblk = bpx * 8;
    int* xid; CK(hipMalloc(&xid, nblk * 4));
    hipLaunchKernelGGL(record_xcc, dim3(nblk), dim3(64), 0, 0, xid);
    std::vector<int> h(nblk); CK(hipMemcpy(h.data(), xid, nblk * 4, hipMemcpyDeviceToHost));
    int rr = 1; for (int i = 0; i < nblk; ++i) rr &= (h[i] == i % 8);
    printf("block -> XCC round-robin (i %% 8): %s; first 16:", rr ? "yes" : "NO");
    for (int i = 0; i < 16; ++i) printf(" %d", h[i]);
    printf("\n");
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto run = [&](Map m, int active) {
        CK(hipMemset(done, 0, 4));
        hipLaunchKernelGGL(pull_xcc, dim3(nblk), dim3(256), 0, 0, m, dst, n16, bpx, done);   // warm-up
        CK(hipDeviceSynchronize());
        unsigned d0; CK(hipMemcpy(&d0, done, 4, hipMemcpyDeviceToHost));
        CK(hipEventRecord(e0));
        for (int i = 0; i < iters; ++i) hipLaunchKernelGGL(pull_xcc, dim3(nblk), dim3(256), 0, 0, m, dst, n16, bpx, done);
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1));
        double us = ms * 1000.0 / iters;
        bool ok = d0 == (unsigned)(n16 * active);
        return std::make_pair(us, ok);
    };
    printf("single XCC x single peer: GB/s (chunk %ld B, %d blocks per XCC)\n      ", chunk, bpx);
    for (int p = 0; p < world; ++p) printf("   peer%d", p);
    printf("\n");
    for (int x = 0; x < 8; ++x) {
        printf("xcc %d:", x);
        for (int p = 0; p < world; ++p) {
            Map m{}; m.src[x] = src[p];
            auto r = run(m, 1);
            printf(" %7.1f%s", chunk / r.first / 1e3, r.second ? " " : "!");
        }
        printf("\n");
    }
    // all XCCs at once, XCC x -> peer map[x] (peer 0 = local)
    int maps[][8] = {{1, 2, 3, 0, 1, 2, 3, 0}, {1, 1, 2, 2, 3, 3, 0, 0}, {2, 3, 0, 1, 2, 3, 0, 1}, {3, 0, 1, 2, 3, 0, 1, 2},
                     {0, 1, 2, 3, 0, 1, 2, 3}, {1, 2, 1, 2, 3, 3, 0, 0}, {2, 2, 3, 3, 1, 1, 0, 0}, {3, 3, 1, 1, 2, 2, 0, 0}};
    for (auto& mp : maps) {
        Map m{};
        for (int x = 0; x < 8; ++x) m.src[x] = src[mp[x] % world];
        auto r = run(m, 8);
        printf("all XCCs, map xcc->peer {%d %d %d %d %d %d %d %d}: %7.1f us, %6.1f GB/s total remote (%s)\n",
               mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], mp[6], mp[7], r.first,
               chunk * 6.0 / r.first / 1e3, r.second ? "ok" : "COUNT MISMATCH");
    }
    return 0;
}
