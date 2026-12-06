// xGMI pull bandwidth vs access pattern / bytes in flight / load flavour, all visible GPUs at once (run with
// HIP_VISIBLE_DEVICES=4,5,6,7). Every GPU g pulls one CHUNK from every peer p != g (src_p[chunk g]) and stores it
// locally (dst_g[slot p]): the reduce-scatter / S-gather traffic of the exact 2-stage all-reduce, all 12 directed
// links loaded. Unlike xgmi_bw.cpp (peers interleaved per 16 B element) the reads here are wave- or block-contiguous:
//   pattern 0 wave: 1 KB x U wave chunks round-robin over the peers (consecutive waves -> different peers)
//   pattern 1 ca:   aiter cross_device_reduce_2stage's RS layout: a block's threads split into world groups, group k
//                   reads rank k's slice (k == g local), U packs per thread in flight
//   pattern 2 blk:  every wave of block b reads peer b % np only (the fused kernel's NWG % 4 == 0 row_map=2 layout)
// U = 16-byte loads in flight per lane; NT = nontemporal loads. Memory: 0 hipMalloc, 1 uncached (data_mem=1).
// Prints GB/s per directed link = chunk bytes / slowest GPU's event time per launch (ITERS back-to-back launches).
// Build: hipcc -O3 --offload-arch=gfx950 xgmi_bw2.cpp -o xgmi_bw2
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct Ptrs { uint4* p[8]; };

template <bool NT>
__device__ __forceinline__ uint4 ld(const uint4* p) {
    if constexpr (NT) {
        uint4 v;
        v.x = __builtin_nontemporal_load(&((const unsigned*)p)[0]);
        v.y = __builtin_nontemporal_load(&((const unsigned*)p)[1]);
        v.z = __builtin_nontemporal_load(&((const unsigned*)p)[2]);
        v.w = __builtin_nontemporal_load(&((const unsigned*)p)[3]);
        return v;
    } else {
        return *p;
    }
}

template <int U, bool NT>
__global__ void __launch_bounds__(512) pull(Ptrs src, Ptrs dst, int g, int world, long n16, int pattern) {
    const int np = world - 1;
    const int lane = threadIdx.x & 63;
    const int wpb = blockDim.x >> 6;
    uint4* out = dst.p[g];
    if (pattern == 0 || pattern == 2) {
        const long per_chunk = 64L * U;                 // elements per wave chunk
        const long nchunk_peer = n16 / per_chunk;       // chunks per peer
        long c0, cs;
        int fixed_j = -1;
        if (pattern == 0) {
            c0 = (long)blockIdx.x * wpb + (threadIdx.x >> 6);
            cs = (long)gridDim.x * wpb;
        } else {
            fixed_j = blockIdx.x % np;
            long nb_j = (gridDim.x - fixed_j + np - 1) / np;   // blocks reading this peer
            long bj = blockIdx.x / np;
            c0 = bj * wpb + (threadIdx.x >> 6);
            cs = nb_j * wpb;
        }
        const long total = pattern == 0 ? nchunk_peer * np : nchunk_peer;
        for (long c = c0; c < total; c += cs) {
            int j = pattern == 0 ? (int)(c % np) : fixed_j;
            long o = (pattern == 0 ? c / np : c) * per_chunk;
            int p = j < g ? j : j + 1;
            const uint4* s = src.p[p] + (long)g * n16 + o + lane;
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = ld<NT>(s + u * 64);
            uint4* d = out + (long)p * n16 + o + lane;
#pragma unroll
            for (int u = 0; u < U; ++u) d[u * 64] = v[u];
        }
    } else {
        // ca: world groups of blockDim/world threads; group k reads rank k's slice g (k == g: local HBM)
        const int tg = blockDim.x / world;
        const int k = threadIdx.x / tg;
        const int lt = threadIdx.x % tg;
        const long stride = (long)gridDim.x * tg;
        const uint4* s = src.p[k] + (long)g * n16;
        uint4* d = out + (long)k * n16;
        for (long base = (long)blockIdx.x * tg + lt; base < n16; base += stride * U) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) { long i = base + u * stride; if (i < n16) v[u] = ld<NT>(s + i); }
#pragma unroll
            for (int u = 0; u < U; ++u) { long i = base + u * stride; if (i < n16) d[i] = v[u]; }
        }
    }
}

typedef void (*KFn)(Ptrs, Ptrs, int, int, long, int);

static KFn pick(int U, bool nt) {
    if (nt) {
        switch (U) { case 1: return pull<1, true>; case 2: return pull<2, true>; case 4: return pull<4, true>; default: return pull<8, true>; }
    }
    switch (U) { case 1: return pull<1, false>; case 2: return pull<2, false>; case 4: return pull<4, false>; default: return pull<8, false>; }
}

int main(int argc, char** argv) {
    long chunk_bytes = argc > 1 ? atol(argv[1]) : 14680064L;   // M=4096 H=7168 bf16 / 4
    int iters = argc > 2 ? atoi(argv[2]) : 20;
    int reps = argc > 3 ? atoi(argv[3]) : 3;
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
    const char* memname[2] = {"hipMalloc", "uncached"};
    const char* patname[3] = {"wave", "ca", "blk"};
    for (int mem = 1; mem >= 0; --mem) {
        Ptrs src{}, dst{};
        std::vector<hipStream_t> st(world);
        std::vector<hipEvent_t> e0(world), e1(world);
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            size_t bytes = (size_t)n16 * 16 * world;
            void *s, *d;
            if (mem == 0) { CK(hipMalloc(&s, bytes)); CK(hipMalloc(&d, bytes)); }
            else { CK(hipExtMallocWithFlags(&s, bytes, hipDeviceMallocUncached)); CK(hipExtMallocWithFlags(&d, bytes, hipDeviceMallocUncached)); }
            CK(hipMemset(s, g + 1, bytes)); CK(hipMemset(d, 0, bytes));
            src.p[g] = (uint4*)s; dst.p[g] = (uint4*)d;
            CK(hipStreamCreateWithFlags(&st[g], hipStreamNonBlocking));
            CK(hipEventCreate(&e0[g])); CK(hipEventCreate(&e1[g]));
        }
        for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipDeviceSynchronize()); }
        struct Cfg { int pat, U, nt, nblk, thr; };
        std::vector<Cfg> cfgs;
        for (int pat : {0, 2})
            for (int U : {1, 2, 4})
                for (int nt : {0, 1})
                    for (int thr : {256, 512})
                        for (int nblk : {24, 48, 96, 192, 384}) cfgs.push_back({pat, U, nt, nblk, thr});
        for (int U : {1, 2, 4})
            for (int nt : {0, 1})
                for (int nblk : {32, 48, 64, 80, 128, 192, 256}) cfgs.push_back({1, U, nt, nblk, 512});
        for (auto& c : cfgs) {
            KFn fn = pick(c.U, c.nt);
            auto launch = [&](int g) {
                hipLaunchKernelGGL(fn, dim3(c.nblk), dim3(c.thr), 0, st[g], src, dst, g, world, n16, c.pat);
            };
            std::vector<double> evs;
            for (int r = 0; r < reps; ++r) {
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipMemsetAsync(dst.p[g], 0, 16, st[g])); launch(g); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(st[g])); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e0[g], st[g])); }
                for (int it = 0; it < iters; ++it)
                    for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e1[g], st[g])); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(st[g])); }
                float worst = 0;
                for (int g = 0; g < world; ++g) { float ms; CK(hipEventElapsedTime(&ms, e0[g], e1[g])); worst = std::max(worst, ms); }
                evs.push_back(worst * 1000.0 / iters);
            }
            std::sort(evs.begin(), evs.end());
            double med = evs[evs.size() / 2];
            // check: first and last element of every (g, slot p) pair; patterns cover n16 rounded down to whole chunks
            long ncheck = (c.pat == 1) ? n16 : (n16 / (64L * c.U)) * 64L * c.U;
            bool ok = true;
            for (int g = 0; g < world && ok; ++g)
                for (int p = 0; p < world && ok; ++p) {
                    if (p == g && c.pat != 1) continue;
                    for (long off : {0L, ncheck - 1}) {
                        uint4 h{};
                        CK(hipSetDevice(g));
                        CK(hipMemcpy(&h, dst.p[g] + (long)p * n16 + off, 16, hipMemcpyDeviceToHost));
                        if (h.x != (unsigned)(p + 1) * 0x01010101u) ok = false;
                    }
                    CK(hipSetDevice(g));
                    CK(hipMemset(dst.p[g] + (long)p * n16, 0, 16));
                    CK(hipMemset(dst.p[g] + (long)p * n16 + ncheck - 1, 0, 16));
                }
            double gbps = (double)ncheck * 16 / med / 1e3;
            printf("mem=%-9s pat=%-4s U=%d nt=%d nblk=%4d thr=%3d  event %8.1f us (min %8.1f)  %6.1f GB/s per link dir  %s\n",
                   memname[mem], patname[c.pat], c.U, c.nt, c.nblk, c.thr, med, evs[0], gbps, ok ? "ok" : "BAD");
            fflush(stdout);
        }
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            CK(hipFree(src.p[g])); CK(hipFree(dst.p[g]));
            CK(hipStreamDestroy(st[g])); CK(hipEventDestroy(e0[g])); CK(hipEventDestroy(e1[g]));
        }
    }
    return 0;
}
