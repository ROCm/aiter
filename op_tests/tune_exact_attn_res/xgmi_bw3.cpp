// xGMI push vs pull vs MIXED push+pull on the same link direction, all visible GPUs at once (run with
// HIP_VISIBLE_DEVICES=4,5,6,7). Every GPU g must end with dst_g[slot p] = src_p[chunk g] for every rank p (the
// reduce-scatter / S-gather traffic of the exact 2-stage all-reduce, all 12 directed links loaded). Elements
// [0, nf) of every chunk are PULLED by g (remote loads src_p -> local stores dst_g), elements [nf, n16) are PUSHED
// by p (local loads src_p -> remote stores dst_g). So the link direction p -> g carries nf read responses
// plus (n16 - nf) write data: if the mixed rate beats both pure rates, the link ceiling is per traffic type, not
// per wire. Layout per role = aiter cross_device_reduce_2stage's RS layout (block threads split into world groups,
// group k serves rank k, k == g local), which gave the 57.3 GB/s pull ceiling in xgmi_bw2 at 48 blocks x 512.
// One kernel: blocks [0, nb_pull) pull, the rest push. US = 16-byte packs per lane per push iteration, NT =
// nontemporal stores for the push. Memory: 0 hipMalloc, 1 uncached (data_mem=1).
// Prints GB/s per directed link = chunk bytes / slowest GPU's event time per launch (ITERS back-to-back launches).
// Build: hipcc -O3 --offload-arch=gfx950 xgmi_bw3.cpp -o xgmi_bw3
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

struct Ptrs { uint4* p[8]; };

template <bool NT>
__device__ __forceinline__ void st(uint4* p, uint4 v) {
    if constexpr (NT) {
        __builtin_nontemporal_store(v.x, &((unsigned*)p)[0]);
        __builtin_nontemporal_store(v.y, &((unsigned*)p)[1]);
        __builtin_nontemporal_store(v.z, &((unsigned*)p)[2]);
        __builtin_nontemporal_store(v.w, &((unsigned*)p)[3]);
    } else {
        *p = v;
    }
}

template <int US, bool NT>
__global__ void __launch_bounds__(512) mix(Ptrs src, Ptrs dst, int g, int world, long n16, long nf, int nb_pull) {
    const int tg = blockDim.x / world;
    const int k = threadIdx.x / tg;
    const int lt = threadIdx.x % tg;
    if (k >= world) return;
    if ((int)blockIdx.x < nb_pull) {
        // pull: group k reads src_k[chunk g][0, nf) (remote unless k == g) -> dst_g[slot k] (local)
        const long stride = (long)nb_pull * tg;
        const uint4* s = src.p[k] + (long)g * n16;
        uint4* d = dst.p[g] + (long)k * n16;
        for (long i = (long)blockIdx.x * tg + lt; i < nf; i += stride) d[i] = s[i];
    } else {
        // push: group k reads src_g[chunk k][nf, n16) (local) -> dst_k[slot g] (remote unless k == g)
        const int b = blockIdx.x - nb_pull;
        const long stride = (long)(gridDim.x - nb_pull) * tg;
        const uint4* s = src.p[g] + (long)k * n16;
        uint4* d = dst.p[k] + (long)g * n16;
        for (long base = nf + (long)b * tg + lt; base < n16; base += stride * US) {
            uint4 v[US];
#pragma unroll
            for (int u = 0; u < US; ++u) { long i = base + u * stride; if (i < n16) v[u] = s[i]; }
#pragma unroll
            for (int u = 0; u < US; ++u) { long i = base + u * stride; if (i < n16) st<NT>(d + i, v[u]); }
        }
    }
}

typedef void (*KFn)(Ptrs, Ptrs, int, int, long, long, int);

static KFn pick(int US, bool nt) {
    if (nt) { switch (US) { case 1: return mix<1, true>; case 2: return mix<2, true>; default: return mix<4, true>; } }
    switch (US) { case 1: return mix<1, false>; case 2: return mix<2, false>; default: return mix<4, false>; }
}

int main(int argc, char** argv) {
    long chunk_bytes = argc > 1 ? atol(argv[1]) : 14680064L;   // M=4096 H=7168 bf16 / 4
    int iters = argc > 2 ? atoi(argv[2]) : 20;
    int reps = argc > 3 ? atoi(argv[3]) : 3;
    int memsel = argc > 4 ? atoi(argv[4]) : 2;                  // 0 hipMalloc, 1 uncached, 2 both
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
    for (int mem = 1; mem >= 0; --mem) {
        if (memsel != 2 && memsel != mem) continue;
        Ptrs src{}, dst{};
        std::vector<hipStream_t> stv(world);
        std::vector<hipEvent_t> e0(world), e1(world);
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            size_t bytes = (size_t)n16 * 16 * world;
            void *s, *d;
            if (mem == 0) { CK(hipMalloc(&s, bytes)); CK(hipMalloc(&d, bytes)); }
            else { CK(hipExtMallocWithFlags(&s, bytes, hipDeviceMallocUncached)); CK(hipExtMallocWithFlags(&d, bytes, hipDeviceMallocUncached)); }
            CK(hipMemset(s, g + 1, bytes)); CK(hipMemset(d, 0, bytes));
            src.p[g] = (uint4*)s; dst.p[g] = (uint4*)d;
            CK(hipStreamCreateWithFlags(&stv[g], hipStreamNonBlocking));
            CK(hipEventCreate(&e0[g])); CK(hipEventCreate(&e1[g]));
        }
        for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipDeviceSynchronize()); }
        struct Cfg { double f; int nbp, nbs, US, nt; };
        std::vector<Cfg> cfgs;
        for (int nbp : {32, 48, 64}) cfgs.push_back({1.0, nbp, 0, 1, 0});                      // pure pull (reference)
        for (int US : {1, 2, 4})
            for (int nt : {0, 1})
                for (int nbs : {8, 16, 24, 32, 48, 64, 96, 128}) cfgs.push_back({0.0, 0, nbs, US, nt});   // pure push
        for (double f : {0.4, 0.5, 0.6, 0.7})
            for (int nbp : {32, 48})
                for (int US : {1, 2})
                    for (int nbs : {8, 16, 24, 32, 48}) cfgs.push_back({f, nbp, nbs, US, 0});   // mixed
        for (auto& c : cfgs) {
            KFn fn = pick(c.US, c.nt);
            long nf = (long)(c.f * n16);
            int nblk = c.nbp + c.nbs;
            auto launch = [&](int g) {
                hipLaunchKernelGGL(fn, dim3(nblk), dim3(512), 0, stv[g], src, dst, g, world, n16, nf, c.nbp);
            };
            std::vector<double> evs;
            for (int r = 0; r < reps; ++r) {
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(stv[g])); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e0[g], stv[g])); }
                for (int it = 0; it < iters; ++it)
                    for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); launch(g); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipEventRecord(e1[g], stv[g])); }
                for (int g = 0; g < world; ++g) { CK(hipSetDevice(g)); CK(hipStreamSynchronize(stv[g])); }
                float worst = 0;
                for (int g = 0; g < world; ++g) { float ms; CK(hipEventElapsedTime(&ms, e0[g], e1[g])); worst = std::max(worst, ms); }
                evs.push_back(worst * 1000.0 / iters);
            }
            std::sort(evs.begin(), evs.end());
            double med = evs[evs.size() / 2];
            // check first / last pulled and first / last pushed element of every (g, slot p), then clear them
            bool ok = true;
            std::vector<long> offs;
            if (nf > 0) { offs.push_back(0); offs.push_back(nf - 1); }
            if (nf < n16) { offs.push_back(nf); offs.push_back(n16 - 1); }
            for (int g = 0; g < world && ok; ++g)
                for (int p = 0; p < world && ok; ++p)
                    for (long off : offs) {
                        uint4 h{};
                        CK(hipSetDevice(g));
                        CK(hipMemcpy(&h, dst.p[g] + (long)p * n16 + off, 16, hipMemcpyDeviceToHost));
                        if (h.x != (unsigned)(p + 1) * 0x01010101u || h.w != (unsigned)(p + 1) * 0x01010101u) ok = false;
                        CK(hipMemset(dst.p[g] + (long)p * n16 + off, 0, 16));
                    }
            double gbps = (double)n16 * 16 / med / 1e3;
            printf("mem=%-9s f_pull=%.2f nb_pull=%3d nb_push=%3d US=%d nt=%d  event %8.1f us (min %8.1f)  %6.1f GB/s per link dir  %s\n",
                   memname[mem], c.f, c.nbp, c.nbs, c.US, c.nt, med, evs[0], gbps, ok ? "ok" : "BAD");
            fflush(stdout);
        }
        for (int g = 0; g < world; ++g) {
            CK(hipSetDevice(g));
            CK(hipFree(src.p[g])); CK(hipFree(dst.p[g]));
            CK(hipStreamDestroy(stv[g])); CK(hipEventDestroy(e0[g])); CK(hipEventDestroy(e1[g]));
        }
    }
    return 0;
}
