// SPDX-License-Identifier: MIT
// hipcc -O3 --offload-arch=gfx950 probe_moe_iod_gfx950.hip -o probe_iod
// ./probe_iod > latency.csv    # summary goes to stderr
// ./probe_iod --pages > pages.csv   # three separate 8 GiB samples
// ./probe_iod --kimi > kimi.csv     # TP1 W1/W2 allocation sizes
// ./probe_iod --large > large.csv   # 64 GiB: look for higher-order bits
// ./probe_iod --contiguous > contig.csv  # two simultaneous 64 GiB contiguous requests
// ./probe_iod --high > high.csv     # 260 GiB: test offset bits 21..38
// ./probe_iod --remap > remap.csv   # fixed VA vs fixed backing, via HIP VMM
// ./probe_iod --fragmented > frag.csv  # exclusive GPU only; Kimi under VRAM pressure
// Standalone calibration: no PyTorch, FlyDSL, model, or assumed address hash.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr) do { auto status = (expr); if (status != hipSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(status)); exit(1); \
} } while (0)

constexpr int classes = 8, line = 128, bytes = 16 << 20, lines = bytes / line;
constexpr int drain_bytes = 512 << 20;

__global__ void drain(const volatile unsigned* data, unsigned* sink) {
    unsigned s = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < drain_bytes / 4;
         i += gridDim.x * blockDim.x)
        s += data[i];
    sink[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

__global__ void sample(const unsigned char* base, unsigned* times, unsigned* xcc,
                       int round) {
    if (threadIdx.x) return;
    const int b = blockIdx.x;
    unsigned id;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(id));
    xcc[b] = id;
    // Rotate line ownership between launches. Each class eventually measures
    // each exact address, with no two classes reading one line in a launch.
    for (int i = 0; i < lines / classes; ++i) {
        int j = ((i * 8191) & (lines / classes - 1)) * classes
                + ((b + round) % classes);
        const volatile unsigned* p = (const volatile unsigned*)(base + j * line);
        auto start = clock64();
        asm volatile("" ::: "memory");
        unsigned v = *p;
        asm volatile("s_waitcnt vmcnt(0)" :: "v"(v) : "memory");
        times[j * classes + b] = unsigned(clock64() - start);
    }
}

// Estimate an intra-page XOR from line latencies independently of the
// loader's 8 KiB hypothesis. The sign may differ on every 2 MiB page.
static bool fit(const std::vector<unsigned>& raw, const unsigned* xcc) {
    constexpr int per_page = (2 << 20) / line, pages = lines / per_page;
    std::vector<double> score(per_page), train(lines), held(lines);
    for (int j = 0; j < lines; ++j) {
        for (int pass = 0; pass < 3; ++pass) {
            unsigned side[2][4]{};
            for (int b = 0; b < classes; ++b)
                side[xcc[b] / 4][xcc[b] % 4] = raw[(pass*lines+j)*classes+b];
            for (auto& t : side) std::sort(t, t+4);
            double diff = double(side[0][1]) + side[0][2] - side[1][1] - side[1][2];
            // A positive vote means IOD 1 was closer. Hold out stream 1.
            (pass == 1 ? held : train)[j] += (diff > 0) - (diff < 0);
        }
    }
    // Walsh transform: correlate each page against all bit masks 7..20.
    // Take magnitudes before combining pages so opposite phases don't cancel.
    for (int p = 0; p < pages; ++p) {
        auto* v = train.data() + p * per_page;
        for (int h = 1; h < per_page; h *= 2)
            for (int i = 0; i < per_page; i += 2*h)
                for (int k = i; k < i+h; ++k) {
                    double a = v[k], b = v[k+h];
                    v[k] = a+b;
                    v[k+h] = a-b;
                }
        for (int k = 0; k < per_page; ++k) score[k] += std::abs(v[k]);
    }
    int mask = std::max_element(score.begin(), score.end()) - score.begin();
    fprintf(stderr, "Candidate byte mask=0x%x, address bits:", mask*line);
    for (int i = 7; i <= 20; ++i)
        if ((mask*line) & (1 << i)) fprintf(stderr, " %d", i);
    fprintf(stderr, "\n");
    bool valid = mask != 0;
    for (int p = 0; p < pages; ++p) {
        const int phase = train[p*per_page+mask] > 0;
        int matches = 0;
        for (int j = 0; j < per_page; ++j) {
            int home = phase ^ __builtin_parity(unsigned(j & mask));
            matches += held[p*per_page+j] == (home ? 1 : -1);
        }
        double rate = double(matches) / per_page;
        fprintf(stderr, "page=%d phase=%d held-out agreement=%.3f\n", p, phase, rate);
        valid &= rate >= 0.9;
    }
    fprintf(stderr, "Validated XOR: %s; compatible with 8 KiB pairs: %s\n",
            valid ? "yes" : "NO", valid && (mask*line & 16383) == 8192 ? "yes" : "NO");
    return valid;
}

// Once the full sweep has identified bit 13, estimate each page phase from
// independent even/odd pairs and compare two hardware queues. No VA formula
// is assumed across pages or independent hipMalloc allocations.
constexpr int page_bytes = 2 << 20, probes = 16;
__global__ void sample_pages(const unsigned char* base, unsigned* times,
                             unsigned* xcc, int pages, int pass) {
    if (threadIdx.x) return;
    int b = blockIdx.x;
    unsigned id;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(id));
    xcc[b] = id;
    for (int p = 0; p < pages; ++p) {
        for (int i = 0; i < probes; ++i) {
            int run = (((i/2)*17 + pass*3) % 128)*2 + i%2;
            auto ptr = (const volatile unsigned*)(base + size_t(p)*page_bytes
                       + run*8192 + (pass*8+b)*128);
            auto start = clock64();
            asm volatile("" ::: "memory");
            unsigned v = *ptr;
            asm volatile("s_waitcnt vmcnt(0)" :: "v"(v) : "memory");
            times[(p*probes+i)*classes+b] = unsigned(clock64()-start);
        }
    }
}

static int sweep_pages(unsigned* evict, unsigned* sink, unsigned* ids,
                       const hipStream_t* streams, const char* mode) {
    constexpr int passes = 4;
    const bool fragmented = !strcmp(mode, "--fragmented");
    const bool kimi = fragmented || !strcmp(mode,"--kimi"), large = !strcmp(mode,"--large");
    const bool high = !strcmp(mode,"--high");
    const bool contiguous = !strcmp(mode,"--contiguous");
    const int trials = (large || high) ? 1 : (kimi || contiguous) ? 2 : 3;
    unsigned char* allocations[3]{};
    unsigned* times;
    std::vector<void*> ballast;
    if (fragmented) {
        // On an exclusive GPU create holes by releasing our own alternating
        // 512 MiB allocations. The allocator is free to choose any backing.
        size_t available, total;
        CHECK(hipMemGetInfo(&available, &total));
        if (available < total - (size_t(4)<<30)) return 1;
        const size_t chunk = size_t(512)<<20;
        ballast.resize((available - (size_t(8)<<30))/chunk);
        for (auto& ptr : ballast) CHECK(hipMalloc(&ptr, chunk));
        for (size_t i = 0; i < ballast.size(); i += 2) {
            CHECK(hipFree(ballast[i]));
            ballast[i] = nullptr;
        }
        fprintf(stderr,"Pressure: %zu live 512 MiB buffers\n",ballast.size()/2);
    }
    puts("allocation,va_page,page,votes0,votes1,votes2,votes3");
    for (int t = 0; t < trials; ++t) {
        const int requested = high ? 260*512 : (large || contiguous) ? 32768 : kimi ? (4704 >> t) : 4096;
        const int padding = (kimi || high || contiguous) ? 0 : 1+t;
        size_t free_bytes, total_bytes;
        CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < size_t(requested+padding)*page_bytes + (size_t(8)<<30)) {
            fprintf(stderr, "Insufficient free VRAM for sweep with 8 GiB headroom\n");
            return 1;
        }
        if (contiguous) {
            void* ptr = nullptr;
            CHECK(hipExtMallocWithFlags(&ptr, size_t(requested)*page_bytes,
                                        hipDeviceMallocContiguous));
            allocations[t] = static_cast<unsigned char*>(ptr);
        } else {
            CHECK(hipMalloc(&allocations[t], size_t(requested+padding)*page_bytes));
        }
        auto base = (unsigned char*)((uintptr_t(allocations[t])+page_bytes-1)
                                    & ~uintptr_t(page_bytes-1));
        const int pages = requested - (!padding && base != allocations[t]);
        fprintf(stderr,"allocation=%d pages=%d skipped_bytes=%zu\n", t, pages,
                size_t(base-allocations[t]));
        std::vector<unsigned> host(pages * probes * classes);
        CHECK(hipMalloc(&times, host.size()*sizeof(unsigned)));
        CHECK(hipMemset(base, 0x59, size_t(pages)*page_bytes));
        CHECK(hipDeviceSynchronize());
        std::vector<int> votes(pages*passes);
        for (int pass = 0; pass < passes; ++pass) {
            auto stream = streams[pass%2];
            drain<<<512,256,0,stream>>>(evict,sink);
            sample_pages<<<classes,256,0,stream>>>(base,times,ids,pages,pass);
            CHECK(hipGetLastError());
            CHECK(hipStreamSynchronize(stream));
            unsigned got[classes], seen = 0;
            CHECK(hipMemcpy(got,ids,sizeof(got),hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(host.data(),times,host.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
            fprintf(stderr,"allocation=%d pass=%d XCC:",t,pass);
            for (auto id : got) {
                fprintf(stderr," %u",id);
                if (id >= classes || (seen & (1u<<id))) return 2;
                seen |= 1u<<id;
            }
            fprintf(stderr,"\n");
            for (int p = 0; p < pages; ++p)
                for (int b = 0; b < classes; ++b)
                    for (int i = 0; i < probes; i += 2) {
                        int k = (p*probes+i)*classes+b;
                        // odd_fast = phase XOR domain. Ties abstain.
                        int odd_fast = (host[k]>host[k+classes])-(host[k]<host[k+classes]);
                        votes[p*passes+pass] += got[b]<4 ? odd_fast : -odd_fast;
                    }
        }
        for (int p = 0; p < pages; ++p) {
            auto v = &votes[p*passes];
            printf("%d,%llu,%d,%d,%d,%d,%d\n",t,
                   (unsigned long long)(uintptr_t(base)/page_bytes+p),p,v[0],v[1],v[2],v[3]);
        }
        CHECK(hipFree(times));
    }
    for (int i = 0; i < trials; ++i) CHECK(hipFree(allocations[i]));
    for (auto ptr : ballast) if (ptr) CHECK(hipFree(ptr));
    return 0;
}

// A repeated physical allocation can be measured at different VAs without
// ever obtaining physical addresses. Use only our own HIP allocation handles.
static int remap_pages(unsigned* evict, unsigned* sink, unsigned* ids,
                       unsigned* times, const hipStream_t* streams) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;
    hipMemAccessDesc access{};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    size_t granularity = 0;
    CHECK(hipMemGetAllocationGranularity(&granularity, &prop, hipMemAllocationGranularityMinimum));
    if (!granularity || page_bytes % granularity) return 1;
    // Reserve virtual space only. Keep 32 distinct 2 MiB allocations live.
    constexpr size_t span = size_t(1)<<39;
    constexpr int handles = 32;
    hipMemGenericAllocationHandle_t backing[handles];
    for (auto& h : backing) CHECK(hipMemCreate(&h, page_bytes, &prop, 0));
    void* reservation = nullptr;
    CHECK(hipMemAddressReserve(&reservation, 2*span, page_bytes, nullptr, 0));
    uintptr_t base = (uintptr_t(reservation)+span-1) & ~(span-1);
    puts("handle,va_page,bit,votes0,votes1,votes2,votes3");
    for (int h = 0; h < handles; ++h) {
        // bit=-1: same VA for all handles. bit=0: restore original mapping.
        for (int step = 0; step < 20; ++step) {
            int bit = step == 0 ? -1 : step == 19 ? 0 : 20+step;
            auto addr = reinterpret_cast<unsigned char*>(base + (bit>0 ? size_t(1)<<bit : 0));
            CHECK(hipMemMap(addr, page_bytes, 0, backing[h], 0));
            CHECK(hipMemSetAccess(addr, page_bytes, &access, 1));
            if (!step) CHECK(hipMemset(addr, 0x50+h, page_bytes));
            unsigned char marker;
            CHECK(hipMemcpy(&marker, addr, 1, hipMemcpyDeviceToHost));
            if (marker != 0x50+h) return 4;
            int votes[4]{};
            for (int pass=0; pass<4; ++pass) {
                auto stream = streams[pass%2];
                drain<<<512,256,0,stream>>>(evict,sink);
                sample_pages<<<classes,256,0,stream>>>(addr,times,ids,1,pass);
                CHECK(hipGetLastError());
                CHECK(hipStreamSynchronize(stream));
                unsigned got[classes], host[probes*classes], seen = 0;
                CHECK(hipMemcpy(got,ids,sizeof(got),hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(host,times,sizeof(host),hipMemcpyDeviceToHost));
                for (int b=0; b<classes; ++b) {
                    if (got[b]>=classes || (seen & (1u<<got[b]))) return 2;
                    seen |= 1u<<got[b];
                    for (int i=0; i<probes; i+=2) {
                        int k = i*classes+b;
                        int sign = (host[k]>host[k+classes])-(host[k]<host[k+classes]);
                        votes[pass] += got[b] < 4 ? sign : -sign;
                    }
                }
            }
            printf("%d,%llu,%d,%d,%d,%d,%d\n", h,
                   (unsigned long long)(uintptr_t(addr)/page_bytes), bit,
                   votes[0],votes[1],votes[2],votes[3]);
            CHECK(hipMemUnmap(addr,page_bytes));
        }
    }
    CHECK(hipMemAddressFree(reservation,2*span));
    for (auto h : backing) CHECK(hipMemRelease(h));
    return 0;
}

int main(int argc, char** argv) {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    fprintf(stderr, "%s %s\n", props.name, props.gcnArchName);
    if (strncmp(props.gcnArchName, "gfx950", 6)) return 1;
    unsigned char* allocation;
    unsigned *evict, *sink, *times, *ids;
    CHECK(hipMalloc(&allocation, 2 * bytes));
    auto base = (unsigned char*)((uintptr_t(allocation) + bytes - 1) & ~uintptr_t(bytes - 1));
    CHECK(hipMemset(base, 0x59, bytes));
    CHECK(hipMalloc(&evict, drain_bytes));
    CHECK(hipMemset(evict, 0xab, drain_bytes));
    CHECK(hipMalloc(&sink, 512 * 256 * sizeof(unsigned)));
    CHECK(hipMalloc(&times, lines * classes * sizeof(unsigned)));
    CHECK(hipMalloc(&ids, classes * sizeof(unsigned)));
    hipStream_t streams[2] = {};
    CHECK(hipStreamCreate(&streams[1]));
    CHECK(hipDeviceSynchronize());
    if (argc == 2 && !strcmp(argv[1], "--remap"))
        return remap_pages(evict,sink,ids,times,streams);
    if (argc == 2 && (!strcmp(argv[1], "--pages") || !strcmp(argv[1], "--kimi") ||
                      !strcmp(argv[1], "--large") || !strcmp(argv[1], "--high") ||
                      !strcmp(argv[1], "--fragmented") || !strcmp(argv[1], "--contiguous")))
        return sweep_pages(evict, sink, ids, streams, argv[1]);
    unsigned ref[classes]{0,1,2,3,4,5,6,7};
    constexpr int n = lines * classes;
    std::vector<unsigned> raw(3 * n);
    for (int pass = 0; pass < 3; ++pass) {
        auto stream = streams[pass % 2];
        unsigned mapping[classes]{};
        for (int round = 0; round < classes; ++round) {
            drain<<<512, 256, 0, stream>>>(evict, sink);
            sample<<<classes, 256, 0, stream>>>(base, times, ids, round);
            CHECK(hipGetLastError());
            CHECK(hipStreamSynchronize(stream));
            unsigned got[classes];
            CHECK(hipMemcpy(got, ids, sizeof(got), hipMemcpyDeviceToHost));
            if (!round) memcpy(mapping, got, sizeof(mapping));
            fprintf(stderr, "pass=%d stream=%d round=%d XCC:", pass, pass % 2, round);
            for (int b = 0; b < classes; ++b) {
                fprintf(stderr, " %u", got[b]);
                if (mapping[b] != got[b] || got[b] >= classes) return 2;
                for (int c = 0; c < b; ++c) if (got[b] == got[c]) return 2;
            }
            fprintf(stderr, "\n");
        }
        std::vector<unsigned> measured(n);
        CHECK(hipMemcpy(measured.data(), times, n * sizeof(unsigned), hipMemcpyDeviceToHost));
        for (int j = 0; j < lines; ++j)
            for (int b = 0; b < classes; ++b)
                raw[pass*n+j*classes+mapping[b]] = measured[j*classes+b];
    }
    puts("offset,xcc,pass0,pass1,pass2");
    std::vector<double> profile(n);
    for (int j = 0; j < lines; ++j) {
        double sum = 0;
        for (int b = 0; b < classes; ++b) {
            int i = j * classes + b;
            unsigned t[] = {raw[i], raw[i+n], raw[i+2*n]};
            printf("%d,%d,%u,%u,%u\n", j * line, b, t[0], t[1], t[2]);
            std::sort(t, t + 3);
            profile[i] = t[1];
            sum += t[1];
        }
        for (int b = 0; b < classes; ++b) {
            auto& v = profile[j * classes + b];
            v = std::clamp(v / std::max(1., sum / classes) - 1., -0.5, 0.5);
        }
    }
    const bool validated = fit(raw, ref);
    // Correlation across address pairs differing in just one virtual bit.
    // This is evidence of locality, not a physical address formula.
    for (int bit = 7; bit < 24; ++bit) {
        double xy = 0, xx = 0;
        for (int i = 0; i < n; ++i) {
            xy += profile[i] * profile[i ^ ((1 << (bit - 7)) * classes)];
            xx += profile[i] * profile[i];
        }
        fprintf(stderr, "address bit %2d: profile correlation %+.4f\n",
                bit, xy / std::max(xx, 1e-12));
    }
    CHECK(hipStreamDestroy(streams[1]));
    CHECK(hipFree(ids));
    CHECK(hipFree(times));
    CHECK(hipFree(sink));
    CHECK(hipFree(evict));
    CHECK(hipFree(allocation));
    return validated ? 0 : 3;
}
