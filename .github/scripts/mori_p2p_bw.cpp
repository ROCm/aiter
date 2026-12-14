// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Experiment: peer read bandwidth between GPUs, with a kernel on the reading GPU.
//   mori_p2p_bw matrix          HIP link type/hops and P2P attributes per pair
//   mori_p2p_bw pair <src> <dst> dst reads src: kernel loads, then hipMemcpyPeerAsync
//   mori_p2p_bw fanin <g>       g reads all peers at once, vs one peer alone
//   mori_p2p_bw fanout <g>      all peers read g at once
// Reads over XGMI scale with the number of peers; one PCIe link or host memory does not.
// Every result is checked element by element.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                    \
  do {                                                                                           \
    hipError_t e_ = (x);                                                                         \
    if (e_ != hipSuccess) {                                                                      \
      printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));            \
      exit(1);                                                                                   \
    }                                                                                            \
  } while (0)

static const size_t kBytes = 256ull << 20;
static const size_t kInts = kBytes / sizeof(int);
static const int kReps = 8;
static const int kBlocks = 1024;

__global__ void Fill(int* p, size_t n, int v) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    p[i] = v;
}

__global__ void Copy(int4* __restrict__ dst, const int4* __restrict__ src, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
}

__global__ void CountBad(const int* p, size_t n, int want, unsigned long long* bad) {
  unsigned long long c = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x)
    c += p[i] != want;
  if (c) atomicAdd(bad, c);
}

static double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

static int* Alloc(int dev, int fill) {
  int* p;
  CK(hipSetDevice(dev));
  CK(hipMalloc(&p, kBytes));
  Fill<<<kBlocks, 256>>>(p, kInts, fill);
  CK(hipDeviceSynchronize());
  return p;
}

static void Peer(int dev, int peer) {
  CK(hipSetDevice(dev));
  hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
  if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CK(e);
  (void)hipGetLastError();
}

// Elements of `p` (on `dev`) that are not `want`.
static unsigned long long Bad(int dev, const int* p, int want) {
  unsigned long long* d;
  unsigned long long h = 0;
  CK(hipSetDevice(dev));
  CK(hipMalloc(&d, sizeof(h)));
  CK(hipMemset(d, 0, sizeof(h)));
  CountBad<<<kBlocks, 256>>>(p, kInts, want, d);
  CK(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
  CK(hipFree(d));
  return h;
}

struct Job {
  int dev;           // the GPU that runs the copy
  int* dst;          // on dev
  const int* src;    // on a peer
  int want;          // value src holds
  hipStream_t s;
};

// Runs every job kReps times at once; returns GB/s over all of them.
static double Run(std::vector<Job>& jobs, bool memcpy_peer, int src_dev) {
  auto launch = [&] {
    for (auto& j : jobs) {
      CK(hipSetDevice(j.dev));
      if (memcpy_peer)
        CK(hipMemcpyPeerAsync(j.dst, j.dev, j.src, src_dev, kBytes, j.s));
      else
        Copy<<<kBlocks, 256, 0, j.s>>>((int4*)j.dst, (const int4*)j.src, kBytes / 16);
    }
  };
  auto sync = [&] {
    for (auto& j : jobs) CK(hipStreamSynchronize(j.s));
  };
  launch();
  sync();
  double t0 = Now();
  for (int r = 0; r < kReps; ++r) launch();
  sync();
  double dt = Now() - t0;
  return (double)kBytes * kReps * jobs.size() / dt / 1e9;
}

static Job MakeJob(int dev, const int* src, int want) {
  Job j{dev, nullptr, src, want, nullptr};
  CK(hipSetDevice(dev));
  CK(hipMalloc(&j.dst, kBytes));
  CK(hipStreamCreateWithFlags(&j.s, hipStreamNonBlocking));
  return j;
}

static void Report(const char* what, double gbps, std::vector<Job>& jobs) {
  unsigned long long bad = 0;
  for (auto& j : jobs) bad += Bad(j.dev, j.dst, j.want);
  printf("%-28s %8.1f GB/s  data %s", what, gbps, bad ? "WRONG" : "ok");
  if (bad) printf(" (%llu of %zu ints)", bad, kInts * jobs.size());
  printf("\n");
}

int main(int argc, char** argv) {
  int n = 0;
  CK(hipGetDeviceCount(&n));
  const char* mode = argc > 1 ? argv[1] : "";
  if (!strcmp(mode, "matrix")) {
    const char* names[] = {"HT", "QPI", "PCIE", "IB", "XGMI"};
    printf("link/hops access atomics perf-rank, row = from, column = to\n");
    for (int i = 0; i < n; ++i) {
      printf("GPU%d:", i);
      for (int k = 0; k < n; ++k) {
        if (i == k) {
          printf("        -       ");
          continue;
        }
        uint32_t type = 99, hops = 99;
        int acc = -1, atom = -1, rank = -1;
        hipError_t e = hipExtGetLinkTypeAndHopCount(i, k, &type, &hops);
        (void)hipDeviceGetP2PAttribute(&acc, hipDevP2PAttrAccessSupported, i, k);
        (void)hipDeviceGetP2PAttribute(&atom, hipDevP2PAttrNativeAtomicSupported, i, k);
        (void)hipDeviceGetP2PAttribute(&rank, hipDevP2PAttrPerformanceRank, i, k);
        printf("  %4s/%u %d %d %-3d", e ? "err" : (type < 5 ? names[type] : "?"), hops, acc,
               atom, rank);
      }
      printf("\n");
    }
    return 0;
  }
  if (argc < 3) {
    printf("usage: %s matrix | pair <src> <dst> | fanin <g> | fanout <g>\n", argv[0]);
    return 2;
  }
  int g = atoi(argv[2]);
  char what[64];
  if (!strcmp(mode, "pair") && argc > 3) {
    int dst = atoi(argv[3]);
    int* src = Alloc(g, 1000 + g);
    Peer(dst, g);
    std::vector<Job> jobs{MakeJob(dst, src, 1000 + g)};
    snprintf(what, sizeof(what), "GPU%d reads GPU%d kernel", dst, g);
    Report(what, Run(jobs, false, g), jobs);
    snprintf(what, sizeof(what), "GPU%d reads GPU%d memcpy", dst, g);
    Report(what, Run(jobs, true, g), jobs);
  } else if (!strcmp(mode, "fanin")) {
    std::vector<Job> jobs;
    for (int p = 0; p < n; ++p) {
      if (p == g) continue;
      int* src = Alloc(p, 1000 + p);
      Peer(g, p);
      jobs.push_back(MakeJob(g, src, 1000 + p));
    }
    std::vector<Job> one{jobs[0]};
    snprintf(what, sizeof(what), "GPU%d reads GPU%d alone", g, jobs[0].want - 1000);
    double a = Run(one, false, -1);
    Report(what, a, one);
    snprintf(what, sizeof(what), "GPU%d reads %zu peers at once", g, jobs.size());
    double b = Run(jobs, false, -1);
    Report(what, b, jobs);
    printf("fan-in scaling %.1fx (XGMI: grows with peers; one PCIe link: ~1x)\n", b / a);
  } else if (!strcmp(mode, "fanout")) {
    int* src = Alloc(g, 1000 + g);
    std::vector<Job> jobs;
    for (int p = 0; p < n; ++p) {
      if (p == g) continue;
      Peer(p, g);
      jobs.push_back(MakeJob(p, src, 1000 + g));
    }
    std::vector<Job> one{jobs[0]};
    snprintf(what, sizeof(what), "GPU%d alone reads GPU%d", jobs[0].dev, g);
    double a = Run(one, false, g);
    Report(what, a, one);
    snprintf(what, sizeof(what), "%zu peers read GPU%d at once", jobs.size(), g);
    double b = Run(jobs, false, g);
    Report(what, b, jobs);
    printf("fan-out scaling %.1fx (XGMI: grows with peers; one PCIe link: ~1x)\n", b / a);
  } else {
    printf("unknown mode %s\n", mode);
    return 2;
  }
  return 0;
}
