// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace pa_q1 {

constexpr int kWorkers          = 256;
constexpr int kHeads            = 4;
constexpr int kWaveSize         = 32;
constexpr int kReadersPerWorker = 2;
constexpr int kRecordVecs       = 4; // int4 vectors in a 64-byte worker record
constexpr int kScoreThreads     = 128;
constexpr int kChunks           = 4;
constexpr int kSibling          = 64;
constexpr int kMinRequests      = 4;
constexpr int kMinLocalPercent  = 95;
enum Policy
{
    Fixed = 0,
    Local = 1,
    Auto  = 2
};

// One block per (layer, logical worker). Weigh only the intersection of a
// split with each 256-token page. Unknowns count against the auto threshold.
static __global__ void score_pages(const int* ptr,
                                   const int4* work,
                                   const int* pages,
                                   unsigned count,
                                   const int* colors,
                                   unsigned capacity,
                                   int4* scores)
{
    const unsigned w = blockIdx.x, t = threadIdx.x;
    colors += size_t(blockIdx.y) * capacity;
    int vote = 0, known = 0, total = 0, bad = 0;
    for(int i = ptr[w]; i < ptr[w + 1]; ++i)
    {
        const int4 kv        = work[2 * i + 1];
        const unsigned first = kv.x, last = kv.y;
        const unsigned end = (last + kChunks - 1) / kChunks;
        if(kv.x < 0 || kv.y <= kv.x || end > count)
        {
            bad = 1;
            continue;
        }
        total += last - first;
        for(unsigned j = first / kChunks + t; j < end; j += kScoreThreads)
        {
            const unsigned page = pages[j];
            if(page >= capacity)
            {
                bad = 1;
                continue;
            }
            const unsigned color = colors[page];
            if(color > 1)
                continue;
            const int chunks = min(kChunks * (j + 1), last) - max(kChunks * j, first);
            vote += color ? chunks : -chunks;
            known += chunks;
        }
    }
    for(int delta = kWaveSize / 2; delta; delta /= 2)
    {
        vote += __shfl_down(vote, delta, kWaveSize);
        known += __shfl_down(known, delta, kWaveSize);
        bad |= __shfl_down(bad, delta, kWaveSize);
    }
    __shared__ int4 waves[kScoreThreads / kWaveSize];
    if(t % kWaveSize == 0)
        waves[t / kWaveSize] = make_int4(vote, known, total, bad);
    __syncthreads();
    if(t == 0)
    {
        for(int i = 1; i < kScoreThreads / kWaveSize; ++i)
        {
            vote += waves[i].x;
            known += waves[i].y;
            bad |= waves[i].w;
        }
        scores[blockIdx.y * kWorkers + w] = make_int4(vote, known, total, bad);
    }
}

// One block per layer. Each pair (t,t^64) owns both head parities of the
// original worker, independent of which hardware domain claims a slot first.
static __global__ void emit_pairs(const int4* scores,
                                  const int4* records,
                                  const int4* table,
                                  int* info,
                                  int batch,
                                  int4* paired,
                                  int4* paired_table,
                                  int* selected,
                                  int policy)
{
    const int w = threadIdx.x, layer = blockIdx.y;
    const int4 s  = scores[layer * kWorkers + w];
    const int bad = __syncthreads_or(s.w);
    // In Q1: items - split rows + split groups = scheduled requests.
    const int requests = info[2] - info[1] + info[3];
    const int64_t hits = (int64_t(s.y) + abs(s.x)) / 2;
    int64_t margin     = 100 * hits - int64_t(kMinLocalPercent) * s.z;
    __shared__ int64_t sums[kWorkers / kWaveSize];
    __shared__ int use_pair;
    for(int d = kWaveSize / 2; d; d /= 2)
        margin += __shfl_down(margin, d, kWaveSize);
    if(w % kWaveSize == 0)
        sums[w / kWaveSize] = margin;
    __syncthreads();
    if(w == 0)
    {
        int64_t sum = 0;
        for(auto value : sums)
            sum += value;
        use_pair        = !bad && (policy != Auto || (requests >= kMinRequests && sum >= 0));
        selected[layer] = use_pair;
        // All layers share the same page IDs and capacity. Invalid IDs must
        // suppress both readers, including the four-head fallback.
        if(bad && layer == 0)
            info[0] = 7;
    }
    if(layer == 0 && policy != Auto)
    {
        for(int i = w; i < batch; i += kWorkers)
        {
            int4 row = table[i];
            row.w *= kReadersPerWorker; // Two independent one-wave workgroups per merger.
            paired_table[i] = row;
        }
    }
    __syncthreads();
    const int first  = kReadersPerWorker * (w & ~(kSibling - 1)) + w % kSibling;
    const int parity = policy != Fixed && s.x > 0;
    for(int partner = 0; partner < kReadersPerWorker; ++partner)
    {
        const int slot = layer * kReadersPerWorker * kWorkers + first + partner * kSibling;
        int4* dst      = paired + kRecordVecs * slot;
        dst[0]         = records[kRecordVecs * w];
        int4 tail      = records[kRecordVecs * w + 1];
        tail.z         = parity ^ partner; // Record word 6: {0,2} or {1,3}.
        dst[1]         = tail;
        dst[2]         = bad ? make_int4(0, 0, 0, 0) : records[kRecordVecs * w + 2];
        // Negative worker selects stock on the auto object. Word 13 is a
        // two-arrival ticket reset by the second claimant on every launch.
        dst[3] = make_int4(policy == Auto && !use_pair ? -1 : w, 0, partner, -1);
    }
}

} // namespace pa_q1
