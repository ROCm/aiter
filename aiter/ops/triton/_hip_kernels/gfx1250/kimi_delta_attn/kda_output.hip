// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// FlashKDA launch 3 for gfx1250 (wave32): o = o_b + O_A h of every segment, then the fused RMS norm and the output gate.
// One workgroup per (part of a bin, head), 4 waves, two groups per CU. Every wave owns the tiles w, w + 4, ... of 16 rows, a ring of slots in LDS for them and all of h in registers, so the waves
// meet only at two barriers around the load of a start state: one pair for every prompt that the part touches, a number that follows from the plan in the arguments. No polls, no atomics.
// The product is transposed, o^T = o_b^T + h^T O_A^T: a lane then holds 64 columns of one row, and the output needs no transposition.
// Loads leave in the order of their use, and only as many as the queue takes: a wave that waits to issue a load cannot start its first tile.
// In a bin of whole prompts (KIND 1, and some bins of KIND 2) o_b is the output: no start states, no products and no barriers.
#include "kda_hip.h"
constexpr int W = 4;                                 // waves
constexpr uint32_t O_OA = 0, O_OB = 4096, O_G = 8192, SLOT = O_G + 16 * VP;                                        // slot of a tile: O_A and o_b images, gate rows (then output rows)
constexpr uint32_t LDSB = 3 * W * SLOT, O_H = LDSB - HIN;                                                          // three slots for every wave. The start state lies in the third ones, which are used after it
static_assert(O_H >= 2 * W * SLOT && 2 * LDSB <= 327680);
struct OutputArgs {
    const char *o, *h, *gate, *w; char* out;         // raw outputs [head][chunk], start states [segment][head]
    float eps; uint32_t rp; int split;               // bytes from one token to the next in the gate; a bin has 2^split parts of a similar number of chunks
    Plan p;
};
// All arguments before the plan are preloaded into SGPRs: the first loads do not wait for the memory of the arguments
template <int H, int KIND_> __global__ __launch_bounds__(32 * W) __attribute__((amdgpu_num_vgpr(512))) void kda_prefill_output(const char* o_, const char* h_, const char* gate, const char* w_, char* out, float eps, uint32_t rp, int split, uint32_t dims, Plan p) {
    constexpr uint32_t RB = H * K * 2;               // bytes from one token to the next in the output
    code_prefetch();
    __shared__ __align__(256) char lds[LDSB];
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds;
    const Dims d(dims);
    const int w = RFL(threadIdx.x >> 5), lane = threadIdx.x & 31, hi = lane >> 4, l15 = lane & 15, seqs = d.seqs, pt = pitch(d.bins * H), pair = blockIdx.x % pt, bin = pair / H, head = pair % H, part = blockIdx.x / pt;
    if (pair >= d.bins * H) return;
    const uint32_t hm = high_mask();
    int open = 0;                                    // tensor loads that this wave has issued so far. A load is done when at most (open - its number) are open: they finish in order
    auto issue_h = [&](int q) { if (w == 0) { tdm_rows<0>(L + O_H, (uint64_t)h_ + (uint64_t)(uint32_t)((bin + q) * H + head) * HIN, 512, 64, 64, 512); ++open; } return open; };
    v4i wq[8]; UNROLL for (int c = 0; c < 8; ++c) wq[c] = *(const AS1 v4i*)(w_ + c * 32 + hi * 16);
    auto cut = [&](int part) { const int a = seqs == 1 ? d.cut(bin) : (int)p.first[bin], n = (seqs == 1 ? d.cut(bin + 1) : (int)p.first[bin + 1]) - a; return a + ((part * n + (1 << split) - 1) >> split); };   // first chunk of a part of the bin
    const int c0 = cut(part), nc = cut(part + 1) - c0;                              // chunks of the part. Only KIND 2 may have empty ones
    if (KIND == 2 && nc <= 0) return;
    At ahead(p, d, c0); const bool whole = KIND == 1 || (KIND == 2 && p.span[ahead.q] >> 16 == 1);
    const int first = whole ? 0 : ahead.q;                                                              // prompt of the last issued tile, first prompt of the part
    int mh = whole ? 0 : issue_h(first); SB();
    const int all = seqs == 1 ? ahead.chunks : p.chunk(seqs);                                                      // chunks of all prompts
    int last = first; while (!whole && last + 1 < seqs && c0 + nc > p.chunk(last + 1)) ++last;
    const int ns = first < last ? 2 : 3;                                                                           // slots of a wave: with one prompt the place of the start state becomes the third slot of wave 7
    struct Rows { uint32_t row; int live; };                                                                       // first row of a tile and its rows: 16 or less, 0 behind the end of a prompt or of the part
    auto rows_of = [&](int t) {
        if (t >= 2 * nc) return Rows{0, 0};
        const int c = c0 + (t >> 1); ahead.to(p, c); const int r = ahead.token + (c - ahead.chunk) * 32 + (t & 1) * 16, n = ahead.tokens - r; return Rows{(uint32_t)r, n < 0 ? 0 : n < 16 ? n : 16};
    };
    auto place = [&](int k) { return L + (uint32_t)(k * W + w) * SLOT; };
    auto issue_o = [&](int t, int k, Rows y) {
        if (y.live > 0) { const int skip = whole ? 8 : 0; tdm_rows<0>(place(k) + skip * 512, (uint64_t)o_ + (uint64_t)(uint32_t)(head * all + c0 + (t >> 1)) * OSTR + (t & 1) * 512 + skip * 1024, 512, 16 - skip, 16 - skip, 1024); ++open; }
    };   // O_A and o_b of a chunk are neighbours
    auto issue_g = [&](int k, Rows y) { if (y.live > 0) { tdm_rows<5>(place(k) + O_G, (uint64_t)gate + (uint64_t)(y.row * rp + head * 256), 256, 16, y.live, rp); ++open; } };
    struct Sent { Rows r; int mark; };                                                                             // a tile on its way, number of its last load
    auto issue = [&](int t, int k) { const Rows y = rows_of(t); issue_o(t, k, y); issue_g(k, y); return Sent{y, open}; };
    int t = w, k = 0; Sent s0 = issue(w, 0), s1 = {}, s2 = {};                                                     // tile and slot at hand, the next tiles
    v16h h[8][4]; v8f nw[8];                                                                                       // h: A operands, lane & 15 = column v, k = 32 tile + 16 (half) + 8 hi + element
    UNROLL for (int c = 0; c < 8; ++c) nw[c] = bf8(wq[c], hm);
    const uint32_t tr = (((lane >> 3) & 1) * 16 + hi * 8 + (lane & 7)) * 16, rw = l15 * VP + hi * 16, rd = hi * VP + l15 * 16;
    for (int q = first; q <= last; ++q) {
        if (!whole) { if (w == 0) twait(open - mh); bar(); }
        if (q == first) s1 = s2 = issue(w + W, 1);
        SB();
        if (!whole) { UNROLL for (int c = 0; c < 8; ++c) UNROLL for (int f = 0; f < 4; ++f) { const uint32_t a = L + O_H + (c * 8 + 2 * f) * 512 + lane * 16; h[c][f] = cat((v8h)ldq(a), (v8h)ldq(a + 512)); } bar(); }
        if (q == first && ns == 3) s2 = issue(w + 2 * W, 2);
        if (q < last) mh = issue_h(q + 1);
        const int end = ((q < last ? p.chunk(q + 1) : c0 + nc) - c0) * 2;
        for (; t < end; t += W) {
            const Rows x = s0.r, y = rows_of(t + W * ns); const int n = x.live;
            const uint32_t s = place(k), rt = s + tr, g0 = s + O_G;
            twait(open - s0.mark); asm volatile("" ::: "memory"); SB();
            if (n > 0) {
                v16h ob4[4]; v8h obh[8]; v4i gq[8], r8[8];
                UNROLL for (int c = 0; c < 8; ++c) obh[c] = ldtr(rt + O_OB + c * 512);
                if (!whole) UNROLL for (int f = 0; f < 4; ++f) ob4[f] = cat(ldtr(rt + O_OA + f * 1024), ldtr(rt + O_OA + f * 1024 + 512));
                lds_done(); issue_o(t + W * ns, k, y); SB();                                // both images are in registers: their place takes the next tile
                UNROLL for (int c = 0; c < 8; ++c) gq[c] = ldq(g0 + rw + c * 32);
                SB();
                v8f o[8]; UNROLL for (int c = 0; c < 8; ++c) o[c] = __builtin_convertvector(obh[c], v8f);
                if (!whole) UNROLL for (int f = 0; f < 4; ++f) { UNROLL for (int c = 0; c < 8; ++c) o[c] = ph(h[c][f], ob4[f], o[c]); SB(); }
                v8f sq = o[0] * o[0]; UNROLL for (int c = 1; c < 8; ++c) sq = __builtin_elementwise_fma(o[c], o[c], sq);
                const v4f s4 = sq.lo + sq.hi; const v2f s2 = s4.lo + s4.hi; float ss = s2[0] + s2[1]; ss += swap16(ss);
                const float r = __builtin_amdgcn_rsqf(ss * (1.f / K) + eps);
                UNROLL for (int c = 0; c < 8; ++c) {
                    const v8f g = bf8(gq[c], hm); v8b z8;
                    UNROLL for (int e = 0; e < 8; e += 2) {
                        const v2b z = gated((v2f){o[c][e], o[c][e + 1]}, (v2f){g[e], g[e + 1]}, (v2f){nw[c][e], nw[c][e + 1]}, r);
                        z8[e] = z[0]; z8[e + 1] = z[1];
                    }
                    stq(g0 + rw + c * 32, (v4i)z8);
                }
                SB();
                UNROLL for (int m = 0; m < 8; ++m) r8[m] = ldq(g0 + rd + 2 * m * VP);
                lds_done(); issue_g(k, y);
                AS1 char* const po = (AS1 char*)(out + (uint64_t)((x.row + hi) * RB + head * 256 + l15 * 16));     // one address for all rows of the tile: a new one for every store would wait for the translation of the last store
                if (n == 16) { UNROLL for (int m = 0; m < 8; ++m) *(AS1 v4i*)(po + 2 * m * RB) = r8[m]; }
                else { UNROLL for (int m = 0; m < 8; ++m) if (2 * m + hi < n) *(AS1 v4i*)(po + 2 * m * RB) = r8[m]; }
            } else { issue_o(t + W * ns, k, y); issue_g(k, y); }
            SB();
            const Sent z = {y, open}; s0 = s1; s1 = ns == 3 ? s2 : z; s2 = z; k = k + 1 == ns ? 0 : k + 1;
        }
    }
}
extern "C" int LAUNCH(kda_prefill_output)(const OutputArgs* a, int heads, hipStream_t st) {
    (void)hipGetLastError();
    if (!plan_ok(a->p, heads, KIND == 1 ? 0 : KIND) || a->split < 0 || a->split > 5) return -1;                      // KIND 1 needs no start states: any bins will do
    if (KIND != 2) for (int b = 0; b < a->p.bins; ++b) if (a->p.first[b + 1] - a->p.first[b] < 1u << a->split) return -1;   // no empty parts
    auto go = [&](auto kernel) { kernel<<<pitch(a->p.bins * heads) << a->split, 32 * W, 0, st>>>(a->o, a->h, a->gate, a->w, a->out, a->eps, a->rp, a->split, Dims::of(a->p), a->p); };
    if (heads == 24) go(kda_prefill_output<24, KIND>);
    else if (heads == 12) go(kda_prefill_output<12, KIND>);
    else return -1;
    return (int)hipGetLastError();
}
#if KIND == 0
extern "C" int kda_prefill_output_args_size() { return (int)sizeof(OutputArgs); }
#endif
