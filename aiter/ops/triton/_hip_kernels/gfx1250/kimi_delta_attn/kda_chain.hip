// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// FlashKDA launch 1 for gfx1250 (wave32): every segment once, from state 0 and from the identity, outputs and transitions of both walks.
// One workgroup per (bin, head) of the plan, 8 waves on 4 SIMDs (waves w and w + 4 share one). Waves 4-7 prepare whole chunks of 32 rows alone, waves 0-3 walk the states, each 32 columns of the
// A walk and 32 of the b walk, and never exchange data. Round r prepares chunk group r (4 chunks) and walks group r - 1, then one workgroup barrier. Where a prompt ends inside the bin, the walk
// saves its segment and starts again from 0 and the identity. The number of rounds comes from the plan in the arguments: every wave runs the same number of barriers. No polls, no atomics.
// In a bin of whole prompts (KIND 1 and 3, and some bins of KIND 2) the walk starts from the real state of a prompt, needs no A walk, and writes the final states and the checkpoints itself. The scan has nothing
// to do for these prompts, and their o_b is the output.
// Order of the products and roundings: tmp = kd h, w = beta (v - tmp), u = X w, o = qd h + M u, h = gt h + kr^T u.
#include "kda_hip.h"
#include "xinv/inverse.hpp"
// LDS slot of a chunk. Images: [row tile i][half h][lane] x 16 bytes, lane = row & 15 + 16 * (column >> 3 & 1), 8 columns each.
constexpr uint32_t O_KD = 0, O_QD = 2048, O_KR = 4096, JB = 6144, O_X = 4 * JB, O_M = O_X + 2048, O_GT = O_M + 2048, O_BT = O_GT + 512, O_V = O_BT + 128, SLOT = O_V + 32 * VP, NS = 8;
constexpr uint32_t O_UD = NS * SLOT, O_CK = O_UD + 4 * 1024, O_TURN = O_CK + 4 * 128, LDSB = O_TURN + (KIND ? 4 * 16 * VP : 0), DP = 144;   // UD: up and dn of a prepare wave, CK: checkpoints and TURN: a quarter of its state for a walk wave, DP: pitch of the decay rows
static_assert(LDSB <= 327680 && LDSB > 163840 && SLOT % 128 == 0 && 32 * DP + 3 * 128 + 112 <= JB);   // more than half of the LDS: never two groups on a CU
struct ChainArgs {
    const char *q, *k, *g, *v, *beta; const float *a_log, *dt_bias;
    char *out, *maps; const int *ck_off, *ck_rows;   // raw outputs [head][chunk], records [segment, then checkpoint of each prompt][head]
    float scale, lb;
    uint32_t rp; int ckpt;                           // bytes from one token to the next in beta; 0 no checkpoints, 1 int32 rows, 2 int64 rows
    Plan p;
    char* state; const int* slot; const uint8_t* has; char* ck_state;   // states [row][head][V][K] as fp32, the row of each prompt, false: start from 0; checkpoint states
    uint64_t stride, ck_stride;                      // bytes from one row to the next in state and ck_state
    const char *gate, *nw; char* fin; float eps;     // KIND 3: output gate (bytes from one token to the next as in beta), norm weight and output of the layer
};
DI v16h ldimg(uint32_t a) { return cat((v8h)ldq(a), (v8h)ldq(a + 512)); }
template <int H, int KIND_> __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(512))) void kda_prefill_chain(const char* q, const char* k, const char* g, const char* v, const char* beta, const float* a_log, const float* dt_bias, uint32_t rp, uint32_t dims, ChainArgs a) {   // those before the struct are preloaded into SGPRs
    constexpr uint32_t RB = H * K * 2;                   // bytes from one token to the next in q, k, g, v
    code_prefetch();
    __shared__ __align__(256) char lds[LDSB];
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds;
    const int w = RFL(threadIdx.x >> 5), lane = threadIdx.x & 31, hi = lane >> 4, l15 = lane & 15, l7 = lane & 7, bin = blockIdx.x / H, head = blockIdx.x % H;
    const Dims d(dims); const int N = d.seqs, c0 = RFL(N == 1 ? d.cut(bin) : (int)a.p.first[bin]), nc = RFL(N == 1 ? d.cut(bin + 1) : (int)a.p.first[bin + 1]) - c0, ng = (nc + 3) >> 2;   // prompts, chunks and rounds of the bin
    if (nc <= 0) return;
    const uint32_t hm = high_mask();
    At at(a.p, d, c0);                                                                                              // prompt of the chunk at hand
    if (w >= 4) {
        // ---- prepare: chunks w - 4, w, w + 4, ... ----
        const uint32_t ud = L + O_UD + (w - 4) * 1024;
        const float al = ((const AS1 float*)a_log)[head]; const v4f db = *(const AS1 v4f*)(dt_bias + head * K + lane * 4);
        struct Rows { uint32_t row; int live; };                                                                   // first token of a chunk and its number of tokens
        auto rows_of = [&](int i) {
            at.to(a.p, c0 + i); const int t = at.token + (c0 + i - at.chunk) * 32, n = at.tokens - t; return Rows{(uint32_t)t, n < 32 ? n : 32};
        };
        v2i gi[32]; v16b qi[2][4], ki[2][4]; uint32_t bi;
        auto load_g = [&](Rows x) {   // 4 columns of every row. Rows without a token: -inf, which makes their gate 0
            const int live = x.live; const AS1 char* p = (const AS1 char*)(g + (uint64_t)(x.row * RB + head * 256));
            bi = *(const AS1 uint16_t*)(beta + (uint64_t)((x.row + (lane < live ? lane : live - 1)) * rp + head * 2));
            if (live == 32) { UNROLL for (int t = 0; t < 32; ++t) gi[t] = *(const AS1 v2i*)(p + lane * 8 + t * RB); }
            else { UNROLL for (int t = 0; t < 32; ++t) { gi[t] = (v2i){(int)0xFF80FF80, (int)0xFF80FF80}; if (t < live) gi[t] = *(const AS1 v2i*)(p + lane * 8 + t * RB); } }
        };
        struct In { const AS1 char *q, *k; uint32_t v[2]; };                                                       // where the q and k of this lane begin: rows it * 16 + l15, 8 columns of each half of a block
        auto in_of = [&](Rows x) {
            const uint64_t o = x.row * RB + head * 256; In n = {(const AS1 char*)(q + o), (const AS1 char*)(k + o)};
            UNROLL for (int it = 0; it < 2; ++it) n.v[it] = (uint32_t)(it * 16 + l15 < x.live ? it * 16 + l15 : x.live - 1) * RB + hi * 16;
            return n;
        };
        auto load_qk = [&](const In& n, int j) {   // 32 columns of both row tiles as operand images
            UNROLL for (int it = 0; it < 2; ++it) {
                qi[it][j] = cat(*(const AS1 v8b*)(n.q + n.v[it] + j * 64), *(const AS1 v8b*)(n.q + n.v[it] + j * 64 + 32));
                ki[it][j] = cat(*(const AS1 v8b*)(n.k + n.v[it] + j * 64), *(const AS1 v8b*)(n.k + n.v[it] + j * 64 + 32));
            }
        };
        auto gate_ahead = [&](Rows y) {                                                                            // KIND 3 makes the output: the output gate of a chunk goes to the L2
            if (KIND != 3) return;
            const uint32_t t = y.row + (lane < y.live ? lane : y.live - 1); const char* const p = a.gate + (uint64_t)(t * rp + head * 256); __builtin_prefetch(p, 0, 2); __builtin_prefetch(p + 128, 0, 2);
        };
        Rows x = {0, 32}; if (w - 4 < nc) { x = rows_of(w - 4); load_g(x); const In in = in_of(x); UNROLL for (int j = 0; j < 4; ++j) load_qk(in, j); }
        SB();                                                                                                      // the loads of the first chunk leave before anything waits
        if (w - 4 < nc) gate_ahead(x);
        const float rate = __builtin_bit_cast(float, RFL(__builtin_bit_cast(int, __builtin_fminf(ex2(al * LOG2E) * -LOG2E, -1e-30f)))), lb = a.lb * LOG2E;
        const v4f bias = db * rate;
        for (int r = 0; r <= ng; ++r) {
            const int i = 4 * r + w - 4;
            if (i < nc) {
                const int live = x.live; const bool more = i + 4 < nc; const Rows y = more ? rows_of(i + 4) : x; const In in = in_of(y);  // more: the inputs of chunk i + 4 replace the used ones
                const uint32_t s = L + (i & 7) * SLOT;
                if (more) {                                                                                        // the gates of the next chunk go to the L2 now, their registers are free only in block 3
                    const uint32_t t = y.row + (lane < y.live ? lane : y.live - 1); const AS1 char* p = (const AS1 char*)(g + (uint64_t)(t * RB + head * 256));
                    __builtin_prefetch((const char*)p, 0, 2); __builtin_prefetch((const char*)p + 128, 0, 2); __builtin_prefetch(beta + (uint64_t)(t * rp + head * 2), 0, 2);
                    gate_ahead(y);
                }
                tdm_rows<5>(RFL(s + O_V), rfl64((uint64_t)(v + (uint64_t)(x.row * RB + head * 256))), 256, 32, live, RB);
                // An LDS instruction waits until all vector work of its wave is done, about 35 clocks, needed or not. So they come in few large groups
                const float be = lane < live ? __builtin_amdgcn_rcpf(1.f + ex2(__builtin_bit_cast(float, bi << 16) * -LOG2E)) : 0.f;
                const uint32_t im = s + lane * 16, dl = s + l15 * DP + hi * 32, uh = ud + hi * 32;
                v4f dc[4][2][4], upc[4][4], dnc[4][4];                                                             // decays of the column blocks
                auto load_d = [&](int j) {
                    UNROLL for (int it = 0; it < 2; ++it) UNROLL for (int c = 0; c < 4; ++c) dc[j][it][c] = (v4f)ldq(dl + j * (JB + 128) + it * 16 * DP + (c >> 1) * 64 + (c & 1) * 16);
                    UNROLL for (int c = 0; c < 4; ++c) { upc[j][c] = (v4f)ldq(uh + j * 128 + (c >> 1) * 64 + (c & 1) * 16); dnc[j][c] = (v4f)ldq(uh + 512 + j * 128 + (c >> 1) * 64 + (c & 1) * 16); }
                };
                // ---- decays, 4 whole columns per lane: d[t] = cum[t] - cum[16], summed from row 16 outwards. Rows go through a pipeline: exp, + 1, rcp and sum are one step apart, a slow operation beside a fast one ----
                {
                    const uint32_t da = s + (lane >> 3) * (JB + 128) + l7 * 16; v2f z[2] = {}, e[2] = {}, p[2] = {}, q[2] = {}, d[2] = {}, mid[2] = {}, dr[32][2];
                    auto row = [](int n) { return n < 17 ? 16 - n : n; };                                         // order of the rows: 16 ... 0, 17 ... 31
                    dr[16][0] = dr[16][1] = (v2f){0, 0}; SB();
                    UNROLL for (int n = 0; n < 36; ++n) {
                        const int t = row(n - 4);
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const int m = c >> 1;
                            if (n >= 4 && !(c & 1)) {                                                            // q = 1 / (1 + 2^z) of row t
                                if (n - 4 < 16) dr[t - 1][m] = d[m] = __builtin_elementwise_fma(q[m], (v2f)(-lb), d[m]);
                                else if (t == 0) { mid[m] = __builtin_elementwise_fma(q[m], (v2f)(lb), -d[m]); d[m] = (v2f){0, 0}; }
                                else dr[t][m] = d[m] = __builtin_elementwise_fma(q[m], (v2f)(lb), d[m]);
                            }
                            if (n >= 3) q[m][c & 1] = __builtin_amdgcn_rcpf(p[m][c & 1]);
                            if (n >= 2 && (c & 1)) p[m] = e[m] + 1.f;
                            SB();
                        }
                        UNROLL for (int c = 0; c < 4; ++c) {
                            const int m = c >> 1;
                            if (n >= 1) e[m][c & 1] = ex2(z[m][c & 1]);
                            if (n < 32 && (c & 1)) z[m] = __builtin_elementwise_fma(bf2(gi[row(n)][m], hm), (v2f)(rate), m ? bias.hi : bias.lo);
                            SB();
                        }
                    }
                    v4f up, dn, gt;
                    UNROLL for (int c = 0; c < 4; ++c) { const float a = mid[c >> 1][c & 1], b = d[c >> 1][c & 1]; up[c] = ex2(a); dn[c] = ex2(b); gt[c] = ex2(a + b); }
                    SB();
                    *(AS3 float*)(uintptr_t)(s + O_BT + lane * 4) = be;
                    UNROLL for (int t = 0; t < 32; ++t) stq(da + t * DP, (v4i)(v4f){dr[t][0][0], dr[t][0][1], dr[t][1][0], dr[t][1][1]});
                    stq(ud + lane * 16, (v4i)up); stq(ud + 512 + lane * 16, (v4i)dn); stq(s + O_GT + lane * 16, (v4i)gt);
                    load_d(0); load_d(1); SB();
                }
                // ---- norms: the diagonal of x x^T, element l7 of the lanes in the half of their row ----
                float rq[2], rk[2]; const bool mine = (l15 >> 3) == hi;
                {
                    v8f c[4] = {}; UNROLL for (int j = 0; j < 4; ++j) UNROLL for (int m = 0; m < 4; ++m) { const v16b x = m < 2 ? qi[m][j] : ki[m - 2][j]; c[m] = pb(x, x, c[m]); }
                    UNROLL for (int m = 0; m < 4; ++m) {
                        const v8f x = c[m]; const bool b0 = l7 & 1, b1 = l7 & 2, b2 = l7 & 4; const float y0 = b0 ? x[1] : x[0], y1 = b0 ? x[3] : x[2], y2 = b0 ? x[5] : x[4], y3 = b0 ? x[7] : x[6], z0 = b1 ? y1 : y0, z1 = b1 ? y3 : y2;
                        const float v = b2 ? z1 : z0, o = swap16(v), n = __builtin_amdgcn_rsqf((mine ? v : o) + 1e-6f) * (m < 2 ? a.scale : 1.f); (m < 2 ? rq : rk)[m & 1] = (m & 1) * 16 + l15 < live ? n : 0.f;
                    }
                    SB();
                }
                // ---- operands of 32 columns at a time, and their share of the 32 x 32 products ----
                fi::Gram gr = {}; v8f m00 = {}, m10 = {}, m11 = {}; fi::Beta bt;
                UNROLL for (int j = 0; j < 4; ++j) {
                    v16h kd[2], qd[2], kr[2]; v16b kpb[2], kib[2], qpb[2];
                    UNROLL for (int it = 0; it < 2; ++it) UNROLL for (int x8 = 0; x8 < 16; x8 += 8) {               // 8 columns at a time: the exponentials beside the conversions of the inputs, then the products
                        v2f dec[4], inc[4], kn[4], qn[4], kp[4], kv[4], qp[4];
                        UNROLL for (int m = 0; m < 4; ++m) {
                            const int x = x8 + 2 * m, c = x >> 2, y = x & 3; const float d0 = dc[j][it][c][y], d1 = dc[j][it][c][y + 1];
                            dec[m][0] = ex2(d0); const v2f kb = bf2(__builtin_bit_cast(v8i, ki[it][j])[x >> 1], hm); SB(); dec[m][1] = ex2(d1); const v2f qb = bf2(__builtin_bit_cast(v8i, qi[it][j])[x >> 1], hm); SB();
                            inc[m][0] = ex2(-d0); kn[m] = kb * rk[it]; SB(); inc[m][1] = ex2(-d1); qn[m] = qb * rq[it]; SB();
                        }
                        UNROLL for (int m = 0; m < 4; ++m) { kp[m] = kn[m] * dec[m]; kv[m] = kn[m] * inc[m]; qp[m] = qn[m] * dec[m]; }
                        SB();
                        UNROLL for (int m = 0; m < 4; ++m) {
                            const int x = x8 + 2 * m, c = x >> 2, y = x & 3; const v2f u2 = {upc[j][c][y], upc[j][c][y + 1]}, n2 = {dnc[j][c][y], dnc[j][c][y + 1]};
                            const v2b b0 = __builtin_convertvector(kp[m], v2b), b1 = __builtin_convertvector(kv[m], v2b), b2 = __builtin_convertvector(qp[m], v2b);
                            kp[m] *= u2; qp[m] *= u2; kv[m] *= n2;
                            UNROLL for (int z = 0; z < 2; ++z) { kpb[it][x + z] = b0[z]; kib[it][x + z] = b1[z]; qpb[it][x + z] = b2[z]; }
                        }
                        SB();
                        UNROLL for (int m = 0; m < 4; ++m) {
                            const int x = x8 + 2 * m; const v2h h0 = __builtin_convertvector(kp[m], v2h), h1 = __builtin_convertvector(qp[m], v2h), h2 = __builtin_convertvector(kv[m], v2h);
                            UNROLL for (int z = 0; z < 2; ++z) { kd[it][x + z] = h0[z]; qd[it][x + z] = h1[z]; kr[it][x + z] = h2[z]; }
                        }
                        SB();
                    }
                    // one group: images of this block (LDS instructions of a wave run in order: its decays are read long ago), decays of the block after the next one, new inputs
                    UNROLL for (int it = 0; it < 2; ++it) UNROLL for (int half = 0; half < 2; ++half) {
                        const uint32_t o = im + j * JB + it * 1024 + half * 512;
                        stq(o + O_KD, (v4i)(half ? kd[it].hi : kd[it].lo)); stq(o + O_QD, (v4i)(half ? qd[it].hi : qd[it].lo)); stq(o + O_KR, (v4i)(half ? kr[it].hi : kr[it].lo));
                    }
                    if (j < 2) load_d(j + 2);
                    if (j == 3) {
                        const uint32_t bs = s + O_BT; bt.r0 = *(const AS3 float*)(uintptr_t)(bs + l15 * 4); bt.r1 = *(const AS3 float*)(uintptr_t)(bs + 64 + l15 * 4);
                        UNROLL for (int c = 0; c < 2; ++c) { const v4f x = (v4f)ldq(bs + hi * 32 + c * 16), y = (v4f)ldq(bs + 64 + hi * 32 + c * 16); UNROLL for (int e = 0; e < 4; ++e) { bt.c0[c * 4 + e] = x[e]; bt.c1[c * 4 + e] = y[e]; } }
                    }
                    if (more) { load_qk(in, j); if (j == 3) load_g(y); }
                    else if (j == 3) { UNROLL for (int t = 0; t < 32; ++t) asm volatile("" : "=v"(gi[t])); }                    // no new gates: tells the compiler that the old ones are not needed, their registers are free until here
                    SB();
                    gr.d0 = pb(kib[0], kpb[0], gr.d0); gr.t0 = pb(kpb[0], kib[0], gr.t0); gr.d1 = pb(kib[1], kpb[1], gr.d1); gr.t1 = pb(kpb[1], kib[1], gr.t1);
                    gr.x = pb(kib[0], kpb[1], gr.x); gr.xt = pb(kpb[1], kib[0], gr.xt);
                    m00 = pb(kib[0], qpb[0], m00); m10 = pb(kib[0], qpb[1], m10); m11 = pb(kib[1], qpb[1], m11);
                    SB();
                }
                // ---- X = (I + beta L)^-1 in registers (fi::), M = lower(qp ki^T) ----
                {
                    UNROLL for (int e = 0; e < 8; ++e) {   // strict triangles, beta belongs to the row t in both orientations
                        const bool lo = l15 > hi * 8 + e, un = l15 < hi * 8 + e;
                        gr.d0[e] = lo ? -gr.d0[e] * bt.r0 : 0.f; gr.d1[e] = lo ? -gr.d1[e] * bt.r1 : 0.f; gr.t0[e] = un ? -gr.t0[e] * bt.c0[e] : 0.f; gr.t1[e] = un ? -gr.t1[e] * bt.c1[e] : 0.f;
                        m00[e] = un ? 0.f : m00[e]; m11[e] = un ? 0.f : m11[e];
                    }
                    gr.x = -gr.x * bt.r1; gr.xt = -gr.xt * bt.c1;
                    const v4i z = {0, 0, 0, 0}; const uint32_t xs = s + O_X + lane * 16, ms = s + O_M + lane * 16;
                    const v8h h00 = f16(m00), h10 = f16(m10), h11 = f16(m11); SB();
                    const fi::Result x = fi::inverse_packed(gr); SB();
                    stq(ms, (v4i)h00); stq(ms + 512, z); stq(ms + 1024, (v4i)h10); stq(ms + 1536, (v4i)h11);
                    stq(xs, (v4i)x.lo); stq(xs + 512, z); stq(xs + 1024, (v4i)x.cross); stq(xs + 1536, (v4i)x.hi);
                }
                ll_wait_tensor(0); x = y;                                                                          // v of this chunk is in the slot
            }
            bar();
        }
        if (KIND != 3) return;
    }
#if KIND == 3
    else {
#endif
    // ---- walk: tiles 0, 1 are 32 columns of the A walk, tiles 2, 3 the same columns of the b walk. h[tile][k tile][8]: lane & 15 = column, k = 16 tile + 8 hi + element ----
    // In a bin of whole prompts there are only the tiles 2, 3: TA is the first tile
    v8f h[4][8];
    const uint32_t lc = L + O_CK + w * 128;                                                                        // LDS, one number for each prompt: the chunk behind which it has its checkpoint, strictly inside the prompt
    if (a.ckpt) {
        int cut = -1;
        if (lane < N) {
            const int pos = ((const AS1 int*)a.ck_off)[lane], row = ((const AS1 int*)a.ck_rows)[a.ckpt == 2 ? 2 * lane + 1 : lane];   // of the row only the sign counts
            if (row >= 0 && pos > 0 && pos < a.p.token(lane + 1) - a.p.token(lane) && pos % 32 == 0) cut = a.p.chunk(lane) + (pos >> 5);
        }
        *(AS3 int*)(uintptr_t)(lc + lane * 4) = cut; lds_done();
    }
    auto cut_of = [&](int q) { return a.ckpt ? RFL(*(const AS3 int*)(uintptr_t)(lc + q * 4)) : -1; };
    const uint32_t tr = (hi * 8 + l7 + (lane >> 3 & 1) * 16) * 16, tv = (hi * 8 + l7) * VP + (lane >> 3 & 1) * 16;  // sources of the transposing loads
    AS1 char* const oc = (AS1 char*)(a.out + (uint64_t)(uint32_t)(head * (N == 1 ? at.chunks : a.p.chunk(N)) + c0) * OSTR);
    struct Head { v16h kd[2], qd[2]; v4i v[2][2]; };                                                               // operands of the first products of a chunk
    auto load_j = [&](uint32_t im, int j, v16h* kd, v16h* qd) { kd[0] = ldimg(im + j * JB + O_KD); kd[1] = ldimg(im + j * JB + O_KD + 1024); qd[0] = ldimg(im + j * JB + O_QD); qd[1] = ldimg(im + j * JB + O_QD + 1024); };
    auto load_kr = [&](uint32_t st, uint32_t sh, int kk, v16h* kr, v8f* gt) {                                      // tile kk of kr, transposed, and its decays
        const uint32_t a = st + (kk >> 1) * JB + O_KR + (kk & 1) * 512; kr[kk] = cat(ldtr(a), ldtr(a + 1024));
        const v4f g0 = (v4f)ldq(sh + O_GT + kk * 64), g1 = (v4f)ldq(sh + O_GT + kk * 64 + 16); gt[kk] = (v8f){g0[0], g0[1], g0[2], g0[3], g1[0], g1[1], g1[2], g1[3]};
    };
    auto load_bt = [&](uint32_t sh, v8f* bt) { UNROLL for (int c = 0; c < 4; ++c) { const v4f x = (v4f)ldq(sh + O_BT + (c >> 1) * 64 + (c & 1) * 16); UNROLL for (int e = 0; e < 4; ++e) bt[c >> 1][(c & 1) * 4 + e] = x[e]; } };
    auto load_head = [&](int i, Head& nx) {
        const uint32_t s = L + (i & 7) * SLOT, vs = s + O_V + tv + w * 64;
        SB(); UNROLL for (int T = 0; T < 2; ++T) UNROLL for (int it = 0; it < 2; ++it) nx.v[T][it] = (v4i)ldtr(vs + T * 32 + it * 16 * VP);
        load_j(s + lane * 16, 0, nx.kd, nx.qd); SB();
    };
    auto walk = [&]<int TA>(std::integral_constant<int, TA>, int i, int next, const Head& nx, Head& nn) {   // nx: head of chunk i, nn: head of chunk next (the last chunk of a group loads its own again: no branch, and never a slot of the group in preparation)
        const uint32_t s = L + (i & 7) * SLOT, im = s + lane * 16, st = s + tr, sh = s + hi * 32;
        constexpr int NT = 4 - TA; v8f tm[4][2], o[4][2], bt[2]; v16h kd[2], qd[2], X[2], M[2], u[4];
        UNROLL for (int T = TA; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) { o[T][it] = (v8f)(0.f); tm[T][it] = T < 2 ? (v8f)(0.f) : bf8(nx.v[T - 2][it], hm); }
        kd[0] = nx.kd[0]; kd[1] = nx.kd[1]; qd[0] = nx.qd[0]; qd[1] = nx.qd[1];
        constexpr int Q0[5] = {0, 0, 2, 5, 8};
        auto cx = [&](v16h& y, int T, int jj, int p) { UNROLL for (int q = Q0[p]; q < Q0[p + 1]; ++q) { const v8f& z = h[T][2 * jj + (q >> 2)]; const int e = (q & 3) * 2; v2h c = __builtin_convertvector(((v2f){z[e], z[e + 1]}), v2h); asm volatile("" : "+v"(c)); y[2 * q] = c[0]; y[2 * q + 1] = c[1]; } };
        auto cu = [&](v16h& y, const v8f* t, int p, bool beta) { const int it = p >> 1; UNROLL for (int e = (p & 1) * 4; e < (p & 1) * 4 + 4; e += 2) { v2f a = {t[it][e], t[it][e + 1]}; if (beta) a = a * -(v2f){bt[it][e], bt[it][e + 1]}; v2h c = __builtin_convertvector(a, v2h); asm volatile("" : "+v"(c)); y[8 * it + e] = c[0]; y[8 * it + e + 1] = c[1]; } };
        v16h xq; UNROLL for (int p = 0; p < 4; ++p) cx(xq, TA, 0, p);
        UNROLL for (int j = 0; j < 4; ++j) {                                                                      // kd h - v for the b walk, kd h for the A walk, qd h
            v16h kn[2], qn[2];
            if (j < 3) load_j(im, j + 1, kn, qn);
            else {
                X[0] = ldimg(im + O_X); X[1] = ldimg(im + O_X + 1024);
                load_bt(sh, bt);
            }
            SB();
            if (j < 3) {
                UNROLL for (int T = TA; T < 4; ++T) {
                    const v16h x = xq; v16h y; const int Tn = T == 3 ? TA : T + 1, jn = j + (T == 3);                       // the operand of the next tile is converted in the free slots beside these products
                    UNROLL for (int it = 0; it < 2; ++it) { tm[T][it] = j == 0 && T >= 2 ? ph<1>(kd[it], x, tm[T][it]) : ph(kd[it], x, tm[T][it]); SB(); cx(y, Tn, jn, it); SB(); }
                    UNROLL for (int it = 0; it < 2; ++it) { o[T][it] = ph(qd[it], x, o[T][it]); SB(); cx(y, Tn, jn, 2 + it); SB(); }
                    xq = y;
                }
                UNROLL for (int it = 0; it < 2; ++it) { kd[it] = kn[it]; qd[it] = qn[it]; }
            } else {
                UNROLL for (int T = TA; T < 4; ++T) {                                                              // w = beta (v - kd h) of a tile between the products of the next one
                    const v16h x = xq; v16h y, z;
                    auto side = [&](int p) { SB(); if (T > TA) cu(z, tm[T - 1], p, true); if (T < 3) cx(y, T + 1, 3, p); SB(); };
                    UNROLL for (int it = 0; it < 2; ++it) { tm[T][it] = ph(kd[it], x, tm[T][it]); side(it); }
                    UNROLL for (int it = 0; it < 2; ++it) { o[T][it] = ph(qd[it], x, o[T][it]); side(2 + it); }
                    if (T > TA) u[T - 1] = z; if (T < 3) xq = y;
                }
            }
        }
        v16h kr[8]; v8f gt[8];
        auto hg = [&](int T, int kk) { h[T][kk] = h[T][kk] * gt[kk]; };
        auto load_k = [&](int kk) { load_kr(st, sh, kk, kr, gt); };
        M[0] = ldimg(im + O_M); M[1] = ldimg(im + O_M + 1024); load_k(0); load_k(1); SB();
        v8f tx[4][2]; v16h u2[4], u3;
        UNROLL for (int T = TA; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) {
            const int n = 2 * (T - TA) + it, m = n - NT; tx[T][it] = ph(X[it], T == 3 ? u3 : u[T], (v8f)(0.f)); SB();
            if (m < 0) UNROLL for (int q = 0; q < 4 / NT; ++q) cu(u3, tm[3], n * (4 / NT) + q, true); else UNROLL for (int q = 0; q < 2; ++q) cu(u2[TA + (m >> 1)], tx[TA + (m >> 1)], (m & 1) * 2 + q, false);
            SB();
        }
        v8h os[4][2];
        UNROLL for (int T = TA; T < 4; ++T) {
            UNROLL for (int it = 0; it < 2; ++it) {
                const int n = 2 * (T - TA) + it, m = TA + NT / 2 + (n >> 1); o[T][it] = ph(M[it], u2[T], o[T][it]); SB();
                if (n < NT) UNROLL for (int q = 0; q < 2; ++q) cu(u2[m], tx[m], (n & 1) * 2 + q, false); else hg(TA + n - NT, 0);
                SB();
            }
            u[T] = u2[T];
        }
        load_k(2); load_k(3); load_k(4); SB();
        UNROLL for (int T = TA; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it)
            *(AS1 v8h*)(oc + (uint64_t)(uint32_t)i * OSTR + (T >> 1) * 8192 + (2 * w + (T & 1)) * 1024 + (it * 512 + lane * 16)) = os[T][it] = f16(o[T][it]);
        SB();
        UNROLL for (int kk = 0; kk < 8; ++kk) {
            if (kk == 2) { load_k(5); load_k(6); load_k(7); load_head(next, nn); }
            UNROLL for (int T = TA; T < 4; ++T) { h[T][kk] = ph(kr[kk], u[T], h[T][kk]); SB(); if (kk < 7) hg(T, kk + 1); SB(); }
        }
        UNROLL for (int T = TA; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) asm volatile("" :: "v"(os[T][it]));   // keeps the registers of the open stores: reusing them earlier waits for their address translation
    };
#if KIND % 2 == 0
    // First chunk of a segment: the state is the identity (A walk) or 0 (b walk), so kd h and qd h are columns of kd and qd, or 0
    auto start = [&](int i, int next, const Head& nx, Head& nn) {
        int ln; asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(ln));                                             // the lane number is made here: known before the loop, the values would take registers from the walk
        const int l15 = ln & 15, hi = ln >> 4; const uint32_t s = L + (i & 7) * SLOT, im = s + ln * 16, st = s + (hi * 8 + (ln & 7) + (ln >> 3 & 1) * 16) * 16, sh = s + hi * 32;
        v8f o[4][2], bt[2]; v8h kc[2][2], qc[2][2]; v16h X[2], M[2], u[4], kr[8]; v8f gt[8];
        auto load_k = [&](int kk) { load_kr(st, sh, kk, kr, gt); };
        UNROLL for (int T = 0; T < 2; ++T) UNROLL for (int it = 0; it < 2; ++it) { const uint32_t c = st + w * JB + T * 512 + it * 1024; kc[T][it] = ldtr(c + O_KD); qc[T][it] = ldtr(c + O_QD); }   // transposed as kr: a lane holds a column of the state
        load_bt(sh, bt);
        X[0] = ldimg(im + O_X); X[1] = ldimg(im + O_X + 1024); M[0] = ldimg(im + O_M); M[1] = ldimg(im + O_M + 1024); UNROLL for (int kk = 0; kk < 4; ++kk) load_k(kk);
        SB();
        UNROLL for (int T = 0; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) {
            const v8f x = T < 2 ? __builtin_convertvector(kc[T & 1][it], v8f) : 0.f - bf8(nx.v[T & 1][it], hm); const v8h y = f16(x * -bt[it]);
            UNROLL for (int e = 0; e < 8; ++e) u[T][it * 8 + e] = y[e];
            o[T][it] = T < 2 ? __builtin_convertvector(qc[T & 1][it], v8f) : (v8f)(0.f);
        }
        SB();
        v8f tx[4][2]; v8h os[4][2];
        UNROLL for (int T = 0; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) tx[T][it] = ph(X[it], u[T], (v8f)(0.f));
        SB();
        UNROLL for (int T = 0; T < 4; ++T) { const v8h a = f16(tx[T][0]), b = f16(tx[T][1]); u[T] = cat(a, b); SB(); UNROLL for (int it = 0; it < 2; ++it) o[T][it] = ph(M[it], u[T], o[T][it]); SB(); }
        UNROLL for (int kk = 4; kk < 8; ++kk) load_k(kk);
        load_head(next, nn);
        UNROLL for (int T = 0; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it)
            *(AS1 v8h*)(oc + (uint64_t)(uint32_t)i * OSTR + (T >> 1) * 8192 + (2 * w + (T & 1)) * 1024 + (it * 512 + ln * 16)) = os[T][it] = f16(o[T][it]);
        SB();
        UNROLL for (int kk = 0; kk < 8; ++kk) UNROLL for (int T = 0; T < 4; ++T) {
            v8f c = (v8f)(0.f);
            if (T == (kk & 1)) UNROLL for (int e = 0; e < 8; ++e) c[e] = w == kk >> 1 && l15 == hi * 8 + e ? gt[kk][e] : 0.f;       // decay times the identity
            h[T][kk] = ph(kr[kk], u[T], c); SB();
        }
        UNROLL for (int T = 0; T < 4; ++T) UNROLL for (int it = 0; it < 2; ++it) asm volatile("" :: "v"(os[T][it]));
    };
    auto save = [&](int m) {                                                                                       // record m of this head, straight from the registers
        int ln; asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(ln));                                             // lane number and addresses are made here, not before the loop: there they would take registers from the walk
        AS1 char* const p = (AS1 char*)(a.maps + (uint64_t)(uint32_t)(m * H + head) * REC); AS1 char *const pa = p + w * 8192 + ln * 16, *const pb = p + MAP + w * 16384 + ln * 16;
        UNROLL for (int T = 0; T < 2; ++T) UNROLL for (int kk = 0; kk < 8; ++kk) {
            *(AS1 v8h*)(pa + T * 4096 + kk * 512) = f16(h[T][kk]);
            UNROLL for (int f = 0; f < 2; ++f) *(AS1 v4f*)(pb + T * 8192 + kk * 1024 + f * 512) = f ? h[T + 2][kk].hi : h[T + 2][kk].lo;
            SB();
        }
        auto diagonal = [&](int T, int kk, const v8f& x) {                                                         // it stands behind the tiles in fp32, in its tile it becomes 0
            const int l15 = ln & 15; const bool b0 = ln & 1, b1 = ln & 2, b2 = ln & 4;
            const float y0 = b0 ? x[1] : x[0], y1 = b0 ? x[3] : x[2], y2 = b0 ? x[5] : x[4], y3 = b0 ? x[7] : x[6], z0 = b1 ? y1 : y0, z1 = b1 ? y3 : y2;
            if ((l15 >> 3) == (ln >> 4)) { *(AS1 float*)(p + K * K * 2 + (kk * 16 + l15) * 4) = b2 ? z1 : z0; *(AS1 _Float16*)(pa + T * 4096 + kk * 512 + (ln & 7) * 2) = 0; }
        };
        if (w == 0) { diagonal(0, 0, h[0][0]); diagonal(1, 1, h[1][1]); }
        else if (w == 1) { diagonal(0, 2, h[0][2]); diagonal(1, 3, h[1][3]); }
        else if (w == 2) { diagonal(0, 4, h[0][4]); diagonal(1, 5, h[1][5]); }
        else { diagonal(0, 6, h[0][6]); diagonal(1, 7, h[1][7]); }
    };
#endif
#if KIND
    // States of the prompts of this bin: these 32 columns, [column][k]. A row of a prompt without a start state may hold the state of an earlier owner: never read it
    int row = 0, has = 0, ck = 0;                                                                                  // one prompt for each lane
    if (lane < N) { row = ((const AS1 int*)a.slot)[lane]; has = ((const AS1 uint8_t*)a.has)[lane]; if (a.ckpt) ck = ((const AS1 int*)a.ck_rows)[a.ckpt == 2 ? 2 * lane : lane]; }
    // Loads and stores of a state fill whole cache lines: 2 columns x 64 k in an instruction. The registers of the walk have 16 columns x 16 k, so a state turns in LDS, a quarter of it at a time
    typedef v4f Lines[2][2][8];                                                                                    // [column tile][half of k][pair of columns], lane = column of the pair * 16 + 4 k
    auto place = [&](char* base, uint64_t stride, int rows, int q) { return (AS1 char*)(base + (uint64_t)(uint32_t)__builtin_amdgcn_readlane(rows, q) * stride + (uint64_t)(uint32_t)(head * K * K * 4 + (w * 32 + hi) * K * 4 + l15 * 16)); };
    auto turn = [&](Lines& x, bool in) {                                                                           // LDS instructions of a wave run in order: no waits
        const uint32_t b = L + O_TURN + w * 16 * VP, c = b + l15 * VP + hi * 32, d = b + hi * VP + l15 * 16;
        UNROLL for (int T = 0; T < 2; ++T) UNROLL for (int m = 0; m < 2; ++m) {
            UNROLL for (int n = 0; n < 8; ++n) { const v8f& z = h[T + 2][m * 4 + (n >> 1)]; if (in) stq(d + n * 2 * VP, (v4i)x[T][m][n]); else stq(c + (n >> 1) * 64 + (n & 1) * 16, (v4i)(n & 1 ? z.hi : z.lo)); }
            UNROLL for (int n = 0; n < 8; ++n) { v8f& z = h[T + 2][m * 4 + (n >> 1)]; if (in) { const v4f y = (v4f)ldq(c + (n >> 1) * 64 + (n & 1) * 16); if (n & 1) z.hi = y; else z.lo = y; } else x[T][m][n] = (v4f)ldq(d + n * 2 * VP); }
        }
    };
    Lines next;                                                                                                    // start state of the next prompt, on its way while the wave walks the one before it
    auto fetch = [&](int q) {
        if (__builtin_amdgcn_readlane(has, q)) { const AS1 char* const p = place(a.state, a.stride, row, q); UNROLL for (int e = 0; e < 32; ++e) next[e >> 4][e >> 3 & 1][e & 7] = *(const AS1 v4f*)(p + (e >> 4) * 8192 + (e >> 3 & 1) * 256 + (e & 7) * 1024); }
        else UNROLL for (int e = 0; e < 32; ++e) next[e >> 4][e >> 3 & 1][e & 7] = (v4f)(0.f);
    };
    auto put = [&](AS1 char* p) { Lines x; turn(x, false); UNROLL for (int e = 0; e < 32; ++e) *(AS1 v4f*)(p + (e >> 4) * 8192 + (e >> 3 & 1) * 256 + (e & 7) * 1024) = x[e >> 4][e >> 3 & 1][e & 7]; };
#endif
#if KIND == 2
    if (a.p.span[at.q] >> 16 == 1)                                                                               // whole prompts. Both sides run the same number of barriers
#endif
#if KIND
    {
        int cut = cut_of(at.q); bool fresh = KIND != 3; fetch(at.q);
        if (KIND == 3) { turn(next, true); if (at.chunks < c0 + nc) fetch(at.q + 1); SB(); }                       // in round 0, which only prepares. In longer bins the loads would delay the other waves
        for (int r = 0; r <= ng; ++r) {
            const int first = r ? 4 * r - 4 : 0, last = 4 * r < nc ? 4 * r : nc;
            if (first < last) {
                Head nx; load_head(first, nx);
                for (int i = first; i < last; ++i) {
                    if (fresh) { turn(next, true); if (at.chunks < c0 + nc) fetch(at.q + 1); SB(); }
                    Head nn; walk(std::integral_constant<int, 2>(), i, i + 1 < last ? i + 1 : i, nx, nn);
                    nx = nn; fresh = false;
                    const int c = c0 + i + 1; const bool end = c == at.chunks;
                    if (c == cut) put(place(a.ck_state, a.ck_stride, ck, at.q));                                   // the final state wins over a checkpoint in the same row: this wave stores it later
                    if (end) put(place(a.state, a.stride, row, at.q));
                    if (end && i + 1 < nc) { fresh = true; at.to(a.p, c); cut = cut_of(at.q); }
                }
            }
            if (KIND == 3 && r == ng) { asm volatile("" ::: "memory"); ll_wait_store(0); }                // the raw outputs have to be in the memory before other waves read them
            bar();
        }
    }
#endif
#if KIND == 3
    }
    // The output of the layer. For short bins launch 3 would cost more. The RMS norm of a row needs all 128 columns, and a walk wave has 32 of them. So the raw outputs go to the scratch as
    // for launch 3 (they stay in the L2). Behind the last barrier wave w takes the tiles w, w + 8, ... of 16 rows and all columns
    {
        int ln; asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(ln)); const int hi = ln >> 4, l15 = ln & 15, l7 = ln & 7;   // made here: over the walk they would take registers from it
        At to(a.p, d, c0);
        const char* const raw = a.out + (uint64_t)(uint32_t)(head * (N == 1 ? to.chunks : a.p.chunk(N)) + c0) * OSTR + 8192;
        const uint32_t b = L + w * SLOT, rw = b + l15 * VP + hi * 16, rd = b + hi * VP + l15 * 16;                 // 16 rows x VP in a slot, all of them are free now: from lines to rows and back
        v4i nw[8]; UNROLL for (int c = 0; c < 8; ++c) nw[c] = *(const AS1 v4i*)(a.nw + c * 32 + hi * 16);
        _Pragma("clang loop unroll(disable)") for (int t = w; t < 2 * nc; t += 8) {
            const int i = t >> 1; to.to(a.p, c0 + i); const int first = to.token + (c0 + i - to.chunk) * 32 + (t & 1) * 16, live = to.tokens - first;   // first token of the tile, how many rows have one
            AS1 char *const po = (AS1 char*)(raw + (uint64_t)(uint32_t)i * OSTR + (t & 1) * 512 + (hi * 8 + l7 + (ln >> 3 & 1) * 16) * 16), *const pg = (AS1 char*)(a.gate + (uint64_t)(uint32_t)(head * 256 + l15 * 16));
            AS1 char* const pf = (AS1 char*)(a.fin + (uint64_t)(uint32_t)((first + hi) * RB + head * 256 + l15 * 16)); v4i x[8]; v8h oh[8]; v8f o[8];
            UNROLL for (int c = 0; c < 8; ++c) oh[c] = (v8h)__builtin_amdgcn_global_load_tr16_b128_v8i16((AS1 v8s*)(po + c * 1024));
            UNROLL for (int m = 0; m < 8; ++m) { const int y = 2 * m + hi; x[m] = *(const AS1 v4i*)(pg + (uint64_t)((first + (y < live ? y : live - 1)) * rp)); }   // behind the end of the prompt its last row again
            SB();
            UNROLL for (int m = 0; m < 8; ++m) stq(rd + 2 * m * VP, x[m]);
            UNROLL for (int c = 0; c < 8; ++c) x[c] = ldq(rw + c * 32);
            UNROLL for (int c = 0; c < 8; ++c) o[c] = __builtin_convertvector(oh[c], v8f);
            v8f sq = o[0] * o[0]; UNROLL for (int c = 1; c < 8; ++c) sq = __builtin_elementwise_fma(o[c], o[c], sq);
            const v4f s4 = sq.lo + sq.hi; const v2f s2 = s4.lo + s4.hi; float ss = s2[0] + s2[1]; ss += swap16(ss);
            const float r = __builtin_amdgcn_rsqf(ss * (1.f / K) + a.eps); SB();
            UNROLL for (int c = 0; c < 8; ++c) {
                const v8f g = bf8(x[c], hm), n = bf8(nw[c], hm); v8b y;
                UNROLL for (int e = 0; e < 8; e += 2) { const v2f v = {o[c][e], o[c][e + 1]}, ww = {n[e], n[e + 1]}; const v2b z = gated(v, (v2f){g[e], g[e + 1]}, ww, r); y[e] = z[0]; y[e + 1] = z[1]; }
                x[c] = (v4i)y; SB();
            }
            UNROLL for (int c = 0; c < 8; ++c) stq(rw + c * 32, x[c]);
            UNROLL for (int m = 0; m < 8; ++m) x[m] = ldq(rd + 2 * m * VP);
            SB();
            UNROLL for (int m = 0; m < 8; ++m) if (2 * m + hi < live) *(AS1 v4i*)(pf + 2 * m * RB) = x[m];
        }
    }
#endif
#if KIND == 2
    else
#endif
#if KIND % 2 == 0
    {
        int cut = cut_of(at.q); bool fresh = true;
        for (int r = 0; r <= ng; ++r) {
            const int first = r ? 4 * r - 4 : 0, last = 4 * r < nc ? 4 * r : nc;
            if (first < last) {
                Head nx; load_head(first, nx);
                for (int i = first; i < last; ++i) {
                    Head nn; if (fresh) start(i, i + 1 < last ? i + 1 : i, nx, nn); else walk(std::integral_constant<int, 0>(), i, i + 1 < last ? i + 1 : i, nx, nn);
                    nx = nn; fresh = false;
                    const int c = c0 + i + 1; const bool end = c == at.chunks, stop = end || i + 1 == nc;   // behind this chunk: the prompt ends, or the bin
                    if (stop || c == cut) {                                                                        // around the loop, else its conversions to fp16 move into the walk of every chunk
                        const int rec[2] = {c == cut ? a.p.bins + N - 1 + at.q : -1, stop ? bin + at.q : -1};
                        _Pragma("clang loop unroll(disable)") for (int t = 0; t < 2; ++t) if (rec[t] >= 0) save(rec[t]);
                    }
                    if (end && i + 1 < nc) { fresh = true; at.to(a.p, c); cut = cut_of(at.q); }
                }
            }
            bar();
        }
    }
#endif
}
extern "C" int LAUNCH(kda_prefill_chain)(const ChainArgs* a, int heads, hipStream_t st) {
    (void)hipGetLastError();
    if (!plan_ok(a->p, heads, KIND == 3 ? 1 : KIND) || (KIND == 3 && !(a->gate && a->nw && a->fin))) return -1;
    auto go = [&](auto kernel) { kernel<<<a->p.bins * heads, 256, 0, st>>>(a->q, a->k, a->g, a->v, a->beta, a->a_log, a->dt_bias, a->rp, Dims::of(a->p), *a); };
    if (heads == 24) go(kda_prefill_chain<24, KIND>);
    else if (heads == 12) go(kda_prefill_chain<12, KIND>);
    else return -1;
    return (int)hipGetLastError();
}
#if KIND == 0
extern "C" int kda_prefill_chain_args_size() { return (int)sizeof(ChainArgs); }
#endif
