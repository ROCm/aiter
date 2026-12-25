// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
// FlashKDA launch 2 for gfx1250 (wave32): chains the segments of every prompt, h' = A h + diag h + b, and writes the start state of each segment, the final states and the checkpoints.
// One workgroup per (prompt, head, VT tiles of 16 V columns), 8 waves, each with 16 of the 128 values of K. The steps are the bins that the prompt touches. In a step every wave needs the whole state
// of the last one: it goes through LDS, two areas in turns, with one barrier per step. That barrier also covers the maps: the wave that loads the maps of a step waits for them before it.
// Loops, waits and barriers follow from the plan in the arguments and never from memory contents. No polls, no atomics.
#include "kda_hip.h"
struct ScanArgs {
    const char* maps; char *hin, *state; const int* slot; const uint8_t* has;   // records of the chain launch; start states [segment][head]; state rows and the row of each prompt; false: start from 0
    char* ck_state; const int *ck_off, *ck_rows;
    uint64_t stride, ck_stride;                      // bytes from one row to the next in state and ck_state: [head][V][K] as fp32
    int heads, ckpt;                                 // ckpt: 0 no checkpoints, 1 int32 rows, 2 int64 rows
    Plan p;
    int picks; uint32_t pick[MAXQ];                  // KIND 2: only these prompts, the ones that the plan cuts
};
// The arguments before the struct are preloaded into SGPRs: the first loads do not wait for the memory of the arguments
constexpr int AHEAD = 4;                             // steps whose maps are on their way: more of them only share the bandwidth of the CU, and the step at hand waits longer
template <int VT> constexpr int RING = VT == 1 ? 7 : VT == 2 ? 6 : VT == 4 ? 4 : 2;                                // segments in LDS, less than 8: a wave never has the maps of two steps on their way
template <int VT, int KIND_> __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(512)))
void kda_prefill_scan(const char* maps, char* hin, char* state, const int* slot_, const uint8_t* has, uint64_t stride, int H, int ckpt, int seqs_, int bins, ScanArgs a) {   // seqs_: prompts | picks << 16
    constexpr int NS = RING<VT>, D = AHEAD < NS ? AHEAD : NS; constexpr uint32_t SLOT = MAP + VT * 8192, XB = VT * 4096, O_X = NS * SLOT, O_TURN = O_X + 2 * XB, TP = 80, LDSB = O_TURN + (VT > 1 ? 8 * 16 * TP : 0);       // XB: a state as fp16; TURN: a column tile of a state for every wave, TP bytes for each column
    static_assert(LDSB <= 327680 && LDSB > 163840 && NS < 8);                                      // more than half of the LDS: never two groups on a CU
    static_assert(D >= 2 && D <= NS);                                                                              // with D = 1 the maps of a step would be asked for behind the barrier that waits for them
    code_prefetch();
    __shared__ __align__(256) char lds[LDSB];
    const uint32_t L = (uint32_t)(uintptr_t)(AS3 char*)lds;
    const int w = RFL(threadIdx.x >> 5), lane = threadIdx.x & 31, hi = lane >> 4, l15 = lane & 15, l7 = lane & 7, seqs = KIND == 2 ? seqs_ & 0xFFFF : seqs_, pairs = (KIND == 2 ? seqs_ >> 16 : seqs) * H, pt = pitch(pairs), pair = blockIdx.x % pt, head = pair % H, vt = blockIdx.x / pt * VT;
    if (pair >= pairs) return;
    const int q = KIND == 2 ? (int)a.pick[pair / H] : pair / H;
    const int b0 = seqs > 1 ? a.p.span[q] & 0xFFFF : 0, m = seqs > 1 ? a.p.span[q] >> 16 : bins, total = m + (ckpt != 0);   // steps, the last one is the checkpoint. One prompt does not look into the table: that load is slow
    auto slot = [&](int j) { return L + (uint32_t)(j % NS) * SLOT; };
    auto issue = [&](int j) {                                                                                      // maps of step j
        if (j >= total || w != (j & 7)) return;
        const uint64_t r = (uint64_t)maps + (uint64_t)(uint32_t)((j < m ? b0 + q + j : bins + seqs - 1 + q) * H + head) * REC;
        tdm_rows<0>(slot(j), r, 512, MAP / 512, MAP / 512, 512); tdm_rows<0>(slot(j) + MAP, r + MAP + vt * 8192, 512, VT * 16, VT * 16, 512);
    };
    UNROLL for (int j = 0; j < D; ++j) issue(j);
    // Loads and stores of a state take blocks of 64 bytes, 8 columns x 16 k in an instruction. The products want 16 columns x 8 k in the lanes, so the tiles turn in LDS. LDS instructions of a wave run in order: no waits.
    // With one tile in a group there is too little to move: it goes as the registers have it
    const uint32_t tb = L + O_TURN + w * 16 * TP, tm = tb + (lane >> 2) * TP + (lane & 3) * 16, tl = tb + l15 * TP + hi * 32;
    const uint64_t part = (uint64_t)(uint32_t)(head * K * K * 4 + (vt * 16 + (VT > 1 ? lane >> 2 : l15)) * K * 4 + w * 64 + (VT > 1 ? (lane & 3) * 16 : hi * 32));      // this lane's place in a state
    auto put = [&](AS1 char* p, const v8f* z) {
        if constexpr (VT == 1) *(AS1 v8f*)p = z[0];
        else {
            v4f x[VT][2]; UNROLL for (int v = 0; v < VT; ++v) { stq(tl, (v4i)z[v].lo); stq(tl + 16, (v4i)z[v].hi); UNROLL for (int f = 0; f < 2; ++f) x[v][f] = (v4f)ldq(tm + f * 8 * TP); }
            SB(); UNROLL for (int v = 0; v < VT; ++v) UNROLL for (int f = 0; f < 2; ++f) *(AS1 v4f*)(p + (v * 16 + f * 8) * K * 4) = x[v][f];
        }
    };
    // The start state. A row of a prompt without one may hold the state of an earlier owner: never read it
    AS1 char* const row = (AS1 char*)(state + (int64_t)RFL(((const AS1 int*)slot_)[q]) * (int64_t)stride + part);
    v8f h[VT] = {}, hc[VT] = {};
    if (RFL(((const AS1 uint8_t*)has)[q])) {
        if constexpr (VT == 1) h[0] = *(const AS1 v8f*)row;
        else {
            v4f x[VT][2]; UNROLL for (int v = 0; v < VT; ++v) UNROLL for (int f = 0; f < 2; ++f) x[v][f] = *(const AS1 v4f*)(row + (v * 16 + f * 8) * K * 4);
            UNROLL for (int v = 0; v < VT; ++v) { UNROLL for (int f = 0; f < 2; ++f) stq(tm + f * 8 * TP, (v4i)x[v][f]); h[v] = cat((v4f)ldq(tl), (v4f)ldq(tl + 16)); }
        }
    }
    int jc = -1; AS1 char* cr = row;                                                                               // the checkpoint lies in segment jc and goes to row cr
    if (ckpt) {
        const int pos = RFL(((const AS1 int*)a.ck_off)[q]), lo = RFL(((const AS1 int*)a.ck_rows)[ckpt == 2 ? 2 * q : q]), sign = ckpt == 2 ? RFL(((const AS1 int*)a.ck_rows)[2 * q + 1]) : lo;
        const bool ok = sign >= 0 && pos > 0 && pos < a.p.token(q + 1) - a.p.token(q) && pos % 32 == 0;
        cr = (AS1 char*)(a.ck_state + (int64_t)(((uint64_t)(uint32_t)sign << 32 | (uint32_t)lo) & (ckpt == 2 ? ~0ull : 0xFFFFFFFFull)) * (int64_t)a.ck_stride + part);
        const bool other = RFL((int)((uint64_t)cr >> 32)) != RFL((int)((uint64_t)row >> 32)) || RFL((int)(uint64_t)cr) != RFL((int)(uint64_t)row);   // the final state wins over a checkpoint in the same row
        const int c = a.p.chunk(q) + (pos >> 5);
        if (ok && other) for (int j = 0; j < m; ++j) if ((int)a.p.first[b0 + j] < c) jc = j;
    }
    const uint32_t tr = (hi * 8 + l7 + (lane >> 3 & 1) * 16) * 16;                                                 // sources of the transposing loads
    for (int j = 0; j < total; ++j) {
        if (j == jc) UNROLL for (int v = 0; v < VT; ++v) hc[v] = h[v];
        if (j == m) UNROLL for (int v = 0; v < VT; ++v) h[v] = hc[v];
        const uint32_t X = L + O_X + (j & 1) * XB; v8h own[VT];
        UNROLL for (int v = 0; v < VT; ++v) { own[v] = f16(h[v]); stq(X + v * 4096 + w * 512 + lane * 16, (v4i)own[v]); }
        if (w == (j & 7)) ll_wait_tensor(0);                                                                       // its only open loads are those of step j
        bar();
        if (j > 0) issue(j - 1 + D);                                                                               // all reads of step j - 1 are done: its slot takes the next maps
        const uint32_t s = slot(j), sa = s + tr + w * 512, sd = s + K * K * 2 + w * 64 + hi * 32, sb = s + MAP + w * 1024 + lane * 16;
        v16h n[4], x[VT][4]; v8f b[VT];
        auto load = [&](int v) {
            UNROLL for (int t = 0; t < 4; ++t) x[v][t] = cat((v8h)ldq(X + v * 4096 + t * 1024 + lane * 16), (v8h)ldq(X + v * 4096 + t * 1024 + 512 + lane * 16));
            b[v] = cat((v4f)ldq(sb + v * 8192), (v4f)ldq(sb + v * 8192 + 512));
        };
        UNROLL for (int t = 0; t < 4; ++t) n[t] = cat(ldtr(sa + t * 8192), ldtr(sa + t * 8192 + 4096));
        const v8f d = cat((v4f)ldq(sd), (v4f)ldq(sd + 16));
        UNROLL for (int v = 0; v < VT && v < 4; ++v) load(v);
        SB();
        if (j < m) {
            AS1 char* const p = (AS1 char*)(hin + (uint64_t)(uint32_t)((b0 + q + j) * H + head) * HIN + (vt * 4096 + w * 512 + lane * 16));
            UNROLL for (int v = 0; v < VT; ++v) *(AS1 v8h*)(p + v * 4096) = own[v];
        }
        SB();
        UNROLL for (int v = 0; v < VT; ++v) {
            v8f z = __builtin_elementwise_fma(h[v], d, b[v]); UNROLL for (int t = 0; t < 4; ++t) z = ph(n[t], x[v][t], z);
            h[v] = z; if (v + 4 < VT) load(v + 4);
            SB();
        }
        if (j == m - 1) put(row, h);
        if (j == m && jc >= 0) put(cr, h);
    }
}
extern "C" int LAUNCH(kda_prefill_scan)(const ScanArgs* a, int heads, hipStream_t st) {
    (void)hipGetLastError();
    const int seqs = KIND == 2 ? a->picks : a->p.seqs;
    if (!plan_ok(a->p, heads, KIND) || a->heads != heads || seqs < 1 || seqs > a->p.seqs) return -1;
    if (KIND == 2) for (int i = 0; i < seqs; ++i) if (a->pick[i] >= (uint32_t)a->p.seqs || a->p.span[a->pick[i]] >> 16 < 2) return -1;
    const int n = pitch(seqs * heads);                                                                             // the fewest V tiles that give one group per CU
    auto go = [&](auto kernel, int groups) { kernel<<<groups, 256, 0, st>>>(a->maps, a->hin, a->state, a->slot, a->has, a->stride, heads, a->ckpt, KIND == 2 ? a->p.seqs | seqs << 16 : seqs, a->p.bins, *a); };
    if (n <= 32) go(kda_prefill_scan<1, KIND>, n * 8);
    else if (n <= 64) go(kda_prefill_scan<2, KIND>, n * 4);
    else if (n <= 128) go(kda_prefill_scan<4, KIND>, n * 2);
    else go(kda_prefill_scan<8, KIND>, n);
    return (int)hipGetLastError();
}
#if KIND == 0
extern "C" int kda_prefill_scan_args_size() { return (int)sizeof(ScanArgs); }
#endif
