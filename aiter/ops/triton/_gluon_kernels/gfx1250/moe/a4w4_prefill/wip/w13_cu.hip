// W13 (GEMM 1, A4W4, SiTUv2, FP4 out) for gfx1250: ONE workgroup of 12 waves per compute unit shares every weight and x load.
// Job = up to 256 rows x 384 columns x all K. Wave = half of the rows (up to 8 groups of 16) x 64 columns = 256 accumulator VGPRs.
// Loads run in steps of 128 K through a ring of NB LDS buffers. One split barrier per step:
//   B(k) = "all my loads for step k+1 are in LDS, and I am done reading step k-1".
#include "tdm.h"
#include <stdio.h>
#include <stdlib.h>
#define CB() asm volatile("" ::: "memory")
DI void bsig()  { CB(); __builtin_amdgcn_s_barrier_signal(-1); CB(); }
DI void bwait() { CB(); __builtin_amdgcn_s_barrier_wait(-1); CB(); }

constexpr int KS = 28, NB = 6;
constexpr uint32_t W_B = 24 * 1024, X_P = 80, X_B = 256 * X_P, WS_B = 12 * 128, STEP_B = W_B + X_B + WS_B;   // 46,592
constexpr uint32_t XS_P = 56, XS_B = 256 * XS_P;                                                                // half of K, 14,336
constexpr uint32_t LDS_B = NB * STEP_B + 2 * XS_B;                                                             // 308,224

struct Args {
    const char *x, *xs, *w, *ws; const int* gi; const v4i* tiles; char *y, *ys; int n_tiles, M, n_wg, sx, sxs, pf, pfx; uint64_t* dbg;
};
// Loading side of a job: two tensor ops per wave and step, built once per job, only the addresses move.
// op 1 = x rows [16 w, 16 w + 16). op 2 = x rows [16 (w + 12), ..) for waves 0-3, weights for waves 4-6, weight scales for wave 7, off for 8-11.
struct Op { v4i g0; v8i g1; v4i g2, g3; uint32_t off, inc; };
struct LJ { Op o1, o2; };

DI v4i ld16(uint32_t a, int o) { return *(const AS3 v4i*)((const AS3 char*)(uintptr_t)a + o); }
DI int ld4(uint32_t a, int o) { return *(const AS3 int*)((const AS3 char*)(uintptr_t)a + o); }
DI v16f prod(v16i w, v8i x, v16f c, int ws, int xs) { return __builtin_amdgcn_wmma_scale_f32_32x16x128_f4(w, x, (short)0, c, 0, 0, ws, 0, 0, xs, false, false); }
template <int XM> DI int xl(int v) { return __builtin_amdgcn_update_dpp(v, v, 0x160 + XM, 0xf, 0xf, 1); }     // value of lane ^ XM
template <int XM> DI float xlf(float v) { return __int_as_float(xl<XM>(__float_as_int(v))); }

// Kernel arguments are read from argument memory where they are needed (one scalar load), so that they do not block scalar registers in the hot loop.
#define AS4 __attribute__((address_space(4)))
DI const AS4 Args* KA() { const AS4 void* p = (const AS4 void*)__builtin_amdgcn_kernarg_segment_ptr(); asm("" : "+s"(p)); return (const AS4 Args*)p; }
struct Ctx { int w, lane; };
// -DTIMES: cycle stamps of every wave, dbg[wg][job (32)][wave (12)][stamp (8)]
#ifdef TIMES
#define TS(i) do { const uint64_t tc = __builtin_readcyclecounter(); if (c.lane == 0) KA()->dbg[(((uint64_t)blockIdx.x * 32 + q.job) * 12 + c.w) * 8 + (i)] = tc; } while (0)
#else
#define TS(i) do {} while (0)
#endif

DI void inc(Op& o, uint64_t add) {                             // move the global address
    const uint64_t ga = ((uint64_t)(uint32_t)o.g0[3] << 32 | (uint32_t)o.g0[2]) + add; o.g0[2] = (int)(uint32_t)ga; o.g0[3] = (int)(uint32_t)(ga >> 32);
}
DI void go(const Op& o) { const v8i z8 = {0, 0, 0, 0, 0, 0, 0, 0}; __builtin_amdgcn_tensor_load_to_lds(o.g0, o.g1, o.g2, o.g3, z8, 0); }
DI v4i mk_g0(bool gather, uint64_t ga, bool on) { v4i r = {(int)((on ? 1u : 0u) | (gather ? 0x80000000u : 0u)), 0, (int)(uint32_t)ga, (int)(((uint32_t)(ga >> 32) & 0x01FFFFFFu) | (2u << 30))}; return r; }
DI v8i mk_g1(int pad, uint32_t rowb, uint32_t rows, uint32_t nrow, uint32_t stride) { v8i r = {pad, (int)(rowb << 16), (int)((rowb >> 16) | (nrow << 16)), (int)((nrow >> 16) | (rowb << 16)), (int)rows, (int)stride, 1 << 16, 0}; return r; }
template <int PART>
DI void build(const Ctx& c, LJ& j, int T, int chunk, int ra, int rb) {       // T < 0: no job
    const AS4 Args* a = KA(); const int w = c.w; const bool on = T >= 0; v4i tl = {0, 0, 0, 0}; if (on) tl = *(const AS4 v4i*)(a->tiles + T);
    const int r16 = (tl.z + 15) >> 4, M = a->M, sx = a->sx; const uint64_t e = (uint64_t)(uint32_t)tl.x, xp = (uint64_t)a->x;
    v4i la, la2, lb, lb2;
    #pragma unroll
    for (int q = 0; q < 4; ++q) { la[q] = __builtin_amdgcn_readlane(ra, q); la2[q] = __builtin_amdgcn_readlane(ra, q + 4); lb[q] = __builtin_amdgcn_readlane(rb, q); lb2[q] = __builtin_amdgcn_readlane(rb, q + 4); }
    j.o1.g0 = mk_g0(true, xp, on && !(PART & 16) && w < r16); j.o1.g1 = mk_g1(g1w0<3>(), 64, 16, M, sx); j.o1.g2 = la; j.o1.g3 = la2; j.o1.off = W_B + w * 16 * X_P;
    if (w < 4) { j.o2.g0 = mk_g0(true, xp, on && !(PART & 16) && w + 12 < r16); j.o2.g1 = j.o1.g1; j.o2.g2 = lb; j.o2.g3 = lb2; j.o2.off = W_B + (w + 12) * 16 * X_P; j.o2.inc = 64; }
    else {
        const v4i z = {0, 0, 0, 0}; j.o2.g2 = z; j.o2.g3 = z;
        if (w < 7) { j.o2.g0 = mk_g0(false, (uint64_t)a->w + e * 2752512ull + (uint64_t)((chunk * 24 + (w - 4) * 8) * 28672), on && !(PART & 32)); j.o2.g1 = mk_g1(0, 1024, 8, 8, 28672); j.o2.off = (w - 4) * 8192; j.o2.inc = 1024; }
        else { j.o2.g0 = mk_g0(false, (uint64_t)a->ws + e * 172032ull + (uint64_t)(chunk * 12 * 3584), on && !(PART & 32) && w == 7); j.o2.g1 = mk_g1(0, 128, 12, 12, 3584); j.o2.off = W_B + X_B; j.o2.inc = 128; }
    }
}
// scales of x for half of K: once at step 0 and once at step 14
template <int PART>
DI void issue_xs(const Ctx& c, const LJ& j, int h) {
    if (PART & 64) return;
    const AS4 Args* a = KA(); const uint32_t d = NB * STEP_B + h * XS_B; const v8i g1 = mk_g1(0, 56, 16, a->M, a->sxs), z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    v4i g0 = mk_g0(true, (uint64_t)a->xs + h * 56, true);
    if (j.o1.g0[0] & 1) { g0[1] = (int)(d + c.w * 16 * XS_P); __builtin_amdgcn_tensor_load_to_lds(g0, g1, j.o1.g2, j.o1.g3, z8, 0); }
    if (c.w < 4 && (j.o2.g0[0] & 1)) { g0[1] = (int)(d + (c.w + 12) * 16 * XS_P); __builtin_amdgcn_tensor_load_to_lds(g0, g1, j.o2.g2, j.o2.g3, z8, 0); }
}
// step k of the loading job into the ring buffer at byte offset lb. Always two ops per wave, switched off ones still count.
template <int PART>
DI void issue(const Ctx& c, LJ& j, int k, uint32_t lb) {
    if (__builtin_expect(k == 0 || k == 14, 0)) issue_xs<PART>(c, j, k == 14);
    j.o1.g0[1] = (int)(lb + j.o1.off); j.o2.g0[1] = (int)(lb + j.o2.off); go(j.o1); go(j.o2); inc(j.o1, 64); inc(j.o2, j.o2.inc);
}
// L2 prefetch of the weights of step k (24 KB = 192 lines, 16 lanes of each wave)
DI void pf_w(const Ctx& c, uint64_t wp, int k) {
    const uint64_t p = wp + (uint64_t)((c.w * 2 + (c.lane >> 3)) * 28672 + k * 1024 + (c.lane & 7) * 128);
    if (c.lane < 16) __builtin_amdgcn_global_prefetch((const void __attribute__((address_space(1)))*)p, 8);   // 8 = scope SE = into L2
}
// SiTUv2(4, 25) in FP32, same operation order as the Gluon kernel (exp2, rcp, no scaling of the divisions)
DI v2f v2(float a, float b) { v2f r = {a, b}; return r; }
DI v2f vexp2(v2f a) { return v2(__builtin_amdgcn_exp2f(a.x), __builtin_amdgcn_exp2f(a.y)); }
DI v2f vrcp(v2f a) { return v2(__builtin_amdgcn_rcpf(a.x), __builtin_amdgcn_rcpf(a.y)); }
DI v2f situ2(v2f g, v2f u) {
    const v2f sg = vrcp(vexp2(g * -1.4426950408889634f) + 1.0f);
    const v2f tg = vrcp(vexp2(g * (float)(-2.0 * 1.4426950408889634 / 4.0)) + 1.0f) * 2.0f + -1.0f;
    const v2f tu = vrcp(vexp2(u * (float)(-2.0 * 1.4426950408889634 / 25.0)) + 1.0f) * 2.0f + -1.0f;
    return tg * 100.0f * sg * tu;
}

// 16 rows x 64 columns -> 16 rows x 32 FP4 values + one scale per row
DI void epi_group(const Ctx& c, const v16f& a0, const v16f& a1, int row0, int rows, char* yp, char* ysp) {
    const int lane = c.lane; const bool odd = lane & 1; const int p = (lane & 15) >> 1;
    float o[4][4];                                               // [row slot v][16-column block b]
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const v16f& A = b < 2 ? a0 : a1; const int f = (b & 1) * 8;
        #pragma unroll
        for (int v = 0; v < 4; v += 2) {
            const v2f lo = v2(A[f + v], A[f + v + 1]), hi = v2(A[f + v + 4], A[f + v + 5]);
            const v2f own = v2(odd ? hi.x : lo.x, odd ? hi.y : lo.y), snd = v2(odd ? lo.x : hi.x, odd ? lo.y : hi.y);
            const v2f rcv = v2(xlf<1>(snd.x), xlf<1>(snd.y));
            const v2f g = v2(odd ? rcv.x : own.x, odd ? rcv.y : own.y), u = v2(odd ? own.x : rcv.x, odd ? own.y : rcv.y);
            const v2f r = situ2(g, u); o[v][b] = r.x; o[v + 1][b] = r.y;
        }
    }
    uint32_t d[4][4]; int e8[4];
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        float m = fmaxf(fmaxf(fabsf(o[v][0]), fabsf(o[v][1])), fmaxf(fabsf(o[v][2]), fabsf(o[v][3])));
        m = fmaxf(m, xlf<2>(m)); m = fmaxf(m, xlf<4>(m)); m = fmaxf(m, xlf<8>(m));
        const uint32_t r = __float_as_uint(fmaxf(m, 1e-10f) * (float)(1.0 / 6.0)); uint32_t e = r >> 23;
        e = (e != 0xff && (r & 0x7fffff) != 0) ? e + 1 : e; e8[v] = (int)e;
        v8f t = {o[v][0], o[v][1], o[v][2], o[v][3], 0.f, 0.f, 0.f, 0.f};
        const uint32_t q = (uint32_t)__builtin_amdgcn_cvt_scalef32_pk8_fp4_f32(t, __uint_as_float((e & 0xff) << 23));
        #pragma unroll
        for (int b = 0; b < 4; ++b) d[v][b] = ((q >> (4 * b)) & 15u) << (4 * p);
        #pragma unroll
        for (int b = 0; b < 4; ++b) { uint32_t t2 = d[v][b]; t2 |= (uint32_t)xl<2>((int)t2); t2 |= (uint32_t)xl<4>((int)t2); t2 |= (uint32_t)xl<8>((int)t2); d[v][b] = t2; }
    }
    // lanes p = 0..3 store one row each: rows 8*(lane>>4) + 4*odd + p
    const int row = row0 + 8 * (lane >> 4) + 4 * (int)odd + p;
    if (p < 4 && row < rows) {
        v4i out = {(int)d[0][0], (int)d[0][1], (int)d[0][2], (int)d[0][3]}; int es = e8[0];
        if (p == 1) { out = (v4i){(int)d[1][0], (int)d[1][1], (int)d[1][2], (int)d[1][3]}; es = e8[1]; }
        if (p == 2) { out = (v4i){(int)d[2][0], (int)d[2][1], (int)d[2][2], (int)d[2][3]}; es = e8[2]; }
        if (p == 3) { out = (v4i){(int)d[3][0], (int)d[3][1], (int)d[3][2], (int)d[3][3]}; es = e8[3]; }
        *(v4i*)(yp + (int64_t)row * 384) = out; *(uint8_t*)(ysp + (int64_t)row * 24) = (uint8_t)es;
    }
}

// PART: 1 no products, 2 no loads after the first ring fill, 4 no epilogue
struct St { int T, T2, chunk, na, nb, job; uint32_t lb, cb; };
#define NEXTB(v) v = (v) + STEP_B == NB * STEP_B ? 0 : (v) + STEP_B
template <int NRG, int PART, int PF>
DI void run_job(const Ctx& c, LJ& j, St& q) {
    constexpr int NG = NRG ? NRG : 1;
    v16f acc[NG][2];
    #pragma unroll
    for (int i = 0; i < NG; ++i) { acc[i][0] = (v16f)(0.0f); acc[i][1] = (v16f)(0.0f); }
    const int lane = c.lane, hf = c.w >= 6, cg = hf ? c.w - 6 : c.w;
    const int row0v = hf ? ((((KA()->tiles[q.T].z + 15) >> 4) + 1) >> 1) * 16 : 0;
    const uint32_t wl = cg * 4096 + lane * 16, wsl = W_B + X_B + cg * 256 + lane * 4;
    const uint32_t xl0 = W_B + (row0v + (lane & 15)) * X_P + (lane & 16), xsl = NB * STEP_B + (row0v + (lane & 15)) * XS_P;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < KS; ++k) {
        bwait();
        if (k >= 2) {
            if (__builtin_expect(k == KS - NB + 2, 0)) build<PART>(c, j, q.T2, q.chunk, q.na, q.nb);        // the loading side moves on to the next job
            const int s = k + NB - 2; issue<PART>(c, j, s < KS ? s : s - KS, q.lb); NEXTB(q.lb);
        }
        if (k == 0) TS(2);
        if (k == 14) TS(3);
        ll_wait_tensor(2 * (NB - 3));                             // my loads up to step k + 1 are in
        bsig();
        if constexpr (NRG > 0) {
            const uint32_t aw = q.cb + wl, aws = q.cb + wsl, ax = q.cb + xl0, axs = xsl + (k >= 14 ? XS_B - 56 : 0) + k * 4;
            if constexpr (!(PART & 1)) {
                const v16i w0 = __builtin_shufflevector(__builtin_shufflevector(ld16(aw, 0), ld16(aw, 512), 0, 1, 2, 3, 4, 5, 6, 7), __builtin_shufflevector(ld16(aw, 1024), ld16(aw, 1536), 0, 1, 2, 3, 4, 5, 6, 7), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                const v16i w1 = __builtin_shufflevector(__builtin_shufflevector(ld16(aw, 2048), ld16(aw, 2560), 0, 1, 2, 3, 4, 5, 6, 7), __builtin_shufflevector(ld16(aw, 3072), ld16(aw, 3584), 0, 1, 2, 3, 4, 5, 6, 7), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                const int s0 = ld4(aws, 0), s1 = ld4(aws, 128);
                v8i xa = __builtin_shufflevector(ld16(ax, 0), ld16(ax, 32), 0, 1, 2, 3, 4, 5, 6, 7); int xsa = ld4(axs, 0);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int i = 0; i < NRG; ++i) {
                    v8i xb = xa; int xsb = xsa;
                    if (i + 1 < NRG) { xb = __builtin_shufflevector(ld16(ax, (i + 1) * 16 * X_P), ld16(ax, (i + 1) * 16 * X_P + 32), 0, 1, 2, 3, 4, 5, 6, 7); xsb = ld4(axs, (i + 1) * 16 * XS_P); }
                    acc[i][0] = prod(w0, xa, acc[i][0], s0, xsa);
                    acc[i][1] = prod(w1, xa, acc[i][1], s1, xsa);
                    __builtin_amdgcn_sched_barrier(0);
                    xa = xb; xsa = xsb;
                }
            } else {                                              // keep one read per step so that the loop is not empty
                acc[0][0][0] += __int_as_float(ld4(aw, 0) ^ ld4(ax, 0) ^ ld4(aws, 0) ^ ld4(axs, 0));
            }
        }
        NEXTB(q.cb);
    }
    TS(4);
    bwait();                                                      // everyone is done with step 26
    issue<PART>(c, j, NB - 2, q.lb); NEXTB(q.lb);
    bsig();
    const AS4 Args* a = KA(); const v4i t = *(const AS4 v4i*)(a->tiles + q.T); const int rows = t.z, row0 = row0v;
    char* yp = a->y + (int64_t)t.y * 384 + q.chunk * 96 + cg * 16; char* ysp = a->ys + (int64_t)t.y * 24 + q.chunk * 6 + cg;
    constexpr int H = NRG / 2;
    if constexpr (NRG > 0 && !(PART & 4)) {
        #pragma unroll
        for (int i = 0; i < H; ++i) epi_group(c, acc[i][0], acc[i][1], row0 + 16 * i, rows, yp, ysp);
    }
    TS(5);
    bwait();                                                      // everyone is done with step 27
    issue<PART>(c, j, NB - 1, q.lb); NEXTB(q.lb);
    if constexpr (NRG > 0 && !(PART & 4)) {
        #pragma unroll
        for (int i = H; i < NRG; ++i) epi_group(c, acc[i][0], acc[i][1], row0 + 16 * i, rows, yp, ysp);
    }
    TS(6);
    if constexpr (NRG > 0 && (PART & 4)) {                        // keep the accumulators alive: one 4-byte store per lane
        float tt = 0;
        #pragma unroll
        for (int i = 0; i < NRG; ++i) {
            #pragma unroll
            for (int z = 0; z < 16; ++z) tt += acc[i][0][z] + acc[i][1][z]; }
        if (lane + row0 < rows) *(float*)(yp + (int64_t)(row0 + (lane & 15)) * 384) = tt;
    }
}

// 16-bit row list of rows [16 slot, 16 slot + 16) of a tile, two per lane in lanes 0..7; rows past the end point at M (zero filled)
DI int rows_of(const Ctx& c, int T, int slot) {
    const AS4 Args* a = KA(); const int M = a->M; if (T < 0) return M | (M << 16);
    const v4i tl = *(const AS4 v4i*)(a->tiles + T); const int i0 = slot * 16 + (c.lane & 7) * 2; int p = M, r = M; const int* gi = a->gi + tl.y;
    if (i0 < tl.z) p = gi[i0] >> 4;
    if (i0 + 1 < tl.z) r = gi[i0 + 1] >> 4;
    return p | (r << 16);
}
template <int PART, int PF>
__global__ __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(3, 3))) void k_w13_cu(Args a_) {
    __shared__ __align__(256) char lds[LDS_B];
    asm volatile("" : : "s"((uint32_t)(uintptr_t)(AS3 char*)lds));                       // the only LDS variable, so it starts at 0
    Ctx c; c.w = RFL(threadIdx.x >> 5); c.lane = threadIdx.x & 31;
    const int g = blockIdx.x, u = g >> 3, xcd = g & 7; St q; q.chunk = u & 3;             // four chunks of a tile on four units of one column
    q.T = (u >> 2) * 8 + xcd; if (q.T >= KA()->n_tiles) return;
    LJ j; build<PART>(c, j, q.T, q.chunk, rows_of(c, q.T, c.w), rows_of(c, q.T, c.w + 12));
    q.lb = 0; q.cb = 0; q.job = 0;
    #pragma unroll
    for (int s = 0; s < NB; ++s) issue<PART>(c, j, s, s * STEP_B);
    for (;;) {
        TS(0);
        ll_wait_tensor(2 * (NB - 1)); bsig();
        q.T2 = q.T + (KA()->n_wg >> 2); if (q.T2 >= KA()->n_tiles) q.T2 = -1;
        q.na = rows_of(c, q.T2, c.w); q.nb = rows_of(c, q.T2, c.w + 12);
        const int r16 = (KA()->tiles[q.T].z + 15) >> 4, lo = (r16 + 1) >> 1, nrg = c.w >= 6 ? r16 - lo : lo;
        TS(1);
        #define RJ(N) run_job<N, PART, PF>(c, j, q); break;
        switch (nrg) { case 0: RJ(0) case 1: RJ(1) case 2: RJ(2) case 3: RJ(3) case 4: RJ(4) case 5: RJ(5) case 6: RJ(6) case 7: RJ(7) default: RJ(8) }
        if (q.T2 < 0) break;
        q.T = q.T2; ++q.job;
    }
    ll_wait_tensor(0);
}

extern "C" void launch_w13_cu(int part, void* x, void* xs, void* w, void* ws, void* gi, void* tiles, void* y, void* ys, int n_tiles, int M, int n_wg, int sx, int sxs, int pf, int pfx, void* dbg, hipStream_t s) {
    Args a{(const char*)x, (const char*)xs, (const char*)w, (const char*)ws, (const int*)gi, (const v4i*)tiles, (char*)y, (char*)ys, n_tiles, M, n_wg, sx, sxs, pf, pfx, (uint64_t*)dbg};
    dim3 g(n_wg), b(384);
    #define C1(P, F) if (part == P && pf == F) { k_w13_cu<P, F><<<g, b, 0, s>>>(a); return; }
    C1(0, 0)
#ifndef ONLY0
    C1(1, 0) C1(4, 0) C1(5, 0) C1(69, 0) C1(85, 0) C1(101, 0) C1(53, 0) C1(117, 0) C1(116, 0)
#endif
    fprintf(stderr, "no such variant %d %d\n", part, pf); abort();
}
