# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Sparse MLA fp8 prefill for Mistral-Large-4 TP4 (SILOTIGER-1907): the non-ping-pong FlyDSL baseline (geometry G-C).

    out[t, h] = softmax_j(sm_scale * q[t, h] . K[idx[t, j]]) @ V[idx[t, j]]     over the j with idx[t, j] >= 0

q = [q_nope (512) | q_rope (64)] bf16, read through two strided pointers (the server passes q_nope as a head-major view
of the absorb BMM's output). KV rows are raw fp8 e4m3, 576 bytes: K is the whole row, V its first 512 bytes. idx is the
padded [T, topk] slot table with -1 for no key. out is bf16 [T, 16, 512], contiguous.

Kernel: one workgroup of 4 waves per token, 64-key tiles through a 2-slot LDS ring filled by async LDS DMA.
  - LDS tile image: the latent as [4 blocks of 128 dims][64 keys][128 B], then RoPE as [64 keys][64 B]; the 16-byte
    chunk of key k sits at chunk ^ ((k >> 1) & 7) (latent) or chunk ^ ((k >> 2) & 3) (RoPE), so the 16 lanes of a K
    read (16 keys, one chunk) and of a V^T read hit distinct banks. One DMA instruction copies 128 contiguous bytes of
    8 keys (or the 64 RoPE bytes of 16 keys); wave w copies its own keys 16w .. 16w + 15.
  - QK: wave w scores keys 16w .. 16w + 15 against all 16 heads: S^T = K q^T with 16x16x128 fp8 MFMAs (4 for the
    NoPE dims, 1 for RoPE with a zero upper half); lane (g, r) holds head r, keys 16w + 4g + i.
  - softmax: the exact running max (the tile max crosses the 4 waves through LDS), P = e4m3(p * 448), l from fp32 p.
  - PV: wave w owns dims 128w .. 128w + 127 and computes O^T = V^T P^T with 16x16x32 fp8 MFMAs; V^T comes out of the
    tile with ds_read_b64_tr_b8 (one read per 16 dims x 32 keys), P through LDS. Lane (g, r) holds head r again.
  - q is quantized in the prologue to e4m3 with one scale per (token, head) over all 576 dims; the scale folds into
    the score factor.
  - The trip count is 1 + the last tile holding a valid id, so -1 anywhere is correct and a -1 tail costs nothing.

The public entry point is aiter.ops.flydsl.sparse_mla_fp8_prefill_flydsl; this module holds the kernel builder.

Low-level calls kept on purpose (no typed fx form in FlyDSL 0.5.x for these):
  - rocdl.raw_ptr_buffer_load_async_lds: the async LDS DMA. The synchronous form (BufferCopyLDS / raw_ptr_buffer_load_lds)
    makes LLVM put an s_waitcnt vmcnt(0) before every LDS read of the ring (see gemm_a16w16_skinny_gfx950.py); the
    async form is waited explicitly with wait_asyncmark.
  - rocdl.cvt_pk_fp8_f32: packs four f32 into e4m3 bytes (q and P quantization).
  - fly mma_atom_call_ssa: MFMA on raw i32 operand fragments read straight out of LDS.
"""
import math
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly as fly_dialect
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

WAVE = 64
NWAVE = 4
H = 16
D_V = 512
D_ROPE = 64
ROW = D_V + D_ROPE  # 576 bytes per KV row
CHUNKS = ROW // 16  # 36 16-byte chunks
BN = 64  # keys per tile
TILE_BYTES = CHUNKS * BN * 16  # 36 KiB
BLK_BYTES = BN * 128  # one 128-dim block of the latent: 8 KiB
ROPE_OFF = 4 * BLK_BYTES  # the RoPE part of a slot
P_PITCH = 72  # bytes per head row of P in LDS (64 keys + 8 pad: conflict-free b32 writes and b64 reads)
E4M3_MAX = 448.0
LOG2E = 1.4426950408889634
LOG2_E4M3_MAX = math.log2(E4M3_MAX)
BIG = 1 << 24
OOB = -4096  # voffset 0xFFFFF000: past any pool the wrapper takes (< 4 GiB - 4 KiB)


def _rowmajor(*shape):
    return fx.make_ordered_layout(shape, tuple(reversed(range(len(shape)))))


def _mfma(mma, a, b, acc):
    out = fly_dialect.mma_atom_call_ssa([fx.Vector.make_type(4, fx.Float32)], mma, a, b, acc)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return fx.Vector(out)


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, x.ir_value()))


def _fmax(a, b):
    return (a > b).select(a, b)


def _pack_fp8(v0, v1, v2, v3):
    """Four f32 -> one i32 of e4m3 bytes (v0 in the low byte)."""
    lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, v0.ir_value(), v1.ir_value(), fx.Int32(0).ir_value(), False)
    return fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, v2.ir_value(), v3.ir_value(), lo, True))


@lru_cache(maxsize=8)
def build(topk):
    assert topk % BN == 0
    TOPK = int(topk)
    TILES_MAX = TOPK // BN
    IDX_PER_LANE = TOPK // WAVE  # = TILES_MAX: lane L holds idx[L + 64 j], j = its tile
    THREADS = NWAVE * WAVE

    @flyc.kernel(name=f"spmla_fp8_mistral_base_k{TOPK}", known_block_size=[THREADS, 1, 1])
    def spmla_kernel(
        qn_ptr: fx.Pointer, qr_ptr: fx.Pointer, kv_ptr: fx.Pointer, idx_ptr: fx.Pointer, out_ptr: fx.Pointer,
        sq_t: fx.Int32, sq_h: fx.Int32, sr_t: fx.Int32, sr_h: fx.Int32, si_t: fx.Int32, c0: fx.Float32,
        n_slots: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(WAVE)
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, (tid // fx.Int32(WAVE)).ir_value()))
        g = lane // fx.Int32(16)
        r = lane % fx.Int32(16)
        tok = fx.Int32(gpu.block_id("x"))

        neg_inf = fx.Float32(arith.constant(float("-inf"), type=T.f32))
        zero_f = fx.Float32(arith.constant(0.0, type=T.f32))
        one_f = fx.Float32(arith.constant(1.0, type=T.f32))

        # ---- global views
        qn_g = fx.make_view(fx.rocdl.make_buffer_ptr(qn_ptr), fx.make_layout((BIG, H, D_V // 8, 8), (sq_t, sq_h, 8, 1)))
        qr_g = fx.make_view(fx.rocdl.make_buffer_ptr(qr_ptr), fx.make_layout((BIG, H, D_ROPE // 8, 8), (sr_t, sr_h, 8, 1)))
        idx_g = fx.make_view(fx.rocdl.make_buffer_ptr(idx_ptr), fx.make_layout((BIG, TOPK), (si_t, 1)))
        out_g = fx.make_view(fx.rocdl.make_buffer_ptr(out_ptr), _rowmajor(BIG, H, D_V // 4, 4))
        # bounded by the pool: a masked key (id -1) reads past it, so its DMA writes zeros (never another row's NaN)
        kv_rsrc = fx.rocdl.get_buffer_rsrc(
            fx.rocdl.make_buffer_ptr(kv_ptr, num_records_bytes=fx.Int64(n_slots) * fx.Int64(ROW)))

        # ---- LDS: the 2-slot KV ring, P, and the cross-wave max / sum exchanges
        @fx.struct
        class Shared:
            kv: fx.Array[fx.Int32, 2 * TILE_BYTES // 4, 16]
            p: fx.Array[fx.Int32, H * P_PITCH // 4, 16]
            mx: fx.Array[fx.Float32, H * NWAVE, 16]
            ls: fx.Array[fx.Float32, H * NWAVE, 16]

        sh = fx.SharedAllocator().allocate(Shared).peek()

        def lds_at(arr, byte_off, n, dt):
            """n elements of dt at byte_off in LDS array arr (4-byte elements: byte_off % 4 == 0)."""
            if const_expr(dt in (fx.Int8, fx.Uint8)):
                it = fx.add_offset(fx.recast_iter(dt, arr.ptr), fx.make_int_tuple(byte_off))
            else:
                it = fx.add_offset(fx.recast_iter(dt, arr.ptr), fx.make_int_tuple(byte_off // fx.Int32(4)))
            return fx.Tensor(fx.make_view(it, fx.make_layout(n, 1)))

        def lds_llvm_ptr(arr, byte_off):
            return fx.to_llvm_ptr(fx.add_offset(fx.recast_iter(fx.Uint8, arr.ptr), fx.make_int_tuple(byte_off)))

        tr8 = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans(8, 64), fx.Int8)

        def read_tr8(byte_off):
            frag = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Int8)
            fx.copy(tr8, lds_at(sh.kv, byte_off, 8, fx.Int8), frag)
            return fx.Vector(frag.load()).bitcast(fx.Int32)

        mma_qk = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
        mma_pv = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FN))

        # ---- prologue 1: the index row. Lane L reads idx[tok, L + 64 j]: element j belongs to tile j.
        last = fx.Int32(-1)
        for j in range_constexpr(IDX_PER_LANE):
            s = fx.Int32(idx_g[tok, lane + fx.Int32(64 * j)])
            last = (s >= fx.Int32(0)).select(fx.Int32(j), last)
        for sh_ in (1, 2, 4, 8, 16, 32):
            last = _imax(last, last.shuffle_xor(sh_, WAVE))
        n_tiles = fx.Int32(fx.rocdl.readfirstlane(T.i32, (last + fx.Int32(1)).ir_value()))

        # The keys this lane copies in tile t: latent halves h = 0, 1: key 16w + 8h + L / 8; RoPE: key 16w + L / 4.
        key_h = [warp * fx.Int32(16) + fx.Int32(8 * h) + lane // fx.Int32(8) for h in range_constexpr(2)]
        key_r = warp * fx.Int32(16) + lane // fx.Int32(4)

        def load_slots(tt):
            tt = (tt < fx.Int32(TILES_MAX)).select(tt, fx.Int32(TILES_MAX - 1))
            kb = tt * fx.Int32(BN)
            return [fx.Int32(idx_g[tok, kb + k]) for k in key_h + [key_r]]

        # ---- prologue 2: q of head r, this lane's dims, quantized to e4m3 with a per-(token, head) scale
        qv = []  # [chunk s][half][2 x 8 bf16] for the NoPE dims, then the RoPE dims
        for s in range_constexpr(4):
            for half in range_constexpr(2):
                base = (128 * s + 64 * half) // 8
                for k in range_constexpr(2):
                    qv.append(fx.Vector(qn_g[tok, r, fx.Int32(base + 2 * 0) + g * fx.Int32(2) + fx.Int32(k), None].load()))
        for k in range_constexpr(2):
            qv.append(fx.Vector(qr_g[tok, r, g * fx.Int32(2) + fx.Int32(k), None].load()))
        qf = [[fx.Float32(v[e].to(fx.Float32)) for e in range_constexpr(8)] for v in qv]
        amax = zero_f
        for vec in qf:
            for x in vec:
                ax = (x < zero_f).select(-x, x)
                amax = _fmax(amax, ax)
        for sh_ in (16, 32):
            amax = _fmax(amax, amax.shuffle_xor(sh_, WAVE))
        amax = _fmax(amax, fx.Float32(1e-30))
        inv_s = fx.Float32(E4M3_MAX) / amax
        c = (amax / fx.Float32(E4M3_MAX)) * c0  # score factor of head r: q scale * sm_scale * log2(e)

        def q_words(vecs):
            out = []
            for vec in vecs:
                for e in range_constexpr(0, 8, 4):
                    out.append(_pack_fp8(vec[e] * inv_s, vec[e + 1] * inv_s, vec[e + 2] * inv_s, vec[e + 3] * inv_s))
            return out
        # B operand of chunk s: dims 128s + 16g .. +16 (low half), 128s + 64 + 16g .. +16 (high half)
        q_frag = [fx.Vector.from_elements(q_words(qf[4 * s: 4 * s + 4]), fx.Int32) for s in range_constexpr(4)]
        zero4 = [fx.Int32(0)] * 4
        q_rope_frag = fx.Vector.from_elements(q_words(qf[16:18]) + zero4, fx.Int32)

        # ---- the async LDS DMA of one tile: wave w copies its keys 16w .. 16w + 15 (8 latent + 1 RoPE instructions)
        # chunk of the lane: position L % 8 (latent) / L % 4 (RoPE) holds chunk position ^ swizzle(key)
        c_h = [(lane % fx.Int32(8)) ^ ((fx.Int32(4 * h) + lane // fx.Int32(16)) & fx.Int32(7)) for h in range_constexpr(2)]
        c_r = (lane % fx.Int32(4)) ^ ((lane // fx.Int32(16)) & fx.Int32(3))
        aux0 = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

        def dma_tile(slot_id, sl):
            sbase = slot_id * fx.Int32(TILE_BYTES)
            for h in range_constexpr(2):
                voff = (sl[h] >= fx.Int32(0)).select(sl[h] * fx.Int32(ROW), fx.Int32(OOB)) + c_h[h] * fx.Int32(16)
                for b in range_constexpr(4):
                    dst = sbase + fx.Int32(b * BLK_BYTES + 1024 * h) + warp * fx.Int32(2048)
                    # the instruction offset moves the LDS address too: the block offset goes in voffset
                    fx.rocdl.raw_ptr_buffer_load_async_lds(
                        kv_rsrc, lds_llvm_ptr(sh.kv, dst), fx.Int32(16).ir_value(),
                        (voff + fx.Int32(128 * b)).ir_value(), fx.Int32(0).ir_value(), fx.Int32(0).ir_value(),
                        aux=aux0)
            voff = (sl[2] >= fx.Int32(0)).select(sl[2] * fx.Int32(ROW), fx.Int32(OOB)) + c_r * fx.Int32(16) \
                + fx.Int32(D_V)
            dst = sbase + fx.Int32(ROPE_OFF) + warp * fx.Int32(1024)
            fx.rocdl.raw_ptr_buffer_load_async_lds(
                kv_rsrc, lds_llvm_ptr(sh.kv, dst), fx.Int32(16).ir_value(), voff.ir_value(),
                fx.Int32(0).ir_value(), fx.Int32(0).ir_value(), aux=aux0)
            fx.rocdl.asyncmark()

        # per-lane LDS read offsets (relative to the slot), all loop-invariant
        kq = warp * fx.Int32(16) + r  # the key of this lane's K rows
        fk = (r // fx.Int32(2)) & fx.Int32(7)
        k_lo = kq * fx.Int32(128) + (g ^ fk) * fx.Int32(16)
        k_hi = kq * fx.Int32(128) + ((g + fx.Int32(4)) ^ fk) * fx.Int32(16)
        k_rope = fx.Int32(ROPE_OFF) + kq * fx.Int32(64) + (g ^ ((r // fx.Int32(4)) & fx.Int32(3))) * fx.Int32(16)
        # V^T: lane (g, s) supplies key 8g + s / 2 (+ 32 ks), bytes 8 (s % 2) of chunk dt ^ fv
        sl16 = lane % fx.Int32(16)
        fv = (g * fx.Int32(4) + sl16 // fx.Int32(4)) & fx.Int32(7)
        v_base = warp * fx.Int32(BLK_BYTES) + (g * fx.Int32(8) + sl16 // fx.Int32(2)) * fx.Int32(128) \
            + (sl16 % fx.Int32(2)) * fx.Int32(8) + fv * fx.Int32(16)

        slots0 = load_slots(fx.Int32(0))
        slots1 = load_slots(fx.Int32(1))
        if n_tiles > fx.Int32(0):
            dma_tile(fx.Int32(0), slots0)

        def zero_acc():
            return fx.Vector.filled(4, 0.0, fx.Float32)

        acc0 = [zero_acc() for _ in range_constexpr(8)]
        init = [neg_inf, zero_f] + slots0 + slots1 + acc0
        for t, st in range(fx.Int32(0), n_tiles, fx.Int32(1), init=init):
            m_i = fx.Float32(st[0])
            l_i = fx.Float32(st[1])
            slot_t = [fx.Int32(v) for v in st[2:5]]
            slot_n = [fx.Int32(v) for v in st[5:8]]
            acc = [fx.Vector(a) for a in st[8:]]
            t = fx.Int32(t)
            cur = t % fx.Int32(2)
            cbase = cur * fx.Int32(TILE_BYTES)

            fx.rocdl.wait_asyncmark(0)
            gpu.barrier()  # B1: tile t is in LDS; every wave is past PV(t - 1), so slot 1 - cur is free
            if t + fx.Int32(1) < n_tiles:
                dma_tile(fx.Int32(1) - cur, slot_n)
            slot_n2 = load_slots(t + fx.Int32(2))

            # ---- QK: S^T[16w + 4g + i, r]
            s_acc = zero_acc()
            for s in range_constexpr(4):
                lo = fx.Vector(lds_at(sh.kv, cbase + k_lo + fx.Int32(s * BLK_BYTES), 4, fx.Int32).load())
                hi = fx.Vector(lds_at(sh.kv, cbase + k_hi + fx.Int32(s * BLK_BYTES), 4, fx.Int32).load())
                s_acc = _mfma(mma_qk, lo.shuffle(hi, list(range(8))), q_frag[s], s_acc)
            kr = fx.Vector(lds_at(sh.kv, cbase + k_rope, 4, fx.Int32).load())
            s_acc = _mfma(mma_qk, kr.shuffle(fx.Vector.from_elements(zero4, fx.Int32), list(range(8))), q_rope_frag, s_acc)

            # ---- softmax: mask, the tile max over the 4 waves, P = e4m3(p * 448)
            vmask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, (slot_t[2] >= fx.Int32(0)).ir_value()))
            kbit = warp * fx.Int32(16) + g * fx.Int32(4)
            xs = []
            for i in range_constexpr(4):
                bit = (vmask >> fx.Int64((g * fx.Int32(4) + fx.Int32(i)) * fx.Int32(4))) & fx.Int64(1)
                xs.append((bit != fx.Int64(0)).select(s_acc[i] * c, neg_inf))
            mw = _fmax(_fmax(xs[0], xs[1]), _fmax(xs[2], xs[3]))
            for sh_ in (16, 32):
                mw = _fmax(mw, mw.shuffle_xor(sh_, WAVE))
            lds_at(sh.mx, (r * fx.Int32(NWAVE) + warp) * fx.Int32(4), 1, fx.Float32).store(
                fx.Vector.from_elements([mw], fx.Float32))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()  # B2: the 4 waves' tile maxima are in LDS
            mv = fx.Vector(lds_at(sh.mx, r * fx.Int32(NWAVE * 4), 4, fx.Float32).load())
            m_t = _fmax(_fmax(mv[0], mv[1]), _fmax(mv[2], mv[3]))
            m_new = _fmax(m_i, m_t)
            live = m_new > neg_inf
            alpha = live.select(_exp2(m_i - m_new), one_f)
            m_sub = live.select(m_new - fx.Float32(LOG2_E4M3_MAX), zero_f)
            ps = [_exp2(x - m_sub) for x in xs]  # p * 448
            l_i = l_i * alpha + ((ps[0] + ps[1]) + (ps[2] + ps[3]))
            lds_at(sh.p, r * fx.Int32(P_PITCH) + kbit, 1, fx.Int32).store(
                fx.Vector.from_elements([_pack_fp8(ps[0], ps[1], ps[2], ps[3])], fx.Int32))
            acc = [fx.Vector.from_elements([a[i] * alpha for i in range_constexpr(4)], fx.Float32) for a in acc]
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()  # B3: P is in LDS

            # ---- PV: O^T[128w + 16dt + 4g + i, r] += V^T P^T over the tile's 64 keys
            for ks in range_constexpr(2):
                pf = fx.Vector(lds_at(sh.p, r * fx.Int32(P_PITCH) + fx.Int32(32 * ks) + g * fx.Int32(8), 2,
                                      fx.Int32).load())
                for dt in range_constexpr(8):
                    vf = read_tr8((cbase + v_base + fx.Int32(32 * ks * 128)) ^ fx.Int32(16 * dt))
                    acc[dt] = _mfma(mma_pv, vf, pf, acc[dt])

            results = yield [m_new, l_i] + slot_n + slot_n2 + acc

        l_i = fx.Float32(results[1])
        acc = [fx.Vector(a) for a in results[8:]]
        fx.rocdl.wait_asyncmark(0)
        for sh_ in (16, 32):
            l_i = l_i + l_i.shuffle_xor(sh_, WAVE)
        lds_at(sh.ls, (r * fx.Int32(NWAVE) + warp) * fx.Int32(4), 1, fx.Float32).store(
            fx.Vector.from_elements([l_i], fx.Float32))
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        lv = fx.Vector(lds_at(sh.ls, r * fx.Int32(NWAVE * 4), 4, fx.Float32).load())
        l_tot = (lv[0] + lv[1]) + (lv[2] + lv[3])
        inv = (l_tot > zero_f).select(one_f / l_tot, zero_f)
        for dt in range_constexpr(8):
            o = fx.Vector.from_elements([(acc[dt][i] * inv).to(fx.BFloat16) for i in range_constexpr(4)],
                                        fx.BFloat16)
            out_g[tok, r, warp * fx.Int32(32) + fx.Int32(4 * dt) + g, None].store(o)

    @flyc.jit
    def launch(qn_ptr: fx.Pointer, qr_ptr: fx.Pointer, kv_ptr: fx.Pointer, idx_ptr: fx.Pointer,
               out_ptr: fx.Pointer, sq_t: fx.Int32, sq_h: fx.Int32, sr_t: fx.Int32, sr_h: fx.Int32,
               si_t: fx.Int32, c0: fx.Float32, n_slots: fx.Int32, n_tok: fx.Int32, stream: fx.Stream):
        spmla_kernel(qn_ptr, qr_ptr, kv_ptr, idx_ptr, out_ptr, sq_t, sq_h, sr_t, sr_h, si_t, c0, n_slots).launch(
            grid=(fx.Int64(n_tok), 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 2}
    return launch


def _imax(a, b):
    return (a > b).select(a, b)
