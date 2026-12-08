# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Sparse MLA fp8 prefill for Mistral-Large-4 TP4 (SILOTIGER-1907): the 8-wave ping-pong (Stage 1, attlas skill
pingpong-restructure v2.4; work file ppwork/spmla_mistral/k7d.py). Output bitwise identical to base.py.

    out[t, h] = softmax_j(sm_scale * q[t, h] . K[idx[t, j]]) @ V[idx[t, j]]     over the j with idx[t, j] >= 0

Geometry G-A: one workgroup of 8 waves = 2 groups x 4 waves, group g runs token 2 * block + g (an odd T's last block
reruns the last token and does not store it). Per group, base.py's tile math: 64-key tiles in a 2-slot LDS ring
(LDS-DMA, wave w copies its keys 16w .. 16w + 15), QK by keys (16x16x128 fp8), PV by dims (16x16x32 fp8, V^T via
ds_read_b64_tr_b8), the exact running max, P = e4m3(p * 448), l from fp32 p, per-(token, head) q scale.
Ping-pong: M(t) = PV(t - 1) + QK(t) + the tile max -> LDS; V(t) = the tile max exchange, softmax, P -> LDS, the DMA of
tile t + 1. Group 1 runs one phase late (skew barrier, repaid by group 0 after the loop): one group's MFMAs overlap
the other's vector work, two WG barriers per tile. Both groups run the larger of their tokens' trip counts.
Schedule details that the balancing found (ppwork/spmla_mistral/LOG.md B1-B52):
  - the issuing wave waits for its own tile-(t + 1) DMA in M(t + 1) between PV(t) and QK(t + 1) (QK reads only the
    wave's own keys; the other waves read them in PV after a barrier): the DMA lead is V + PV, not V alone;
  - slot ids go through a per-group 4-tile id ring in LDS (LDS-DMA'd 4 tiles ahead, read with ds_read): no register
    load or phi copy waits behind a tile DMA (vmcnt is in order); ids past n_run read as -1 so no DMA is under a
    runtime branch;
  - V's head: the mx read first, then the DMA (the DMA's LDS write would otherwise keep the read behind it); the ids
    of tile t + 1 are read in M(t);
  - the key mask of tile t + 1 is built in V(t) as an additive 0 / -inf per score, right after the DMA issue under
    the mx read's latency; V's DMA offsets are computed at M's tail under the mx write's latency;
  - max trees: v_max_f32 / v_max3_f32; the two cross-lane steps are permlane16/32_swap of x with itself + one maximum of the two results;
    V's combine of the LDS maxima uses maximumf (v_maximum3_f32).
  - FlyDSL >= 0.5.5 marks kernels with >= 2 waves/EU "amdgpu-agpr-alloc"="0" unless the kernel sets the key; this
    kernel sets it to 128 (llvm.passthrough at launch) so the MFMA accumulators stay in AGPRs as under 0.5.0 (worth
    ~4 % on 0.5.5; the same ISA on 0.5.0 and on 0.5.5 as leaving LLVM's default).
Entry points: sparse_mla_fp8_prefill_flydsl(q_nope, q_rope, kv, indices, sm_scale, out=None) and compile_all().
Debug switches (default off): POISON (LDS NaN fill), BARRIER_COUNT (barrier_ledger()).

The public entry point is aiter.ops.flydsl.sparse_mla_fp8_prefill_flydsl; this module holds the kernel builder.
Low-level calls kept on purpose (no typed fx form in FlyDSL 0.5.x for these): rocdl.raw_ptr_buffer_load_async_lds
(the async LDS DMA: the synchronous form makes LLVM put an s_waitcnt vmcnt(0) before every LDS read of the ring),
rocdl.cvt_pk_fp8_f32 (e4m3 packing of q and P), the permlane swaps of the cross-lane max, and fly mma_atom_call_ssa
(MFMAs on raw i32 fragments read out of LDS).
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
NWAVE = 4  # waves per group
NGRP = 2  # groups per WG: group g runs token 2 * block + g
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
POISON = False  # debug: LDS filled with NaN bytes (0xFF) at kernel start
BARRIER_COUNT = False  # debug: every wave counts its s_barrier into a buffer (barrier_ledger())
SLP_OFF = True  # S0 lever: no packed fp32 (v_pk_*_f32) beside MFMAs
OOB = -4096  # voffset 0xFFFFF000: past any pool the wrapper takes (< 4 GiB - 4 KiB)


# FlyDSL >= 0.5.5 sets "amdgpu-agpr-alloc"="0" on kernels with >= 2 waves per EU unless the kernel sets the key:
# keep AGPRs for the MFMA accumulators (FlyDSL 0.5.0's default), so they stay out of the VGPRs the other group's
# V-phase 128U uses (worth ~4 percent on 0.5.5).
AGPR_ALLOC = "128"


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
    """v_max_f32 (one VALU, no vcc hazard) instead of compare + select: same result on the finite / -inf values
    the max sees here (masked scores are -inf, never NaN)."""
    return fx.Float32(arith.maxnumf(a, b))


def _xmax(x, rows32):
    """max(x, x of lane ^ 16) (rows32 False) or of lane ^ 32 (True): one permlane swap and one max3 (the swap of x with
    itself leaves the partner's value in one result and the lane's own in the other)."""
    from flydsl._mlir.dialects import llvm
    xi = x.ir_value()
    xi = fx.Float32(x).bitcast(fx.Int32).ir_value() if hasattr(fx.Float32(x), "bitcast") else xi
    st = ir.Type.parse("!llvm.struct<(i32, i32)>")
    f = fx.rocdl.permlane32_swap if rows32 else fx.rocdl.permlane16_swap
    r = f(st, xi, xi, False, False)
    a = fx.Int32(llvm.extractvalue(T.i32, r, [0])).bitcast(fx.Float32)
    b = fx.Int32(llvm.extractvalue(T.i32, r, [1])).bitcast(fx.Float32)
    return fx.Float32(arith.maximumf(a, b))  # one of a, b is the lane's own x, the other its partner's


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
    THREADS = NGRP * NWAVE * WAVE
    GSLOTS = 2 * TILE_BYTES  # one group's ring

    @flyc.kernel(name=f"spmla_fp8_mistral_pp7d_k{TOPK}", known_block_size=[THREADS, 1, 1])
    def spmla_kernel(
        qn_ptr: fx.Pointer, qr_ptr: fx.Pointer, kv_ptr: fx.Pointer, idx_ptr: fx.Pointer, out_ptr: fx.Pointer,
        sq_t: fx.Int32, sq_h: fx.Int32, sr_t: fx.Int32, sr_h: fx.Int32, si_t: fx.Int32, c0: fx.Float32,
        n_slots: fx.Int32, n_tok: fx.Int32, dbg_ptr: fx.Pointer,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(WAVE)
        wid = fx.Int32(fx.rocdl.readfirstlane(T.i32, (tid // fx.Int32(WAVE)).ir_value()))
        warp = wid % fx.Int32(NWAVE)  # wave in its group
        grp = wid // fx.Int32(NWAVE)
        g = lane // fx.Int32(16)
        r = lane % fx.Int32(16)
        tok_raw = fx.Int32(gpu.block_id("x")) * fx.Int32(NGRP) + grp
        tok_ok = tok_raw < n_tok
        tok = tok_ok.select(tok_raw, n_tok - fx.Int32(1))  # an odd T's missing token reruns the last one, unstored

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
            kv: fx.Array[fx.Int32, NGRP * GSLOTS // 4, 16]
            p: fx.Array[fx.Int32, NGRP * H * P_PITCH // 4, 16]
            mx: fx.Array[fx.Float32, NGRP * H * 12, 16]
            ls: fx.Array[fx.Float32, NGRP * H * NWAVE, 16]
            nt: fx.Array[fx.Int32, 8, 16]
            ix: fx.Array[fx.Int32, NGRP * 4 * BN, 16]  # per group a 4-tile ring of slot ids (LDS-DMA'd)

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

        if const_expr(POISON):
            nanv = fx.Vector.from_elements([fx.Int32(-1)] * 4, fx.Int32)
            for arr, n in ((sh.kv, NGRP * GSLOTS // 4), (sh.p, NGRP * H * P_PITCH // 4), (sh.mx, NGRP * H * 12),
                           (sh.ls, NGRP * H * NWAVE), (sh.ix, NGRP * 4 * BN)):
                for j in range_constexpr((n // 4 + THREADS - 1) // THREADS):
                    e = (fx.Int32(j * THREADS) + tid) * fx.Int32(4)
                    if e < fx.Int32(n):
                        lds_at(arr, e * fx.Int32(4), 4, fx.Int32).store(nanv)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
        kvg = grp * fx.Int32(GSLOTS)  # this group's ring
        pg = grp * fx.Int32(H * P_PITCH)
        xg = grp * fx.Int32(H * NWAVE * 4)  # ls byte base
        xmg = grp * fx.Int32(H * 12 * 4)  # mx byte base: per head 2 x 4 maxima (g pair, wave) + 4 pad

        if const_expr(BARRIER_COUNT):
            dbg_g = fx.make_view(fx.rocdl.make_buffer_ptr(dbg_ptr), _rowmajor(BIG, NGRP * NWAVE))
        nbar = [fx.Int32(0)]

        def barrier():
            gpu.barrier()
            if const_expr(BARRIER_COUNT):
                nbar[0] = nbar[0] + fx.Int32(1)

        tr8 = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans(8, 64), fx.Int8)

        def read_tr8(byte_off):
            frag = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Int8)
            fx.copy(tr8, lds_at(sh.kv, byte_off, 8, fx.Int8), frag)
            return fx.Vector(frag.load()).bitcast(fx.Int32)

        mma_qk = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
        mma_pv = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FN))

        aux0 = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        idx_rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(idx_ptr))

        def dma_idx(tt):
            """The 64 slot ids of tile tt -> this group's id ring slot tt % 4 (every wave of the group copies the same
            256 bytes: identical writes, no branch around a DMA)."""
            tc = (tt < fx.Int32(TILES_MAX)).select(tt, fx.Int32(TILES_MAX - 1))
            voff = (tok * si_t + tc * fx.Int32(BN) + lane) * fx.Int32(4)
            dst = (grp * fx.Int32(4) + tt % fx.Int32(4)) * fx.Int32(BN * 4)
            fx.rocdl.raw_ptr_buffer_load_async_lds(
                idx_rsrc, lds_llvm_ptr(sh.ix, dst), fx.Int32(4).ir_value(), voff.ir_value(),
                fx.Int32(0).ir_value(), fx.Int32(0).ir_value(), aux=aux0)

        # the id ring of tiles 0..3 and q, issued first: their latency overlaps the index row's
        for j in range_constexpr(4):
            dma_idx(fx.Int32(j))
        # q of the token -> LDS (ring slot 1 of the group, free until tile 1's DMA in V(0)), one quarter per wave:
        # NoPE head c at QB + 1040 c (1 KiB per instruction), RoPE heads 8k .. 8k + 7 at QB + QR + 1 KiB k
        QP = 1040
        QR = 16 * QP
        qb = kvg + fx.Int32(TILE_BYTES)
        qn_rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(qn_ptr))
        qr_rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(qr_ptr))
        for jq in range_constexpr(4):
            hq = warp + fx.Int32(4 * jq)
            fx.rocdl.raw_ptr_buffer_load_async_lds(
                qn_rsrc, lds_llvm_ptr(sh.kv, qb + hq * fx.Int32(QP)), fx.Int32(16).ir_value(),
                ((tok * sq_t + hq * sq_h) * fx.Int32(2) + lane * fx.Int32(16)).ir_value(),
                fx.Int32(0).ir_value(), fx.Int32(0).ir_value(), aux=aux0)
        kq_ = warp % fx.Int32(2)  # waves 2, 3 repeat waves 0, 1's RoPE copies (identical bytes)
        fx.rocdl.raw_ptr_buffer_load_async_lds(
            qr_rsrc, lds_llvm_ptr(sh.kv, qb + fx.Int32(QR) + kq_ * fx.Int32(1024)), fx.Int32(16).ir_value(),
            ((tok * sr_t + (kq_ * fx.Int32(8) + lane // fx.Int32(8)) * sr_h) * fx.Int32(2)
             + (lane % fx.Int32(8)) * fx.Int32(16)).ir_value(),
            fx.Int32(0).ir_value(), fx.Int32(0).ir_value(), aux=aux0)
        fx.rocdl.asyncmark()
        # ---- prologue 1: the index row. Lane L reads idx[tok, L + 64 j]: element j belongs to tile j.
        # wave w of a group scans tiles PER * w .. PER * w + PER - 1 of its token's row; every wave publishes its partial
        last = fx.Int32(-1)
        PER = (IDX_PER_LANE + NWAVE - 1) // NWAVE
        for jj in range_constexpr(PER):
            jd = warp * fx.Int32(PER) + fx.Int32(jj)
            if const_expr(IDX_PER_LANE % NWAVE != 0):
                jok = jd < fx.Int32(IDX_PER_LANE)
                jd = jok.select(jd, fx.Int32(IDX_PER_LANE - 1))
                s = fx.Int32(idx_g[tok, lane + jd * fx.Int32(64)])
                last = (jok & (s >= fx.Int32(0))).select(jd, last)
            else:
                s = fx.Int32(idx_g[tok, lane + jd * fx.Int32(64)])
                last = (s >= fx.Int32(0)).select(jd, last)
        for sh_ in (1, 2, 4, 8, 16, 32):
            last = _imax(last, last.shuffle_xor(sh_, WAVE))
        # the two groups run the same trip count: the larger of their tokens' (WG-uniform barriers)
        if lane == fx.Int32(0):
            lds_at(sh.nt, wid * fx.Int32(4), 1, fx.Int32).store(fx.Vector.from_elements([last], fx.Int32))
        fx.rocdl.wait_asyncmark(0)  # this wave's id rows and q quarter, published by the barrier
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        barrier()
        qv = []  # [chunk s][half][2 x 8 bf16] for the NoPE dims, then the RoPE dims
        for s in range_constexpr(4):
            for half in range_constexpr(2):
                base = (128 * s + 64 * half) // 8
                for k in range_constexpr(2):
                    qv.append(fx.Vector(lds_at(sh.kv, qb + r * fx.Int32(QP) + (fx.Int32(base + k) + g * fx.Int32(2))
                                               * fx.Int32(16), 4, fx.Int32).load()).bitcast(fx.BFloat16))
        for k in range_constexpr(2):
            qv.append(fx.Vector(lds_at(sh.kv, qb + fx.Int32(QR) + r * fx.Int32(128) + (g * fx.Int32(2) + fx.Int32(k))
                                       * fx.Int32(16), 4, fx.Int32).load()).bitcast(fx.BFloat16))
        nta = fx.Vector(lds_at(sh.nt, fx.Int32(0), 4, fx.Int32).load())
        ntb = fx.Vector(lds_at(sh.nt, fx.Int32(16), 4, fx.Int32).load())
        ntm = _imax(_imax(_imax(nta[0], nta[1]), _imax(nta[2], nta[3])), _imax(_imax(ntb[0], ntb[1]), _imax(ntb[2], ntb[3])))
        n_tiles = fx.Int32(fx.rocdl.readfirstlane(T.i32, (ntm + fx.Int32(1)).ir_value()))

        # The keys this lane copies in tile t: latent halves h = 0, 1: key 16w + 8h + L / 8; RoPE: key 16w + L / 4.
        key_h = [warp * fx.Int32(16) + fx.Int32(8 * h) + lane // fx.Int32(8) for h in range_constexpr(2)]
        key_r = warp * fx.Int32(16) + lane // fx.Int32(4)

        def read_slots(tt):
            """This lane's 3 ids of tile tt (latent halves, RoPE) from the id ring; -1 past n_run."""
            ok = tt < n_run
            b = (grp * fx.Int32(4) + tt % fx.Int32(4)) * fx.Int32(BN * 4)
            out = []
            for k in key_h + [key_r]:
                v = fx.Vector(lds_at(sh.ix, b + k * fx.Int32(4), 1, fx.Int32).load())
                out.append(ok.select(fx.Int32(v[0]), fx.Int32(-1)))
            return out

        def load_slots(tt):
            """Slot ids of tile tt; -1 for tiles past n_run, so the DMA of such a tile goes out of bounds (no memory
            traffic) and needs no branch: a DMA under a runtime branch makes the compiler drain vmcnt(0) after it."""
            ok = tt < n_run
            tt = (tt < fx.Int32(TILES_MAX)).select(tt, fx.Int32(TILES_MAX - 1))
            kb = tt * fx.Int32(BN)
            return [ok.select(fx.Int32(idx_g[tok, kb + k]), fx.Int32(-1)) for k in key_h + [key_r]]

        # ---- prologue 2: q of head r, this lane's dims, quantized to e4m3 with a per-(token, head) scale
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

        def tile_voffs(sl):
            return [(sl[h] >= fx.Int32(0)).select(sl[h] * fx.Int32(ROW), fx.Int32(OOB)) + c_h[h] * fx.Int32(16)
                    for h in range_constexpr(2)] + [
                (sl[2] >= fx.Int32(0)).select(sl[2] * fx.Int32(ROW), fx.Int32(OOB)) + c_r * fx.Int32(16) + fx.Int32(D_V)]

        def dma_tile(slot_id, sl, vo=None):
            dma_tile_at(kvg + slot_id * fx.Int32(TILE_BYTES), sl, vo)

        def dma_tile_at(sbase, sl, vo=None):
            if const_expr(vo is None):
                vo = tile_voffs(sl)
            for h in range_constexpr(2):
                voff = vo[h]
                for b in range_constexpr(4):
                    dst = sbase + fx.Int32(b * BLK_BYTES + 1024 * h) + warp * fx.Int32(2048)
                    # the instruction offset moves the LDS address too: the block offset goes in voffset
                    fx.rocdl.raw_ptr_buffer_load_async_lds(
                        kv_rsrc, lds_llvm_ptr(sh.kv, dst), fx.Int32(16).ir_value(),
                        (voff + fx.Int32(128 * b)).ir_value(), fx.Int32(0).ir_value(), fx.Int32(0).ir_value(),
                        aux=aux0)
            voff = vo[2]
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

        def phase_barrier(count=True):
            fx.rocdl.sched_barrier(0)
            if const_expr(count):
                barrier()
            else:
                gpu.barrier()  # inside a group branch: counted by the caller
            fx.rocdl.sched_barrier(0)

        def zero_acc():
            return fx.Vector.filled(4, 0.0, fx.Float32)

        def mask_add(rope_id):
            """Per element i of this lane's scores: 0 for a valid key, -inf for a masked one (built in V, used in M)."""
            vmask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, (rope_id >= fx.Int32(0)).ir_value()))
            out = []
            for i in range_constexpr(4):
                bit = (vmask >> fx.Int64((g * fx.Int32(4) + fx.Int32(i)) * fx.Int32(4))) & fx.Int64(1)
                out.append((bit != fx.Int64(0)).select(zero_f, neg_inf))
            return out

        def qk_publish(cbase, slot_t, madd=None, mid=None):
            """M part: S^T = K q^T of the tile in slot cbase, mask, this wave's tile max -> LDS. Returns xs."""
            s_acc = zero_acc()
            for s in range_constexpr(4):
                lo = fx.Vector(lds_at(sh.kv, cbase + k_lo + fx.Int32(s * BLK_BYTES), 4, fx.Int32).load())
                hi = fx.Vector(lds_at(sh.kv, cbase + k_hi + fx.Int32(s * BLK_BYTES), 4, fx.Int32).load())
                s_acc = _mfma(mma_qk, lo.shuffle(hi, list(range(8))), q_frag[s], s_acc)
            kr = fx.Vector(lds_at(sh.kv, cbase + k_rope, 4, fx.Int32).load())
            s_acc = _mfma(mma_qk, kr.shuffle(fx.Vector.from_elements(zero4, fx.Int32), list(range(8))), q_rope_frag,
                          s_acc)
            if const_expr(mid is not None):
                mid()  # independent work in the MFMA-to-VALU hazard window
            if const_expr(madd is None):
                vmask = fx.Int64(fx.rocdl.ballot(fx.Int64.ir_type, (slot_t[2] >= fx.Int32(0)).ir_value()))
            xs = []
            for i in range_constexpr(4):
                if const_expr(madd is not None):
                    xs.append(s_acc[i] * c + madd[i])  # x + 0 == x (up to the sign of a zero), x + -inf == -inf
                else:
                    bit = (vmask >> fx.Int64((g * fx.Int32(4) + fx.Int32(i)) * fx.Int32(4))) & fx.Int64(1)
                    xs.append((bit != fx.Int64(0)).select(s_acc[i] * c, neg_inf))
            mw = _fmax(_fmax(xs[0], xs[1]), _fmax(xs[2], xs[3]))
            mw = _xmax(mw, False)  # max over the lane pair g, g ^ 1; V takes the other pair's
            lds_at(sh.mx, xmg + (r * fx.Int32(12) + (g // fx.Int32(2)) * fx.Int32(4) + warp) * fx.Int32(4), 1,
                   fx.Float32).store(fx.Vector.from_elements([mw], fx.Float32))
            return xs

        def read_mx():
            return [fx.Vector(lds_at(sh.mx, xmg + (r * fx.Int32(12) + fx.Int32(4 * j)) * fx.Int32(4), 4,
                                     fx.Float32).load()) for j in range_constexpr(2)]

        def softmax(xs, m_i, l_i, acc, mv=None):
            """V part: the tile max over the group's 4 waves, P = e4m3(p * 448) -> LDS, l, acc *= alpha."""
            kbit = warp * fx.Int32(16) + g * fx.Int32(4)
            if const_expr(mv is None):
                mv = read_mx()
            # maxima read from LDS: maximumf (NaN-propagating) needs no canonicalisation of its inputs (none is NaN)
            mx_ = lambda a_, b_: fx.Float32(arith.maximumf(a_, b_))  # noqa: E731
            mw2 = [mx_(mx_(v[0], v[1]), mx_(v[2], v[3])) for v in mv]
            m_t = mx_(mw2[0], mw2[1])
            m_new = mx_(m_i, m_t)
            live = m_new > neg_inf
            alpha = live.select(_exp2(m_i - m_new), one_f)
            m_sub = live.select(m_new - fx.Float32(LOG2_E4M3_MAX), zero_f)
            ps = [_exp2(x - m_sub) for x in xs]  # p * 448
            l_i = l_i * alpha + ((ps[0] + ps[1]) + (ps[2] + ps[3]))
            lds_at(sh.p, pg + r * fx.Int32(P_PITCH) + kbit, 1, fx.Int32).store(
                fx.Vector.from_elements([_pack_fp8(ps[0], ps[1], ps[2], ps[3])], fx.Int32))
            acc = [fx.Vector.from_elements([a[i] * alpha for i in range_constexpr(4)], fx.Float32) for a in acc]
            return m_new, l_i, acc

        def pv(cbase, acc):
            """M part: O^T[128w + 16dt + 4g + i, r] += V^T P^T over the tile's 64 keys."""
            acc = list(acc)
            for ks in range_constexpr(2):
                pf = fx.Vector(lds_at(sh.p, pg + r * fx.Int32(P_PITCH) + fx.Int32(32 * ks) + g * fx.Int32(8), 2,
                                      fx.Int32).load())
                for dt in range_constexpr(8):
                    vf = read_tr8((cbase + v_base + fx.Int32(32 * ks * 128)) ^ fx.Int32(16 * dt))
                    acc[dt] = _mfma(mma_pv, vf, pf, acc[dt])
            return acc

        # ---- the ping-pong. Per group: M(t) = PV(t - 1) + QK(t) + tile max -> LDS; V(t) = softmax(t) + P -> LDS
        # + DMA(t + 1). Group 1 runs one phase late (skew barrier, repaid by group 0 after the loop), so one group's
        # MFMAs overlap the other's vector work. Every barrier is WG-wide (8 waves).
        # Ownership (per group; the groups share no LDS byte in the loop):
        #   (k2d: the issuing wave waits for its tile-(t + 1) DMA in M(t + 1) between PV(t) and QK(t + 1); QK reads only its
        #    own keys; the other waves read them in PV(t + 1), after the barrier closing M(t + 1).)
        #   ring slot s of group G: written by G's DMA (issued in V(t) after the barrier that closed M(t), where G's
        #     last reader PV(t - 1) of that slot retired by lgkmcnt(0)); retired by G's wait_asyncmark(0) at the end of
        #     V(t); read by G's QK(t + 1) in M(t + 1) and PV(t + 1) in M(t + 2).
        #   mx of G: written in M(t) (lgkmcnt(0) before the closing barrier), read in V(t); next write in M(t + 1).
        #   p of G: written in V(t) (lgkmcnt(0)), read by PV(t) in M(t + 1); next write in V(t + 1).
        #   ls of G: written after the loop, barrier, read.
        # Barrier ledger per wave: poison 1 (debug) + nt 1 + [g1 skew 1] + start 1 + M(0) 1 + V(0) 1 + 2 (n - 1)
        #   + last PV 1 + [g0 repay 1] + ls 1 = 2n + 5 for both groups.
        n_run = _imax(n_tiles, fx.Int32(1))  # >= 1 tile: an all-masked row runs one masked tile (out = 0)
        # ids through LDS: tile T's ids are LDS-DMA'd in V(T - 4) (prologue: tiles 0..3) and retired with that V's
        # tile DMA (the wait in M(T - 3)); read with ds_read (lgkmcnt): no register load, no phi copy, behind a DMA.
        slots0 = read_slots(fx.Int32(0))
        slots1 = read_slots(fx.Int32(1))
        dma_tile(fx.Int32(0), slots0)
        fx.rocdl.wait_asyncmark(0)  # tile 0 (own copies) before the first barrier either group takes
        is_g1 = grp == fx.Int32(1)
        if is_g1:
            phase_barrier(False)  # skew
        if const_expr(BARRIER_COUNT):
            nbar[0] = nbar[0] + is_g1.select(fx.Int32(1), fx.Int32(0))
        phase_barrier()  # tile 0 is in LDS
        # M(0), peeled: no PV
        fx.rocdl.s_setprio(1)
        xs = qk_publish(fx.Int32(kvg), slots0)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.rocdl.s_setprio(0)
        phase_barrier()
        # V(0): tile 1 is already in flight; ids of tile 4
        mv0 = read_mx()
        fx.rocdl.sched_barrier(0)
        dma_tile(fx.Int32(1), slots1)  # slot 1 held q until the barriers above
        dma_idx(fx.Int32(4))
        fx.rocdl.asyncmark()
        fx.rocdl.sched_barrier(0)
        acc0 = [zero_acc() for _ in range_constexpr(8)]
        m0, l0, acc0 = softmax(xs, neg_inf, zero_f, acc0, mv0)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.rocdl.s_setprio(1)
        phase_barrier()

        # tile 1's key mask from the prologue's read of its ids: the id ring slot 1 must not be read after this
        # barrier, since M(1) DMAs tile 5's ids into the same slot ((1 + 4) % 4) with no barrier in between (an LDS
        # WAR rocjitsu reported; forcing the order on hardware corrupted rows of 65-320 valid keys)
        madd1 = mask_add(slots1[2])
        init = [m0, l0] + acc0 + madd1 + [kvg + fx.Int32(TILE_BYTES)] + ([nbar[0]] if const_expr(BARRIER_COUNT) else [])
        for t, st in range(fx.Int32(1), n_run, fx.Int32(1), init=init):
            m_i = fx.Float32(st[0])
            l_i = fx.Float32(st[1])
            acc = [fx.Vector(a) for a in st[2:10]]
            madd = [fx.Float32(v) for v in st[10:14]]
            cbase = fx.Int32(st[14])  # slot of tile t (t % 2), carried: no SALU chain at M's head
            if const_expr(BARRIER_COUNT):
                nbar[0] = fx.Int32(st[15])
            t = fx.Int32(t)
            pbase = (kvg + kvg + fx.Int32(TILE_BYTES)) - cbase  # the other slot of this group's ring
            # ---- M(t) (priority 1 since before the barrier that opened it)
            slot_n = read_slots(t + fx.Int32(1))  # for V's DMA: read here, so V's head has no id round trip
            acc = pv(pbase, acc)
            # tile t: QK reads only the keys this wave copied itself (16w .. 16w + 15), so its own DMA wait is enough
            # here; the other waves read them in PV(t) in M(t + 1), after the barrier that closes this M
            fx.rocdl.sched_barrier(0)
            fx.rocdl.wait_asyncmark(0)
            fx.rocdl.sched_barrier(0)
            # ids of tile t + 4 -> ring slot t % 4 (last read in M(t - 1); tile 1's in the prologue): issued here, in the QK result's hazard
            # window, instead of in V's DMA burst; V's asyncmark marks it with the tile DMA
            xs = qk_publish(cbase, None, madd, mid=lambda: dma_idx(t + fx.Int32(4)))
            vo_n = tile_voffs(slot_n)  # V's DMA offsets, under the mx write's latency
            fx.rocdl.sched_barrier(0)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.s_setprio(0)
            phase_barrier()
            # ---- V(t): DMA of tile t + 1 (its slot's last reader, PV(t - 1), retired before the barrier) + ids t + 4
            mv = read_mx()  # first: the DMA writes LDS, so the compiler keeps this read ahead of it only in source order
            fx.rocdl.sched_barrier(0)
            dma_tile_at(pbase, slot_n, vo_n)
            fx.rocdl.asyncmark()
            madd_n = mask_add(slot_n[2])  # tile t + 1's key mask, for M(t + 1): VALU under the mx read's latency
            fx.rocdl.sched_barrier(0)
            m_new, l_i, acc = softmax(xs, m_i, l_i, acc, mv)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.s_setprio(1)  # M(t + 1)'s priority from the barrier release on (mhead)
            phase_barrier()
            results = yield [m_new, l_i] + acc + madd_n + [pbase] + ([nbar[0]] if const_expr(BARRIER_COUNT) else [])

        l_i = fx.Float32(results[1])
        acc = [fx.Vector(a) for a in results[2:10]]
        if const_expr(BARRIER_COUNT):
            nbar[0] = fx.Int32(results[15])
        # last M: PV(n - 1)
        lastc = (n_run - fx.Int32(1)) % fx.Int32(2)
        fx.rocdl.s_setprio(1)
        acc = pv(kvg + lastc * fx.Int32(TILE_BYTES), acc)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.rocdl.s_setprio(0)
        phase_barrier()
        if grp == fx.Int32(0):
            phase_barrier(False)  # repay the skew
        if const_expr(BARRIER_COUNT):
            nbar[0] = nbar[0] + is_g1.select(fx.Int32(0), fx.Int32(1))
        fx.rocdl.wait_asyncmark(0)
        for sh_ in (16, 32):
            l_i = l_i + l_i.shuffle_xor(sh_, WAVE)
        lds_at(sh.ls, xg + (r * fx.Int32(NWAVE) + warp) * fx.Int32(4), 1, fx.Float32).store(
            fx.Vector.from_elements([l_i], fx.Float32))
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        barrier()
        lv = fx.Vector(lds_at(sh.ls, xg + r * fx.Int32(NWAVE * 4), 4, fx.Float32).load())
        l_tot = (lv[0] + lv[1]) + (lv[2] + lv[3])
        inv = (l_tot > zero_f).select(one_f / l_tot, zero_f)
        outs = [fx.Vector.from_elements([(acc[dt][i] * inv).to(fx.BFloat16) for i in range_constexpr(4)],
                                        fx.BFloat16).bitcast(fx.Int32) for dt in range_constexpr(8)]
        # 16-byte stores: permlane16_swap of the dt-even chunk with the dt-odd chunk leaves lane (g, r) dims
        # 16 (dt_even + g % 2) + 8 (g / 2) .. + 8 of head r (row g ^ 1's 4 dims beside its own)
        from flydsl._mlir.dialects import llvm
        st = ir.Type.parse("!llvm.struct<(i32, i32)>")
        outs8 = []
        for p in range_constexpr(4):
            a_ = []
            b_ = []
            for k in range_constexpr(2):
                rr = fx.rocdl.permlane16_swap(st, fx.Int32(outs[2 * p][k]).ir_value(),
                                              fx.Int32(outs[2 * p + 1][k]).ir_value(), False, False)
                a_.append(fx.Int32(llvm.extractvalue(T.i32, rr, [0])))
                b_.append(fx.Int32(llvm.extractvalue(T.i32, rr, [1])))
            outs8.append(fx.Vector.from_elements(a_ + b_, fx.Int32).bitcast(fx.BFloat16))
        out_g8 = fx.make_view(fx.rocdl.make_buffer_ptr(out_ptr), _rowmajor(BIG, H, D_V // 8, 8))
        g1 = g % fx.Int32(2)
        g2 = g // fx.Int32(2)
        if tok_ok:
            for p in range_constexpr(4):
                out_g8[tok, r, warp * fx.Int32(16) + fx.Int32(4 * p) + g1 * fx.Int32(2) + g2, None].store(outs8[p])
        if const_expr(BARRIER_COUNT):
            if lane == fx.Int32(0):
                dbg_g[fx.Int32(gpu.block_id("x")), wid] = nbar[0]

    @flyc.jit
    def launch(qn_ptr: fx.Pointer, qr_ptr: fx.Pointer, kv_ptr: fx.Pointer, idx_ptr: fx.Pointer,
               out_ptr: fx.Pointer, sq_t: fx.Int32, sq_h: fx.Int32, sr_t: fx.Int32, sr_h: fx.Int32,
               si_t: fx.Int32, c0: fx.Float32, n_slots: fx.Int32, n_tok: fx.Int32, n_wg: fx.Int32,
               dbg_ptr: fx.Pointer, stream: fx.Stream):
        spmla_kernel(qn_ptr, qr_ptr, kv_ptr, idx_ptr, out_ptr, sq_t, sq_h, sr_t, sr_h, si_t, c0, n_slots, n_tok,
                     dbg_ptr, value_attrs={"llvm.passthrough": [["amdgpu-agpr-alloc", AGPR_ALLOC]]}).launch(grid=(fx.Int64(n_wg), 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 2, **({"llvm_options": {"vectorize-slp": False}} if SLP_OFF else {})}
    return launch


def _imax(a, b):
    return (a > b).select(a, b)
