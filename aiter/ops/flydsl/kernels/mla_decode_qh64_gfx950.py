# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 BF16 MLA decode: 64 Q heads, 1 KV head, one query per batch, page size 1.

    S   = (q[b] @ K^T) * sm_scale      q[b]: [64, 576], K = kv[idx]: [kv_len, 576]
    out = softmax(S) @ K[:, :512]       per head
    lse = logsumexp(S)                  natural log

One CTA per batch, no KV split and no second launch. 512 threads = 8 waves:
  * waves 0-3 (producers): wave hg computes S for heads 16hg .. 16hg + 15 over a
    32-token tile (Q in VGPRs as the MFMA B operand), runs the online softmax in
    the log2 domain with a wave-uniform lazy rescale, and writes bf16 P and
    alpha into a double-buffered LDS exchange.
  * waves 4-7 (consumers): wave cw owns output dims 128cw .. 128cw + 127 for all
    64 heads, so each V^T fragment feeds 4 MFMAs. They also gather the KV tiles.
Each KV row (1152 B) is gathered once into an NSTAGE-deep LDS ring and is shared
by all 64 heads. Lane l stores logical 16 B chunk l ^ (row % 16) (chunks 0..63)
and 64 + (l ^ (row % 8)) (chunks 64..71), so the QK and V^T LDS reads do not
conflict. The slot ids of a tile are loaded with scalar loads one tile ahead.
Each row has its own buffer descriptor based at kv + slot * 576, so the offset
does not overflow for KV pools larger than 4 GiB.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

NHEAD = 64
QK_DIM = 576
V_DIM = 512
ROW_BYTES = QK_DIM * 2  # one KV row in LDS
OROW_BYTES = V_DIM * 2  # one output row
WAVE = 64
NUM_WAVES = 8
BLOCK_THREADS = WAVE * NUM_WAVES
TILE = 32
NSTAGE = 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
QK_STEPS = QK_DIM // 32  # 18 k-steps of the 16x16x32 MFMA
QK_MAIN_STEPS = 16  # steps 0..15 read chunks 0..63, 16..17 read chunks 64..71
QK_CHAINS = 2
DPW = V_DIM // 4  # output dims per consumer wave
PV_MBLK = DPW // 16
RESCALE_TAU = 8.0  # lazy rescale threshold, log2 units
ROWS_PER_WAVE = TILE // (NUM_WAVES // 2)
VM_PER_TILE = 2 * ROWS_PER_WAVE  # two DMA instructions per row

TILE_BYTES = TILE * ROW_BYTES
RING_BYTES = NSTAGE * TILE_BYTES
XB_P = 4 * WAVE * 16  # P fragments: [hg][lane] 16 B
XB_PAR = XB_P + 4 * WAVE * 4  # + alpha: [hg][lane] 4 B
XB_OFF = RING_BYTES
L_OFF = XB_OFF + 2 * XB_PAR  # final per-head softmax denominator
LDS_BYTES = L_OFF + 4 * WAVE * 4
assert LDS_BYTES <= 160 * 1024, LDS_BYTES
assert NHEAD * OROW_BYTES <= 2 * TILE_BYTES


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _gptr(base, elem_ty, align):
    ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
    return fx.recast_iter(ty, base)


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, _raw(x)))


@functools.cache
def build_mla_decode_qh64(sm_scale: float, device_index: int):
    """Launcher for one softmax scale. ``device_index`` keeps one compiled
    handle per device."""
    del device_index
    scale_log2e = float(sm_scale) * LOG2E

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, LDS_BYTES // 4, 16]

    @flyc.kernel(known_block_size=(BLOCK_THREADS, 1, 1))
    def mla_decode_qh64_kernel(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        kv_indptr_ptr: fx.Pointer,
        kv_indices_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        lse_ptr: fx.Pointer,
        n_idx: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % WAVE
        warp = fx.Int32(rocdl.readfirstlane(T.i32, _raw(tid // WAVE)))
        hg = warp % 4
        th = warp // 4
        g = lane // 16
        s = lane % 16
        b = fx.Int32(gpu.block_id("x"))

        q = _gptr(q_ptr, fx.BFloat16, 16)
        kv = _gptr(kv_ptr, fx.BFloat16, 16)
        kv_indptr = _gptr(kv_indptr_ptr, fx.Int32, 4)
        kv_indices = _gptr(kv_indices_ptr, fx.Int32, 4)
        v8_bf16 = fx.Vector.make_type(8, fx.BFloat16)
        v4_bf16 = fx.Vector.make_type(4, fx.BFloat16)
        v4_i32 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
        i128 = ir.IntegerType.get_signless(128)
        # Reads past the end of kv_indices return 0, a valid slot; the
        # softmax masks every token at or past seq_len.
        kvi_buf = rocdl.make_buffer_ptr(
            kv_indices, num_records_bytes=fx.Int64(n_idx) * fx.Int64(4)
        )

        def row_rsrc(slot):
            row = fx.add_offset(kv, fx.Int64(slot) * fx.Int64(QK_DIM))
            rsrc = rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(row, num_records_bytes=fx.Int64(ROW_BYTES))
            )
            return _llvm.bitcast(v4_i32, _llvm.ptrtoint(i128, rsrc))

        def dma16(m0_val, voff, rsrc):
            # Raw LDS DMA: the buffer_load intrinsic makes LLVM wait vmcnt(0)
            # before every later ds_read, which took a 640-token call from
            # 69 us to 135 us on MI355X. vmcnt is counted by hand instead.
            _llvm.inline_asm(
                res=None,
                operands_=[_raw(m0_val), _raw(voff), rsrc],
                asm_string="s_mov_b32 m0, $0\n\t"
                "buffer_load_dwordx4 $1, $2, 0 offen nt lds",
                constraints="s,v,s,~{m0},~{memory}",
                has_side_effects=True,
            )

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        lds_addr0 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        def lds_ptr(byte_off, elem_ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            ptr_ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Shared, 4)
            return fx.recast_iter(ptr_ty, p)

        def lds_load_vec(byte_off, elem_ty, n):
            return fx.ptr_load(
                lds_ptr(byte_off, elem_ty), result_type=fx.Vector.make_type(n, elem_ty)
            )

        def lds_load(byte_off, elem_ty):
            return fx.ptr_load(lds_ptr(byte_off, elem_ty))

        def lds_store(byte_off, elem_ty, value):
            fx.ptr_store(value, lds_ptr(byte_off, elem_ty))

        kv_start = fx.ptr_load(fx.add_offset(kv_indptr, b))
        kv_end = fx.ptr_load(fx.add_offset(kv_indptr, b + 1))
        seq_len = kv_end - kv_start
        num_tiles = (seq_len + (TILE - 1)) // TILE

        head = hg * 16 + s
        is_qk = th == 0
        cw = warp - 4  # consumer-wave index, valid for th == 1

        def load_slots(tile_idx):
            slots = []
            for qv in range_constexpr(ROWS_PER_WAVE // 4):
                vv = rocdl.s_buffer_load(
                    kvi_buf,
                    kv_start + tile_idx * TILE + cw * ROWS_PER_WAVE + 4 * qv,
                    count=4,
                )
                slots += [vv[e] for e in range_constexpr(4)]
            return slots

        def issue_tile(stage, slots):
            stage_off = lds_addr0 + stage * TILE_BYTES
            for rr in range_constexpr(ROWS_PER_WAVE):
                r = cw * ROWS_PER_WAVE + rr
                rsrc = row_rsrc(slots[rr])
                row_lds = stage_off + r * ROW_BYTES
                dma16(row_lds, (lane ^ (r % 16)) * 16, rsrc)
                if lane < 8:
                    dma16(row_lds + 1024, 1024 + (lane ^ (r % 8)) * 16, rsrc)

        xb_p = XB_OFF + hg * (WAVE * 16) + lane * 16
        xb_a = XB_OFF + XB_P + hg * (WAVE * 4) + lane * 4
        neg_inf = fx.Float32(float("-inf"))
        zero_f = fx.Float32(0.0)
        one_f = fx.Float32(1.0)
        out16 = _gptr(out_ptr, fx.BFloat16, 16)

        def store_rows(row0, nrows, stride, wv):
            # Staged bf16 O rows row0 + k * stride + wv -> global, 16 B per lane.
            for k in range_constexpr(nrows):
                row = row0 + k * stride + wv
                ov = lds_load_vec(
                    ((row0 + k * stride) // 32) * TILE_BYTES
                    + (row % 32) * OROW_BYTES
                    + ((lane ^ (row % 16)) * 16),
                    fx.BFloat16,
                    8,
                )
                fx.generic_store(
                    fx.add_offset(out16, (b * NHEAD + row) * V_DIM + lane * 8),
                    ov,
                    nontemporal=True,
                )

        if is_qk:
            # ---- producer wave: S = K Q^T (32 tokens x 16 heads), online softmax ----
            q_row = (b * NHEAD + head) * QK_DIM + 8 * g
            q_regs = [
                fx.Vector(
                    fx.ptr_load(fx.add_offset(q, q_row + 32 * k), result_type=v8_bf16)
                )
                for k in range_constexpr(QK_STEPS)
            ]
            rocdl.s_barrier()

            def qk_softmax(tile_idx, stage, par, m_old, l_old):
                chains = []
                for h in range_constexpr(2):
                    row_off = stage * TILE_BYTES + (16 * h + s) * ROW_BYTES
                    accs = [
                        fx.Vector.filled(4, 0.0, fx.Float32)
                        for _ in range_constexpr(QK_CHAINS)
                    ]
                    for k in range_constexpr(QK_STEPS):
                        if const_expr(k < QK_MAIN_STEPS):
                            c = (4 * k + g) ^ s
                        else:
                            c = 64 + ((4 * (k - QK_MAIN_STEPS) + g) ^ (s % 8))
                        a = fx.Vector(lds_load_vec(row_off + c * 16, fx.BFloat16, 8))
                        ci = k % QK_CHAINS
                        accs[ci] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [a, q_regs[k], accs[ci], 0, 0, 0]
                            )
                        )
                    acc = accs[0]
                    for ci in range_constexpr(1, QK_CHAINS):
                        acc = acc + accs[ci]
                    chains.append(acc)
                tile_tok = tile_idx * TILE
                scores = []
                for h in range_constexpr(2):
                    for v in range_constexpr(4):
                        scores.append(
                            ((tile_tok + 16 * h + 4 * g + v) < seq_len).select(
                                chains[h][v] * scale_log2e, neg_inf
                            )
                        )
                tmax = scores[0]
                for e in range_constexpr(1, 8):
                    tmax = fx.maxnumf(tmax, scores[e])
                tmax = fx.maxnumf(tmax, tmax.shuffle_xor(16, WAVE))
                tmax = fx.maxnumf(tmax, tmax.shuffle_xor(32, WAVE))
                # Move the running max only when a head grows by > RESCALE_TAU.
                need = tmax > (m_old + RESCALE_TAU)
                any_need = fx.Int64(rocdl.ballot(T.i64, _raw(need))) != fx.Int64(0)
                m_new = any_need.select(fx.maxnumf(m_old, tmax), m_old)
                alpha = any_need.select(_exp2(m_old - m_new), one_f)
                m_safe = (m_new > neg_inf).select(m_new, zero_f)
                probs = [_exp2(scores[e] - m_safe) for e in range_constexpr(8)]
                psum = ((probs[0] + probs[1]) + (probs[2] + probs[3])) + (
                    (probs[4] + probs[5]) + (probs[6] + probs[7])
                )
                l_new = l_old * alpha + psum
                p_op = fx.Vector.from_elements(probs, dtype=fx.Float32).to(fx.BFloat16)
                lds_store(xb_p + par * XB_PAR, fx.BFloat16, p_op)
                lds_store(xb_a + par * XB_PAR, fx.Float32, alpha)
                return m_new, l_new

            m0, l0 = qk_softmax(fx.Int32(0), fx.Int32(0), fx.Int32(0), neg_inf, zero_f)
            for it, state in range(fx.Int32(0), num_tiles, fx.Int32(1), init=[m0, l0]):
                i = fx.Int32(it)
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                m1, l1 = qk_softmax(
                    i + 1, (i + 1) % NSTAGE, (i + 1) % 2, state[0], state[1]
                )
                results = yield [m1, l1]
            m_w = results[0]
            l_w = results[1]
            l_w = l_w + l_w.shuffle_xor(16, WAVE)
            l_w = l_w + l_w.shuffle_xor(32, WAVE)
            lds_store(L_OFF + hg * (WAVE * 4) + lane * 4, fx.Float32, l_w)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            lse = _gptr(lse_ptr, fx.Float32, 4)
            if lane < 16:
                lse_val = (l_w > zero_f).select((m_w + fx.log2(l_w)) * LN2, neg_inf)
                fx.ptr_store(lse_val, fx.add_offset(lse, b * NHEAD + head))
        else:
            # ---- consumer wave: O = alpha * O + P V (64 heads x 128 dims), KV DMA ----
            # V^T source of lane (g, s): token 4g + s // 4 (+16), dims 16m + 4(s % 4).
            tr_t = 4 * g + s // 4
            tr_c = (s % 4) // 2
            tr_lane_off = tr_t * ROW_BYTES + cw * (DPW * 2) + (s % 2) * 8
            xb_p0 = XB_OFF + lane * 16
            xb_a0 = XB_OFF + XB_P + lane * 4

            def pv_step(i, o_acc, slots):
                # Tile i + 1 landed (own rows); the barrier publishes all rows + P(i).
                rocdl.s_waitcnt(vmcnt=(NSTAGE - 3) * VM_PER_TILE, lgkmcnt=0)
                rocdl.s_barrier()
                issue_tile((i + (NSTAGE - 1)) % NSTAGE, slots)
                par = i % 2
                p_ops = [
                    fx.Vector(
                        lds_load_vec(
                            xb_p0 + par * XB_PAR + hb * (WAVE * 16), fx.BFloat16, 8
                        )
                    )
                    for hb in range_constexpr(4)
                ]
                alphas = [
                    fx.Float32(
                        lds_load(xb_a0 + par * XB_PAR + hb * (WAVE * 4), fx.Float32)
                    )
                    for hb in range_constexpr(4)
                ]
                need = ((alphas[0] != one_f) | (alphas[1] != one_f)) | (
                    (alphas[2] != one_f) | (alphas[3] != one_f)
                )
                any_need = fx.Int64(rocdl.ballot(T.i64, _raw(need))) != fx.Int64(0)
                o_run = o_acc
                if any_need:
                    o_run = [
                        o_acc[j] * alphas[j // PV_MBLK]
                        for j in range_constexpr(4 * PV_MBLK)
                    ]
                so = (i % NSTAGE) * TILE_BYTES + tr_lane_off
                new_o = [None] * (4 * PV_MBLK)
                for m in range_constexpr(PV_MBLK):
                    cv = 2 * m + tr_c
                    parts = []
                    for h in range_constexpr(2):
                        off = so + h * (16 * ROW_BYTES) + ((cv ^ tr_t) * 16)
                        v = rocdl.ds_read_tr16_b64(
                            v4_bf16, _raw(fx.to_llvm_ptr(lds_ptr(off, fx.BFloat16)))
                        ).result
                        parts.append(fx.Vector(v))
                    av = parts[0].shuffle(parts[1], [0, 1, 2, 3, 4, 5, 6, 7])
                    for hb in range_constexpr(4):
                        j = hb * PV_MBLK + m
                        new_o[j] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [av, p_ops[hb], o_run[j], 0, 0, 0]
                            )
                        )
                # Slot ids of the tile the next step issues; they land under the MFMAs.
                return new_o, load_slots(i + NSTAGE)

            for st in range_constexpr(NSTAGE - 1):
                issue_tile(fx.Int32(st), load_slots(fx.Int32(st)))
            slots_next = load_slots(fx.Int32(NSTAGE - 1))
            rocdl.s_waitcnt(vmcnt=(NSTAGE - 2) * VM_PER_TILE, lgkmcnt=0)
            rocdl.s_barrier()
            init = [
                fx.Vector.filled(4, 0.0, fx.Float32)
                for _ in range_constexpr(4 * PV_MBLK)
            ] + slots_next
            nacc = 4 * PV_MBLK
            for it, state in range(fx.Int32(0), num_tiles, fx.Int32(1), init=init):
                o_in = [fx.Vector(state[j]) for j in range_constexpr(nacc)]
                sl_in = [state[nacc + j] for j in range_constexpr(ROWS_PER_WAVE)]
                o_nx, sl_nx = pv_step(fx.Int32(it), o_in, sl_in)
                results = yield o_nx + sl_nx
            o_w = [fx.Vector(results[j]) for j in range_constexpr(nacc)]
            # Drain the DMAs issued past the last tile before reusing the ring.
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

            # Normalized bf16 O -> LDS ring stages 0 and 1, [head][512] rows,
            # 16 B chunk XOR (head % 16).
            for hb in range_constexpr(4):
                l_w = fx.Float32(
                    lds_load(L_OFF + hb * (WAVE * 4) + lane * 4, fx.Float32)
                )
                inv_l = (l_w > zero_f).select(one_f / l_w, zero_f)
                o_lds_row = (
                    (hb // 2) * TILE_BYTES
                    + ((hb % 2) * 16 + s) * OROW_BYTES
                    + (g % 2) * 8
                )
                for m in range_constexpr(PV_MBLK):
                    c16 = cw * (DPW // 8) + 2 * m + g // 2
                    lds_store(
                        o_lds_row + ((c16 ^ s) * 16),
                        fx.BFloat16,
                        (o_w[hb * PV_MBLK + m] * inv_l).to(fx.BFloat16),
                    )
            rocdl.s_waitcnt(lgkmcnt=0)

        # ---- epilogue: all 8 waves write O as full 1 KiB rows ----
        rocdl.s_barrier()
        store_rows(0, NHEAD // NUM_WAVES // 2, NUM_WAVES, warp)
        store_rows(32, NHEAD // NUM_WAVES // 2, NUM_WAVES, warp)

    @flyc.jit
    def launch_mla_decode_qh64(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        kv_indptr_ptr: fx.Pointer,
        kv_indices_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        lse_ptr: fx.Pointer,
        n_idx: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            mla_decode_qh64_kernel(
                q_ptr, kv_ptr, kv_indptr_ptr, kv_indices_ptr, out_ptr, lse_ptr, n_idx
            ).launch(grid=(batch, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch_mla_decode_qh64
