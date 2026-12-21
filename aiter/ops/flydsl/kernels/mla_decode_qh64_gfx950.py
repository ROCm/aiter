# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 BF16 MLA decode: 64 Q heads, 1 KV head, one query per batch, page size 1.

    S   = (q[b] @ K^T) * sm_scale      q[b]: [64, D], K = kv[idx]: [kv_len, D]
    out = softmax(S) @ K[:, :512]       per head
    lse = logsumexp(S)                  natural log

D is 512 or 576. The latter always uses all 576 dimensions. One CTA handles
one sequence or a contiguous range of its KV tiles. Only the split path needs
a second launch to merge normalized BF16 partials and FP32 softmax statistics.
512 threads = 8 waves:
  * waves 0-3 (producers): wave hg computes S for heads 16hg .. 16hg + 15 over a
    32-token tile (Q in VGPRs as the MFMA B operand), runs the online softmax in
    the log2 domain with a wave-uniform lazy rescale, and writes bf16 P and
    alpha into a double-buffered LDS exchange.
  * waves 4-7 (consumers): wave cw owns output dims 128cw .. 128cw + 127 for all
    64 heads, so each V^T fragment feeds 4 MFMAs. They also gather the KV tiles.
Each KV row is gathered once into an NSTAGE-deep LDS ring and is shared by all
64 heads. Dims 0..511 of row r go to a [row][1 KiB] main region, 16 B chunk
c at c ^ (r % 16), and, for D=576, dims 512..575 to a [row][128 B] tail
region, chunk c at c ^ ((r / 2) % 8). Packed 1152 B rows made the QK and V^T
reads bank-conflict (14% slower per tile on MI355X). A consumer wave takes one
DMA per main row plus one for the tails of its 8 rows if D=576. The DMAs take a 64-bit
address per lane (global_load_lds), so KV pools larger than 4 GiB are addressed
directly. Q is staged the same way through two ring stages that are idle until
the first barrier. The slot ids of a tile are loaded with scalar loads one tile
ahead; tokens past the end of the sequence read the last valid row, which is
cached, instead of the next batch's rows.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

NHEAD = 64
V_DIM = 512
MAIN_BYTES = V_DIM * 2  # dims 0..511 of a row; also one output row
TAIL_BYTES = 64 * 2  # dims 512..575, only for the 576-wide specialization
WAVE = 64
NUM_WAVES = 8
BLOCK_THREADS = WAVE * NUM_WAVES
TILE = 32
NSTAGE = 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
QK_MAIN_STEPS = V_DIM // 32  # steps 0..15 read the main region, 16..17 the tail
QK_CHAINS = 2
DPW = V_DIM // 4  # output dims per consumer wave
PV_MBLK = DPW // 16
RESCALE_TAU = 8.0  # lazy rescale threshold, log2 units
ROWS_PER_WAVE = TILE // (NUM_WAVES // 2)
DMA_BYTES = WAVE * 16
TAIL_CHUNKS = TAIL_BYTES // 16
assert MAIN_BYTES == DMA_BYTES and ROWS_PER_WAVE * TAIL_BYTES == DMA_BYTES

TILE_MAIN = TILE * MAIN_BYTES
TILE_TAIL = TILE * TAIL_BYTES
TAIL_OFF = NSTAGE * TILE_MAIN
# Q staging: ring stages NSTAGE - 2 and NSTAGE - 1 are not written before the
# first barrier.
Q_OFF = (NSTAGE - 2) * TILE_MAIN
Q_TAIL_OFF = TAIL_OFF + (NSTAGE - 2) * TILE_TAIL
assert NHEAD * MAIN_BYTES <= 2 * TILE_MAIN and NHEAD * TAIL_BYTES <= 2 * TILE_TAIL
XB_P = 4 * WAVE * 16  # P fragments: [hg][lane] 16 B
XB_PAR = XB_P + 4 * WAVE * 4  # + alpha: [hg][lane] 4 B


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _gptr(base, elem_ty, align):
    ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
    return fx.recast_iter(ty, base)


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, _raw(x)))


@functools.cache
def build_mla_decode_qh64(
    sm_scale: float, device_index: int, qk_dim: int = 576, num_splits: int = 1
):
    """Specialize by device, scale, QK width and split count, never by KV length."""
    del device_index
    assert qk_dim in (512, 576) and num_splits >= 1
    scale_log2e = float(sm_scale) * LOG2E
    has_tail = qk_dim == 576
    QK_STEPS = qk_dim // 32
    # vmcnt must match the exact number of outstanding DMAs per wave.
    VM_PER_TILE = ROWS_PER_WAVE + int(has_tail)
    XB_OFF = TAIL_OFF + (NSTAGE * TILE_TAIL if has_tail else 0)
    L_OFF = XB_OFF + 2 * XB_PAR
    LDS_BYTES = L_OFF + 4 * WAVE * 4
    assert LDS_BYTES <= 160 * 1024, LDS_BYTES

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
        v4_bf16 = fx.Vector.make_type(4, fx.BFloat16)
        # Reads past the end of kv_indices return 0, a valid slot.
        kvi_buf = rocdl.make_buffer_ptr(
            kv_indices, num_records_bytes=fx.Int64(n_idx) * fx.Int64(4)
        )

        def dma16(m0_val, src, policy):
            # Raw LDS DMA: the load-to-LDS intrinsics make LLVM wait vmcnt(0)
            # before every later ds_read, which took a 640-token call from
            # 69 us to 135 us on MI355X. vmcnt is counted by hand instead.
            _llvm.inline_asm(
                res=None,
                operands_=[_raw(m0_val), _raw(fx.to_llvm_ptr(src))],
                asm_string="s_mov_b32 m0, $0\n\ts_nop 0\n\t"
                "global_load_lds_dwordx4 $1, off" + policy,
                constraints="s,v,~{m0},~{memory}",
                has_side_effects=True,
            )

        def tail_swz(r):
            return (r // 2) % TAIL_CHUNKS

        def tail_dma_lane(row0):
            # Lane l of a tail DMA over rows row0 .. row0 + 7: its row (relative
            # to row0) and the element offset of the chunk it fetches.
            rl = lane // TAIL_CHUNKS
            c = (lane % TAIL_CHUNKS) ^ tail_swz(row0 + rl)
            return rl, V_DIM + c * 8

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
        part = fx.Int32(gpu.block_id("y"))
        out_row = b
        if const_expr(num_splits > 1):
            # Partition whole tiles on-device. The captured grid stays fixed
            # when a replay changes lengths or has fewer tiles than splits.
            first = (num_tiles * part) // num_splits
            end = (num_tiles * (part + 1)) // num_splits
            kv_start = kv_start + first * TILE
            seq_len = fx.min(seq_len, end * TILE) - first * TILE
            num_tiles = end - first
            out_row = b * num_splits + part
        last_tok = seq_len - 1

        head = hg * 16 + s
        is_qk = th == 0
        cw = warp - 4  # consumer-wave index, valid for th == 1

        def qk_off(k, main_row, tail_row):
            # LDS offset of lane (g, s)'s 8 dims of k-step k; main_row and
            # tail_row locate row s (row % 16 == s) in the two regions.
            if const_expr(k < QK_MAIN_STEPS):
                off = main_row + ((4 * k + g) ^ s) * 16
            else:
                off = tail_row + ((4 * (k - QK_MAIN_STEPS) + g) ^ tail_swz(s)) * 16
            return off

        xb_p = XB_OFF + hg * (WAVE * 16) + lane * 16
        xb_a = XB_OFF + XB_P + hg * (WAVE * 4) + lane * 4
        neg_inf = fx.Float32(float("-inf"))
        zero_f = fx.Float32(0.0)
        one_f = fx.Float32(1.0)
        out16 = _gptr(out_ptr, fx.BFloat16, 16)

        def store_stats(h, m, denom):
            if const_expr(num_splits > 1):
                # Adjacent pairs for all splits of a head: [B, H, S, 2].
                stats = _gptr(lse_ptr, fx.Float32, 8)
                pos = (b * NHEAD + h) * num_splits + part
                fx.ptr_store(
                    fx.Vector.from_elements([m, denom], dtype=fx.Float32),
                    fx.add_offset(stats, pos * 2),
                )
            else:
                lse = _gptr(lse_ptr, fx.Float32, 4)
                val = (denom > zero_f).select((m + fx.log2(denom)) * LN2, neg_inf)
                fx.ptr_store(val, fx.add_offset(lse, b * NHEAD + h))

        def store_rows(row0, nrows, stride, wv):
            # Staged bf16 O rows row0 + k * stride + wv -> global, 16 B per lane.
            for k in range_constexpr(nrows):
                row = row0 + k * stride + wv
                ov = lds_load_vec(
                    ((row0 + k * stride) // 32) * TILE_MAIN
                    + (row % 32) * MAIN_BYTES
                    + ((lane ^ (row % 16)) * 16),
                    fx.BFloat16,
                    8,
                )
                fx.generic_store(
                    fx.add_offset(
                        out16,
                        fx.Int64(out_row * NHEAD + row) * V_DIM + fx.Int64(lane * 8),
                    ),
                    ov,
                    nontemporal=num_splits == 1,
                )

        if seq_len == 0:
            # Uniform across the CTA. Never dereference an inactive index or
            # multiply a stale (possibly NaN) KV row by zero on a short replay.
            if tid < NHEAD:
                store_stats(tid, neg_inf, zero_f)
            zeros = fx.Vector.filled(8, 0.0, fx.BFloat16)
            for r in range_constexpr(NHEAD // NUM_WAVES):
                lds_store((r * BLOCK_THREADS + tid) * 16, fx.BFloat16, zeros)
            rocdl.s_waitcnt(lgkmcnt=0)
        elif is_qk:
            # ---- producer wave: S = K Q^T (32 tokens x 16 heads), online softmax ----
            # The wave's 16 Q rows go through LDS in the KV layout (16 main
            # DMAs + 2 optional tail DMAs), then are read back as the
            # MFMA B operand.
            q_blk = fx.add_offset(q, fx.Int64(b * NHEAD + hg * 16) * qk_dim)
            q_main = Q_OFF + hg * (16 * MAIN_BYTES)
            q_tail = Q_TAIL_OFF + hg * (16 * TAIL_BYTES)
            for r in range_constexpr(16):
                dma16(
                    lds_addr0 + q_main + r * MAIN_BYTES,
                    fx.add_offset(q_blk, r * qk_dim + (lane ^ r) * 8),
                    "",
                )
            if const_expr(has_tail):
                for t in range_constexpr(2):
                    rl, eoff = tail_dma_lane(8 * t)
                    dma16(
                        lds_addr0 + q_tail + t * DMA_BYTES,
                        fx.add_offset(q_blk, (8 * t + rl) * qk_dim + eoff),
                        "",
                    )
            rocdl.s_waitcnt(vmcnt=0)
            q_regs = [
                fx.Vector(
                    lds_load_vec(
                        qk_off(k, q_main + s * MAIN_BYTES, q_tail + s * TAIL_BYTES),
                        fx.BFloat16,
                        8,
                    )
                )
                for k in range_constexpr(QK_STEPS)
            ]
            # Q is in VGPRs before the barrier; tile NSTAGE - 2 overwrites it.
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

            def qk_softmax(tile_idx, stage, par, m_old, l_old):
                chains = []
                for h in range_constexpr(2):
                    main_row = stage * TILE_MAIN + (16 * h + s) * MAIN_BYTES
                    tail_row = TAIL_OFF + stage * TILE_TAIL + (16 * h + s) * TAIL_BYTES
                    accs = [
                        fx.Vector.filled(4, 0.0, fx.Float32)
                        for _ in range_constexpr(QK_CHAINS)
                    ]
                    for k in range_constexpr(QK_STEPS):
                        a = fx.Vector(
                            lds_load_vec(qk_off(k, main_row, tail_row), fx.BFloat16, 8)
                        )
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
            for it, state in range(
                fx.Int32(0), num_tiles - 1, fx.Int32(1), init=[m0, l0]
            ):
                i = fx.Int32(it)
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                m1, l1 = qk_softmax(
                    i + 1, (i + 1) % NSTAGE, (i + 1) % 2, state[0], state[1]
                )
                results = yield [m1, l1]
            m_w = results[0]
            l_w = results[1]
            # Pairs with the consumers' last PV step.
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            l_w = l_w + l_w.shuffle_xor(16, WAVE)
            l_w = l_w + l_w.shuffle_xor(32, WAVE)
            lds_store(L_OFF + hg * (WAVE * 4) + lane * 4, fx.Float32, l_w)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            if lane < 16:
                store_stats(head, m_w, l_w)
        else:
            # ---- consumer wave: O = alpha * O + P V (64 heads x 128 dims), KV DMA ----
            # V^T source of lane (g, s): token 4g + s // 4 (+16), dims 16m + 4(s % 4).
            tr_t = 4 * g + s // 4
            tr_c = (s % 4) // 2
            tr_lane_off = tr_t * MAIN_BYTES + cw * (DPW * 2) + (s % 2) * 8
            xb_p0 = XB_OFF + lane * 16
            xb_a0 = XB_OFF + XB_P + lane * 4
            last_slot = rocdl.s_buffer_load(kvi_buf, kv_start + last_tok, count=4)[0]
            row0 = cw * ROWS_PER_WAVE
            main_eoff = [
                (lane ^ ((row0 + rr) % 16)) * 8 for rr in range_constexpr(ROWS_PER_WAVE)
            ]
            if const_expr(has_tail):
                tail_rl, tail_eoff = tail_dma_lane(row0)

            def load_slots(tile_idx):
                # The slots are first used in issue_tile: a use right after an
                # s_buffer_load makes LLVM wait lgkmcnt(0) there, serializing
                # the loads.
                slots = []
                for qv in range_constexpr(ROWS_PER_WAVE // 4):
                    t0 = tile_idx * TILE + row0 + 4 * qv
                    vv = rocdl.s_buffer_load(kvi_buf, kv_start + t0, count=4)
                    slots += [vv[e] for e in range_constexpr(4)]
                return slots

            def issue_tile(tile_idx, slots):
                # Tokens past the end read the last valid row, so the DMAs
                # issued beyond the last tile hit the cache instead of DRAM.
                t0 = tile_idx * TILE + row0
                rows = [
                    ((t0 + rr) <= last_tok).select(slots[rr], last_slot)
                    for rr in range_constexpr(ROWS_PER_WAVE)
                ]
                stage = tile_idx % NSTAGE
                main_lds = lds_addr0 + stage * TILE_MAIN + row0 * MAIN_BYTES
                for rr in range_constexpr(ROWS_PER_WAVE):
                    src = fx.add_offset(
                        kv,
                        fx.Int64(rows[rr]) * fx.Int64(qk_dim) + fx.Int64(main_eoff[rr]),
                    )
                    dma16(main_lds + rr * MAIN_BYTES, src, " nt")
                if const_expr(has_tail):
                    tail_slot = rows[0]
                    for rr in range_constexpr(1, ROWS_PER_WAVE):
                        tail_slot = (tail_rl == rr).select(rows[rr], tail_slot)
                    src = fx.add_offset(
                        kv, fx.Int64(tail_slot) * fx.Int64(qk_dim) + fx.Int64(tail_eoff)
                    )
                    dma16(
                        lds_addr0 + TAIL_OFF + stage * TILE_TAIL + row0 * TAIL_BYTES,
                        src,
                        " nt",
                    )

            def pv_step(i, o_acc, slots):
                # Tile i + 1 landed (own rows); the barrier publishes all rows + P(i).
                rocdl.s_waitcnt(vmcnt=(NSTAGE - 3) * VM_PER_TILE, lgkmcnt=0)
                rocdl.s_barrier()
                issue_tile(i + (NSTAGE - 1), slots)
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
                so = (i % NSTAGE) * TILE_MAIN + tr_lane_off
                new_o = [None] * (4 * PV_MBLK)
                for m in range_constexpr(PV_MBLK):
                    cv = 2 * m + tr_c
                    parts = []
                    for h in range_constexpr(2):
                        off = so + h * (16 * MAIN_BYTES) + ((cv ^ tr_t) * 16)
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
                # Slot ids of the tile the next step issues.
                return new_o, load_slots(i + NSTAGE)

            # Tile NSTAGE - 2 lands in the Q staging area, so it is issued
            # after the first barrier, once the producers hold Q in VGPRs.
            pro_slots = [load_slots(fx.Int32(st)) for st in range_constexpr(NSTAGE)]
            rocdl.s_waitcnt(lgkmcnt=0)
            for st in range_constexpr(NSTAGE - 2):
                issue_tile(fx.Int32(st), pro_slots[st])
            rocdl.s_waitcnt(vmcnt=(NSTAGE - 3) * VM_PER_TILE, lgkmcnt=0)
            rocdl.s_barrier()
            issue_tile(fx.Int32(NSTAGE - 2), pro_slots[NSTAGE - 2])
            slots_next = pro_slots[NSTAGE - 1]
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
                    (hb // 2) * TILE_MAIN
                    + ((hb % 2) * 16 + s) * MAIN_BYTES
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
            ).launch(
                grid=(batch, num_splits, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
            )

    return launch_mla_decode_qh64


@functools.cache
def build_mla_decode_qh64_merge(num_splits: int, device_index: int):
    """One CTA per (sequence, head). Rescale each split to a common log2 max."""
    del device_index
    threads = 128
    vec = V_DIM // threads

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def mla_decode_qh64_merge(
        partial_ptr: fx.Pointer,
        stats_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        lse_ptr: fx.Pointer,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        h = fx.Int32(gpu.block_id("x"))
        b = fx.Int32(gpu.block_id("y"))
        row = b * NHEAD + h
        partial = _gptr(partial_ptr, fx.BFloat16, vec * 2)
        stats = _gptr(stats_ptr, fx.Float32, 8)
        out = _gptr(out_ptr, fx.BFloat16, vec * 2)
        lse = _gptr(lse_ptr, fx.Float32, 4)
        neg_inf = fx.Float32(float("-inf"))
        zero = fx.Float32(0.0)
        pair_type = fx.Vector.make_type(2, fx.Float32)
        value_type = fx.Vector.make_type(vec, fx.BFloat16)
        pairs = []
        values = []
        for sp in range_constexpr(num_splits):
            p = fx.add_offset(stats, (row * num_splits + sp) * 2)
            pairs.append(fx.Vector(fx.ptr_load(p, result_type=pair_type)))
            src_row = (b * num_splits + sp) * NHEAD + h
            src = fx.Int64(src_row) * V_DIM + fx.Int64(tid * vec)
            v = fx.ptr_load(fx.add_offset(partial, src), result_type=value_type)
            values.append(fx.Vector(v).to(fx.Float32))
        m = pairs[0][0]
        for sp in range_constexpr(1, num_splits):
            m = fx.maxnumf(m, pairs[sp][0])
        # Empty splits contribute zero; avoid -inf - -inf for an empty sequence.
        m_safe = (m > neg_inf).select(m, zero)
        acc = fx.Vector.filled(vec, 0.0, fx.Float32)
        denom = zero
        for sp in range_constexpr(num_splits):
            weight = pairs[sp][1] * _exp2(pairs[sp][0] - m_safe)
            acc = acc + values[sp] * weight
            denom = denom + weight
        inv = (denom > zero).select(fx.Float32(1.0) / denom, zero)
        dst = fx.Int64(row) * V_DIM + fx.Int64(tid * vec)
        fx.ptr_store((acc * inv).to(fx.BFloat16), fx.add_offset(out, dst))
        if tid == 0:
            val = (denom > zero).select((m_safe + fx.log2(denom)) * LN2, neg_inf)
            fx.ptr_store(val, fx.add_offset(lse, row))

    @flyc.jit
    def launch(
        partial_ptr: fx.Pointer,
        stats_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        lse_ptr: fx.Pointer,
        batch: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            mla_decode_qh64_merge(partial_ptr, stats_ptr, out_ptr, lse_ptr).launch(
                grid=(NHEAD, batch, 1), block=(threads, 1, 1), stream=stream
            )

    return launch
