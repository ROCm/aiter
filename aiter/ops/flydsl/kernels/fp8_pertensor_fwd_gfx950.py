# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 flash-attention forward with per-tensor descales for gfx950.

It serves the calls of ``flash_attn_varlen_fp8_pertensor_func`` and
``flash_attn_fp8_pertensor_func`` that the ASM v3 kernels do not take and that
ran on the CK ``fp8bf16`` kernels, with the same arithmetic as CK:

  * Q / K / V are e4m3fn, the output is bf16;
  * ``q_descale * k_descale`` scales the logits, ``v_descale`` scales the output;
  * the probabilities go to fp8 for the second GEMM.

Layouts: packed ``[total, heads, head_dim]`` with ``cu_seqlens`` (``uniform`` is
False), or batches of one length ``[batch, seqlen, heads, head_dim]``. Bottom-right
causal mask and sliding windows as CK applies them for each sequence, tanh logits
soft cap, a learned sink logit for each head, LSE (natural log).

Design:

  * one workgroup is 4 waves, 64 or 128 query rows (``block_m``) of one (batch, head);
    a wave owns 16 or 32 rows;
  * for each tile of 128 keys, the K and V rows go to LDS by async DMA (one buffer
    each), overlapped with the compute: V(t) lands during QK(t), K(t + 1) during the
    softmax and PV(t);
  * S^T = K Q^T and O^T = V^T P^T with the f8f6f4 MFMA (unit scales), 16x16x128 for 16
    rows and 32x32x64 for 32 rows; they have twice the throughput of the fp8 MFMAs. A
    lane holds the scores and the output of one query row and the softmax state moves
    between lanes only for the row maximum and the row sum. A wave of 32 rows does the
    LDS reads of a wave of 16 rows for twice the rows;
  * V stays row-major in LDS; a V^T operand is 4 ds_read_b64_tr_b8;
  * the grid is (head, q tile, batch) with the kv head fastest and the last q tile
    first: an XCD has few kv heads in its L2 and the longest workgroups start first;
  * online softmax in base 2. The key tiles on a mask edge run first, with a mask
    test for each score. The tiles that every row of the workgroup sees whole run
    after them with no mask, and the address of a K / V chunk is one multiply-add.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
BLOCK_N = 128
# v_mfma_scale_f32_16x16x128_f8f6f4 and v_mfma_scale_f32_32x32x64_f8f6f4: a lane feeds
# LANE_K bytes of A and of B. With fp8 operands one wave does 2390 MAC/ns with either
# and 1170 with v_mfma_f32_16x16x32_fp8_fp8.
LANE_K = 32
UNIT_SCALE = 0x7F7F7F7F  # E8M0 exponent 127 (2^0) for each block of an operand
VEC = 16  # bytes of one K / V chunk: a global_load_lds_dwordx4 moves one for each lane
LANE_CHUNKS = LANE_K // VEC  # chunks of an operand in one lane
# P is at most 1. It goes to fp8 as P * 2^P_SHIFT (at most 256, the e4m3 maximum is
# 448), so a probability down to 2^-17 of the row maximum is not rounded to zero. The
# row sum has the same factor, which cancels in O / l.
P_SHIFT = 8


@functools.cache
def build_fp8_pertensor_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    softmax_scale: float,
    masked: bool,
    logits_soft_cap: float = 0.0,
    has_sink: bool = False,
    has_lse: bool = False,
    uniform: bool = False,
    block_m: int = 64,
):
    """Launcher of the kernel for one configuration.

    ``softmax_scale`` does not include the descales. ``uniform`` selects the batched
    layout: each sequence has ``seqlen_q`` queries and ``seqlen_k`` keys and
    ``cu_seqlens`` are not read. ``block_m`` is the query rows of a workgroup, 64 or
    128.
    """
    D = head_dim
    DV = head_dim_v
    GROUP = num_heads // num_kv_heads
    fp8 = fx.Float8E4M3FN
    assert D >= VEC and DV >= VEC
    M = block_m // NUM_WAVES  # query rows of a wave, and keys of an S^T tile
    assert M in (16, 32)
    GROUPS = WAVE // M  # lanes that hold one query row
    MFMA_K = LANE_K * GROUPS  # 128 for 16 rows, 64 for 32 rows
    ACC = M * M // WAVE  # f32 results of an MFMA in one lane
    STEP_CHUNKS = MFMA_K // VEC  # chunks of a K row that one QK MFMA takes
    PV_STEPS = BLOCK_N // MFMA_K  # PV MFMAs of an O^T tile for one key tile
    ROW_CHUNKS = M // VEC  # V chunks (16 head-dim columns) of an O^T tile
    # 16-byte chunks of a K / V row. When the head dim is not a multiple of 16 the last
    # chunk is bytes [dim - 16, dim): its first half repeats the chunk before it.
    K_CHUNKS = (D + VEC - 1) // VEC
    V_CHUNKS = (DV + VEC - 1) // VEC
    K_ROW = K_CHUNKS * VEC  # LDS bytes of a row
    V_ROW = V_CHUNKS * VEC
    QK_STEPS = (K_CHUNKS + STEP_CHUNKS - 1) // STEP_CHUNKS
    N_TILES = BLOCK_N // M
    DV_TILES = (V_CHUNKS + ROW_CHUNKS - 1) // ROW_CHUNKS
    D_OFFS = [min(c * VEC, DV - VEC) for c in range(V_CHUNKS)]  # of each V chunk
    # XOR swizzle period of the LDS rows: a power of two that divides the chunks of a row.
    K_SWZ = min(K_CHUNKS & -K_CHUNKS, 16)
    V_SWZ = min(V_CHUNKS & -V_CHUNKS, 16)
    # Each thread issues the same number of DMA chunks; those after the tile land after it.
    K_LOADS = (BLOCK_N * K_CHUNKS + THREADS - 1) // THREADS
    V_LOADS = (BLOCK_N * V_CHUNKS + THREADS - 1) // THREADS
    SOFT_CAP = logits_soft_cap > 0.0

    def swz(x, period):
        """XOR key of LDS row x (x < period, period > 1): x rotated left by one bit."""
        bits = period.bit_length() - 1
        if isinstance(x, int):
            return ((x << 1) | (x >> (bits - 1))) & (period - 1)
        return ((x << fx.Int32(1)) | (x >> fx.Int32(bits - 1))) & fx.Int32(period - 1)

    # LDS DMA puts lane i of a wave at base + 16 * i, so the rows have no padding: chunk
    # s of LDS row r holds chunk s ^ swz(r % period) of the K / V row. The rotation keeps
    # the rows that one K read or one V^T read takes on different LDS banks.
    @fx.struct
    class SharedStorage:
        k: fx.Array[fp8, K_LOADS * THREADS * VEC, 16]
        v: fx.Array[fp8, V_LOADS * THREADS * VEC, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def fp8_pertensor_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        q_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_batch: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_batch: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_batch: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_batch: fx.Int32,
        lse_s_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, byte_off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + byte_off)

        def gload(base, byte_off, n, ty, align=1):
            view = fx.make_view(gptr(base, byte_off, ty, align), fx.make_layout(n, 1))
            return Vec(view.load())

        def gstore(base, byte_off, vec, ty, align):
            view = fx.make_view(
                gptr(base, byte_off, ty, align), fx.make_layout(vec.numel, 1)
            )
            view.store(vec)

        def load_i32(base, idx):
            return gload(base, fx.Int64(idx) * fx.Int64(4), 1, fx.Int32, 4)[0]

        def load_f32(base, idx):
            return fx.Float32(
                gload(base, fx.Int64(idx) * fx.Int64(4), 1, fx.Float32, 4)[0]
            )

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        cuq_base = fx.Int64(ptrtoint(CuQ))
        cuk_base = fx.Int64(ptrtoint(CuK))
        sink_base = fx.Int64(ptrtoint(Sink))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.GlobalLoadAsyncLDS128b(), fp8)

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        mma_atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(M, M, MFMA_K, fp8))
        mma_atom = fx.atom_set_value(mma_atom, "scale_a", fx.Int32(UNIT_SCALE))
        mma_atom = fx.atom_set_value(mma_atom, "scale_b", fx.Int32(UNIT_SCALE))
        a_frag = fx.make_rmem_tensor(LANE_K, fp8)
        b_frag = fx.make_rmem_tensor(LANE_K, fp8)
        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def mfma(a, b, c):
            a_frag.store(Vec(a))
            b_frag.store(Vec(b))
            c_frag.store(Vec(c))
            fx.mma_atom_call(mma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans8_64b(), fp8)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(8, fp8)
            view = fx.make_view(base + fx.Int32(off), fx.make_layout(8, 1))
            fx.copy(tr_atom, view, frag)
            return Vec(frag.load())

        def join(parts):
            """One MFMA operand from its 8-byte or 16-byte parts."""
            words = []
            for part in parts:
                w = Vec(part).bitcast(fx.Int64)
                words += [w[i] for i in range_constexpr(w.numel)]
            return Vec.from_elements(words, fx.Int64).bitcast(fp8)

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups go round-robin to the 8 XCDs. The kv head steps
        # fastest in x, so one XCD keeps the K / V of few kv heads in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: the last q tiles of a sequence (the
        # most keys with a causal mask) go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        # Raw rocdl op: FlyDSL 0.5.5 has no stable API for a wave-uniform value, and the
        # LDS address of a DMA must be one.
        wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))
        lane = tid % WAVE
        # MFMA lane layout: a lane has query row (or K row, or O^T column) lane % M of
        # the M, and is lane lane // M of the GROUPS lanes that share that row.
        lr = lane % M
        g = lane // M
        l16 = lane % 16

        if const_expr(uniform):
            q_beg = fx.Int32(0)
            q_len = seqlen_q
            k_beg = fx.Int32(0)
            kv_len = seqlen_k
        else:
            q_beg = load_i32(cuq_base, batch)
            q_len = load_i32(cuq_base, batch + 1) - q_beg
            k_beg = load_i32(cuk_base, batch)
            kv_len = load_i32(cuk_base, batch + 1) - k_beg
        batch64 = fx.Int64(batch)
        head64 = fx.Int64(head)
        kv_head64 = fx.Int64(kv_head)

        q0 = q_tile * block_m
        q_row = q0 + wave * M + lr
        q_ok = q_row < q_len
        if q0 < q_len:
            # Clamped, so a row after the last one does not read after the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)
            q_off = (
                batch64 * fx.Int64(q_s_batch)
                + fx.Int64(q_tok) * fx.Int64(q_s_tok)
                + head64 * fx.Int64(q_s_head)
            )
            # QK step ks takes STEP_CHUNKS chunks of the row: lane g of a row feeds
            # chunks ks * STEP_CHUNKS + g * 2 + [0, 1]. Q feeds zeros for a chunk after
            # the row and for the first half of a last chunk that starts at D - 16; the K
            # operand reads bytes of the row there (the last chunk), which these zeros
            # multiply.
            zero64 = fx.Int64(0)
            q_frag = []
            # LDS bytes of the chunks of the lane's K operand in rows [0, M).
            k_col = []
            for ks in range_constexpr(QK_STEPS):
                q_words = []
                cols = []
                for w in range_constexpr(LANE_CHUNKS):
                    chunk = ks * STEP_CHUNKS + g * LANE_CHUNKS + w
                    whole = (ks + 1) * STEP_CHUNKS - LANE_CHUNKS + w < K_CHUNKS
                    slot = chunk
                    if const_expr(not whole):
                        slot = imin(chunk, fx.Int32(K_CHUNKS - 1))
                    d = slot * VEC
                    if const_expr(D % VEC != 0):
                        d = imin(d, fx.Int32(D - VEC))
                    q = gload(q_base, q_off + fx.Int64(d), VEC, fp8).bitcast(fx.Int64)
                    q_lo = q[0]
                    q_hi = q[1]
                    if const_expr(D % VEC != 0):
                        q_lo = (chunk == K_CHUNKS - 1).select(zero64, q_lo)
                    if const_expr(not whole):
                        in_row = chunk < K_CHUNKS
                        q_lo = in_row.select(q_lo, zero64)
                        q_hi = in_row.select(q_hi, zero64)
                    q_words += [q_lo, q_hi]
                    if const_expr(K_SWZ > 1):
                        slot = slot ^ swz(lr % K_SWZ, K_SWZ)
                    cols.append(lr * K_ROW + slot * VEC)
                q_frag.append(Vec.from_elements(q_words, fx.Int64).bitcast(fp8))
                k_col.append(cols)

            # CK's bottom-right generic mask (block_masking.hpp) for this sequence: row
            # i sees keys [i + 1 - y, min(i + x, kv_len)). Causal is left < 0, right = 0.
            if const_expr(masked):
                left = fx.Int32((window_left >= 0).select(window_left, kv_len - 1))
                right = fx.Int32((window_right >= 0).select(window_right, q_len - 1))
                mx = 1 + right + kv_len - q_len
                my = 1 + left + q_len - kv_len
                x_start = q_row - my + 1
                x_end = imin(q_row + mx, kv_len)
                q_last = imin(q0 + block_m, q_len) - 1
                kv_hi = imax(imin(q_last + mx, kv_len), fx.Int32(0))
                kv_lo = imin(imax(q0 - my + 1, fx.Int32(0)), kv_hi)
                # Keys that every row of the workgroup sees: from the window start of
                # the last row to the end of the first row.
                all_lo = imax(q_last - my + 1, fx.Int32(0))
                all_hi = imax(imin(q0 + mx, kv_len), fx.Int32(0))
            else:
                kv_hi = kv_len
                kv_lo = fx.Int32(0)
                all_lo = fx.Int32(0)
                all_hi = kv_len
            tile_lo = kv_lo // BLOCK_N
            tile_hi = (kv_hi + BLOCK_N - 1) // BLOCK_N
            # Key tiles [whole_lo, whole_hi) are inside those keys and need no mask. The
            # tiles on a mask edge (before them, then after them) run first.
            whole_lo = imin(imax((all_lo + BLOCK_N - 1) // BLOCK_N, tile_lo), tile_hi)
            whole_hi = imax(imin(all_hi // BLOCK_N, tile_hi), whole_lo)
            n_tiles = tile_hi - tile_lo
            n_whole = whole_hi - whole_lo
            n_edge = n_tiles - n_whole
            n_before = whole_lo - tile_lo

            def edge_tile(step):
                """Key tile of a step of the loop over the tiles on a mask edge."""
                return fx.Int32(
                    (step < n_before).select(tile_lo + step, whole_hi + step - n_before)
                )

            def kv_chunks(base, strides, chunks, period, dim, loads):
                """The DMA chunks of a thread for one K or V tile: for each, the row of the
                tile and the address of the chunk in that row of key tile 0."""
                s_batch, s_tok, s_head = strides
                seq = (
                    base
                    + batch64 * fx.Int64(s_batch)
                    + kv_head64 * fx.Int64(s_head)
                    + fx.Int64(k_beg) * fx.Int64(s_tok)
                )
                out = []
                for i in range_constexpr(loads):
                    c = tid + i * THREADS
                    r = c // chunks
                    slot = c % chunks
                    if const_expr(period > 1):
                        slot = slot ^ swz(r % period, period)
                    col = slot * VEC
                    if const_expr(dim % VEC != 0):
                        col = imin(col, fx.Int32(dim - VEC))
                    # A chunk after the tile (the last thread loads) repeats its last row.
                    r = imin(r, fx.Int32(BLOCK_N - 1))
                    out.append((r, seq + fx.Int64(col) + fx.Int64(r) * fx.Int64(s_tok)))
                return s_tok, out

            def issue_kv(lds_buf, plan, kv0, whole):
                """Async DMA of one K or V tile to LDS. On a whole tile every key exists.
                Else a row after kv_len repeats the last key: finite data, which the mask
                and P = 0 discard."""
                s_tok, chunks = plan
                for i in range_constexpr(len(chunks)):
                    r, row_addr = chunks[i]
                    if const_expr(whole):
                        key = kv0
                    else:
                        key = imax(imin(kv0 + r, kv_len - 1), fx.Int32(0)) - r
                    addr = row_addr + fx.Int64(key) * fx.Int64(s_tok)
                    src = fx.make_view(
                        gptr(addr, fx.Int64(0), fp8, 1), fx.make_layout(VEC, 1)
                    )
                    dst = fx.make_view(
                        lds_buf + fx.Int32((wave_u * WAVE + i * THREADS) * VEC),
                        fx.make_layout(VEC, 1),
                    )
                    fx.copy_atom_call(dma_atom, src, dst)
                # Raw rocdl op: FlyDSL 0.5.5 has no stable API to mark a group of LDS DMA;
                # wait_asyncmark(n) waits for all the groups but the last n.
                rocdl.asyncmark()

            k_plan = kv_chunks(
                k_base, (k_s_batch, k_s_tok, k_s_head), K_CHUNKS, K_SWZ, D, K_LOADS
            )
            v_plan = kv_chunks(
                v_base, (v_s_batch, v_s_tok, v_s_head), V_CHUNKS, V_SWZ, DV, V_LOADS
            )

            def wave_barrier():
                # Raw s_barrier: gpu.barrier waits vmcnt(0) first, which also waits for the
                # K / V DMA in flight. The sched_barriers keep the LDS reads, and the MFMAs
                # that wait for them, on their side: a read that is still in flight when
                # the wave passes the barrier can see the next DMA of another wave.
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            def acc_key(e):
                """Key, in the MFMA_K keys of a PV MFMA, of byte e of the lane's P
                operand: the order of the S^T accumulators of the lane."""
                return (e // ACC) * M + ((e % ACC) // 4) * (4 * GROUPS) + e % 4

            # ds_read_b64_tr_b8 in a group of 16 lanes: lane l16 gives the address of row
            # l16 // 2 of 8 rows, bytes 8 * (l16 % 2) + [0..7] of a chunk, and receives
            # byte l16 of the 8 rows. Read c is bytes c * 8 + [0..7] of the PV operand:
            # keys acc_key(c * 8 + [0..7]) + g * 4, so the lane's row is key
            # acc_key(c * 8) + v_key.
            assert all(
                acc_key(c * 8 + r) == acc_key(c * 8) + acc_key(r)
                for c in range(LANE_K // 8)
                for r in range(8)
            )
            v_key = (l16 // 8) * acc_key(4) + g * 4 + (l16 // 2) % 4
            v_col = []  # LDS byte of read 0 of the lane's V^T operand of O^T tile dt
            for dt in range_constexpr(DV_TILES):
                # The lane's column of the tile is in V chunk dt * ROW_CHUNKS + lr // 16.
                # A chunk after the row reads the last one: finite, and not stored.
                slot = dt * ROW_CHUNKS + lr // 16
                if const_expr((dt + 1) * ROW_CHUNKS > V_CHUNKS):
                    slot = imin(slot, fx.Int32(V_CHUNKS - 1))
                if const_expr(V_SWZ > 1):
                    slot = slot ^ swz(v_key % V_SWZ, V_SWZ)
                v_col.append(v_key * V_ROW + slot * VEC + (l16 % 2) * 8)

            def hsum(v):
                """Sum of the elements of a vector, by pairs."""
                parts = [v[i] for i in range_constexpr(v.numel)]
                while const_expr(len(parts) > 1):
                    parts = [
                        parts[i] + parts[i + 1]
                        for i in range_constexpr(0, len(parts), 2)
                    ]
                return parts[0]

            def row_reduce(v, op):
                """Combine v over the GROUPS lanes of a query row."""
                sh = M
                while const_expr(sh < WAVE):
                    v = op(v, v.shuffle_xor(fx.Int32(sh), width))
                    sh *= 2
                return v

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
            scale = (
                fx.Float32(softmax_scale)
                * load_f32(fx.Int64(ptrtoint(QDescale)), 0)
                * load_f32(fx.Int64(ptrtoint(KDescale)), 0)
            )
            c_scale = Vec.from_elements(
                [scale * fx.Float32(LOG2E)], fx.Float32
            ).broadcast_to(ACC)
            c_shift = fx.Float32(float(P_SHIFT))
            width = fx.Int32(WAVE)

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running maximum starts at it and l at exp(0) (in one lane of those that
            # share a row). A -inf sink drops out at the first rescale.
            if const_expr(has_sink):
                m_init = load_f32(sink_base, head) * fx.Float32(LOG2E)
                l_init = fx.Float32((g == 0).select(fx.Float32(2.0**P_SHIFT), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            # No key tile (kv_len can be 0): nothing to load, the loops do not run.
            if n_tiles > 0:
                first = fx.Int32((n_edge > 0).select(edge_tile(fx.Int32(0)), whole_lo))
                issue_kv(k_lds, k_plan, first * BLOCK_N, False)

            def tile_step(state, kv0, kv_next, with_mask):
                """One key tile. ``with_mask`` is False on a whole tile, whose next tile
                (``kv_next``) is whole too."""
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(DV_TILES)]

                # K(t) is in LDS for every wave, and every wave is done with V(t - 1).
                rocdl.wait_asyncmark(0)
                wave_barrier()
                issue_kv(v_lds, v_plan, kv0, not with_mask)

                # S^T tile j: element i of the lane's result is key
                # kv0 + j * M + acc_key(i) + g * 4 of q_row. The scores stay one vector,
                # in the registers of the MFMA result.
                x = []
                for j in range_constexpr(N_TILES):
                    s = zero_acc
                    for ks in range_constexpr(QK_STEPS):
                        k_a = join(
                            [
                                lds_load(k_lds, j * M * K_ROW + k_col[ks][w], VEC)
                                for w in range_constexpr(LANE_CHUNKS)
                            ]
                        )
                        s = mfma(k_a, q_frag[ks], s)
                    if const_expr(SOFT_CAP):
                        z = [
                            fx.Float32(logits_soft_cap * LOG2E)
                            * fx.tanh(
                                s[i] * (scale * fx.Float32(1.0 / logits_soft_cap))
                            )
                            for i in range_constexpr(ACC)
                        ]
                        xv = Vec.from_elements(z, fx.Float32)
                    else:
                        xv = s * c_scale
                    if const_expr(with_mask):
                        xl = []
                        for i in range_constexpr(ACC):
                            key = kv0 + g * 4 + (j * M + acc_key(i))
                            if const_expr(masked):
                                vis = (key >= x_start) & (key < x_end)
                            else:
                                vis = key < kv_len
                            xl.append(fx.Float32(vis.select(xv[i], neg_inf)))
                        xv = Vec.from_elements(xl, fx.Float32)
                    x.append(xv)

                # Every wave is done with K(t): K(t + 1) lands during the softmax and PV.
                wave_barrier()
                issue_kv(k_lds, k_plan, kv_next, not with_mask)

                maxv = x[0]
                for j in range_constexpr(N_TILES - 1):
                    maxv = maxv.maximumf(x[j + 1])
                tops = [maxv[i] for i in range_constexpr(ACC)]
                while const_expr(len(tops) > 1):
                    tops = [
                        tops[i].maximumf(tops[i + 1])
                        for i in range_constexpr(0, len(tops), 2)
                    ]
                row_max = row_reduce(tops[0], lambda a, b: a.maximumf(b))
                m_new = m_old.maximumf(row_max)
                if const_expr(with_mask):
                    # Every score of the row so far can be masked.
                    m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                else:
                    m_use = m_new
                alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))

                m_p = Vec.from_elements([m_use - c_shift], fx.Float32).broadcast_to(ACC)
                p = [Vec(fx.exp2(xv - m_p, fastmath="afn")) for xv in x]
                # Row sum by pairs, with no chain of adds.
                sums = p
                while const_expr(len(sums) > 1):
                    sums = [
                        sums[i] + sums[i + 1] for i in range_constexpr(0, len(sums), 2)
                    ]
                l_new = l_old * alpha + hsum(sums[0])
                alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)

                # The P operand of PV MFMA kk: the scores of its MFMA_K keys, in the
                # order of the lane's S^T accumulators.
                p_b = []
                for kk in range_constexpr(PV_STEPS):
                    tiles = p[kk * (MFMA_K // M) : (kk + 1) * (MFMA_K // M)]
                    p_b.append(
                        Vec.from_elements(
                            [pv[i] for pv in tiles for i in range_constexpr(ACC)],
                            fx.Float32,
                        ).to(fp8)
                    )

                # V(t) is in LDS for every wave; K(t + 1) can still be in flight.
                rocdl.wait_asyncmark(1)
                wave_barrier()

                for dt in range_constexpr(DV_TILES):
                    o = o_acc[dt] * alpha_acc
                    for kk in range_constexpr(PV_STEPS):
                        v_a = join(
                            [
                                lds_load_tr(
                                    v_lds,
                                    (kk * MFMA_K + acc_key(c * 8)) * V_ROW + v_col[dt],
                                )
                                for c in range_constexpr(LANE_K // 8)
                            ]
                        )
                        o = mfma(v_a, p_b[kk], o)
                    o_acc[dt] = o

                return [m_new, l_new] + o_acc

            init = [m_init, l_init] + [zero_acc for _ in range_constexpr(DV_TILES)]
            for step, state in range(fx.Int32(0), n_edge, fx.Int32(1), init=init):
                step = fx.Int32(step)
                # The K of the next step: the next edge tile, then the first whole tile.
                # With no tile after it, the last step loads its K again: no branch.
                after = fx.Int32((n_whole > 0).select(whole_lo, edge_tile(step)))
                nxt = fx.Int32((step + 1 < n_edge).select(edge_tile(step + 1), after))
                mid = yield tile_step(
                    state, edge_tile(step) * BLOCK_N, nxt * BLOCK_N, True
                )
            init_whole = [mid[i] for i in range_constexpr(len(init))]
            for step, state in range(
                fx.Int32(0), n_whole, fx.Int32(1), init=init_whole
            ):
                step = fx.Int32(step)
                nxt = whole_lo + imin(step + 1, n_whole - 1)
                results = yield tile_step(
                    state, (whole_lo + step) * BLOCK_N, nxt * BLOCK_N, False
                )

            # The K load that the last step issued is still in flight.
            rocdl.wait_asyncmark(0)
            m_fin = fx.Float32(results[0])
            l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
            l_pos = l_sum > f_zero
            v_descale = load_f32(fx.Int64(ptrtoint(VDescale)), 0)
            inv = fx.Float32(l_pos.select(v_descale / l_sum, f_zero))
            inv_acc = Vec.from_elements([inv], fx.Float32).broadcast_to(ACC)

            o_off = (
                batch64 * fx.Int64(o_s_batch)
                + fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok)
                + head64 * fx.Int64(o_s_head)
            )
            if q_ok:
                for dt in range_constexpr(DV_TILES):
                    out = (Vec(results[2 + dt]) * inv_acc).to(fx.BFloat16)
                    # Elements b * 4 + [0..3] of the lane are columns
                    # acc_key(b * 4) + g * 4 + [0..3] of the O^T tile.
                    for b in range_constexpr(ACC // 4):
                        chunk = dt * ROW_CHUNKS + acc_key(b * 4) // VEC
                        if const_expr(chunk < V_CHUNKS):
                            col = g * 4 + acc_key(b * 4) % VEC
                            part = Vec.from_elements(
                                [out[b * 4 + i] for i in range_constexpr(4)],
                                fx.BFloat16,
                            )
                            d_o = (o_off + fx.Int64(col + D_OFFS[chunk])) * fx.Int64(2)
                            if const_expr(
                                chunk > 0 and D_OFFS[chunk] < D_OFFS[chunk - 1] + VEC
                            ):
                                # The first half of this chunk repeats the chunk before.
                                if col >= 8:
                                    gstore(o_base, d_o, part, fx.BFloat16, 2)
                            else:
                                gstore(o_base, d_o, part, fx.BFloat16, 2)
                if const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
                    if g == 0:
                        l_safe = fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                        lse = fx.Float32(
                            l_pos.select(
                                (m_fin + fx.log2(l_safe) - c_shift) * fx.Float32(LN2),
                                neg_inf,
                            )
                        )
                        lse_off = (
                            batch64 * fx.Int64(lse_s_batch)
                            + head64 * fx.Int64(lse_s_head)
                            + fx.Int64(q_beg + q_row)
                        )
                        gstore(
                            lse_base,
                            lse_off * fx.Int64(4),
                            Vec.from_elements([lse], fx.Float32),
                            fx.Float32,
                            4,
                        )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        q_s_batch: fx.Int32,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_batch: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_batch: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_batch: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_batch: fx.Int32,
        lse_s_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        fp8_pertensor_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            CuQ,
            CuK,
            Sink,
            QDescale,
            KDescale,
            VDescale,
            q_s_batch,
            q_s_tok,
            q_s_head,
            k_s_batch,
            k_s_tok,
            k_s_head,
            v_s_batch,
            v_s_tok,
            v_s_head,
            o_s_batch,
            o_s_tok,
            o_s_head,
            lse_s_batch,
            lse_s_head,
            seqlen_q,
            seqlen_k,
            window_left,
            window_right,
            num_q_tiles,
        ).launch(
            grid=(num_heads, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
