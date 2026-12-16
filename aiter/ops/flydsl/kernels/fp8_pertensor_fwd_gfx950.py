# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL fp8 flash-attention forward for gfx950 (e4m3fn Q / K / V, bf16 output).

The gfx950 varlen dispatcher uses this kernel for FP8 calls outside the
specialized ASM path. It follows CK's arithmetic:

  * ``q_descale * k_descale`` scales the logits, ``v_descale`` scales the output; a
    descale is one value or one for each (batch, kv head);
  * the probabilities go to fp8 for the second GEMM.

Layouts: packed ``[total, heads, head_dim]`` with ``cu_seqlens`` (``uniform`` is
False), with or without padding rows between the sequences (``StartQ`` / ``StartK``)
and with K / V in pages behind a block table; or batches
``[batch, seqlen, heads, head_dim]`` of one length or with a length for each batch.
A head dim is 16 or more (the wrapper pads a smaller one).

Options, with CK's rules: the bottom-right causal mask and sliding windows of each
sequence, sink tokens left of a left window, the tanh or softsign logits soft cap, a
learned sink logit for each head, an fp32 bias for each (row, key) or ALiBi slopes,
dropout with the bytes of CK's Philox generator, LSE (natural log). CK has no kernel
for a soft cap with a bias or with ALiBi: here the cap comes first.

Design:

  * one workgroup is 4 waves, 64 or 128 query rows (``block_m``) of one (batch, head);
    a wave owns 16 or 32 rows;
  * for each tile of 64, 128 or 256 keys, the K and V rows go to LDS by async DMA (one buffer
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

from .tensor_shim import ptr_buf_tensor

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
DEFAULT_BLOCK_N = 128
# v_mfma_scale_f32_16x16x128_f8f6f4 and v_mfma_scale_f32_32x32x64_f8f6f4: a lane feeds
# LANE_K bytes of A and of B. With fp8 operands one wave does 2390 MAC/ns with either
# and 1170 with v_mfma_f32_16x16x32_fp8_fp8.
LANE_K = 32
UNIT_SCALE = 0x7F7F7F7F  # E8M0 exponent 127 (2^0) for each block of an operand
VEC = 16  # bytes of one K / V chunk: a global_load_lds_dwordx4 moves one for each lane
LANE_CHUNKS = LANE_K // VEC  # chunks of an operand in one lane
# Limit the scaled probability to 256 (E4M3 supports up to 448). Delayed
# rescaling uses part of this exponent range for drift in the row maximum.
# The row sum has the same scale, which cancels in O / l.
P_SHIFT = 8
LDS_BYTES = 160 * 1024  # of a workgroup on gfx950
# Dropout: the random bytes of a key tile for the 64 query rows of a workgroup, as rows
# of 16 bytes (16 query rows) for the transposed read.
RNG_BYTES = (THREADS // 4) * DEFAULT_BLOCK_N


def lds_bytes(
    head_dim: int,
    head_dim_v: int,
    dropout: bool = False,
    block_n: int = DEFAULT_BLOCK_N,
) -> int:
    """LDS of a workgroup: the K and V rows of a key tile, in whole DMA loads (a load
    is one 16-byte chunk for each thread), and the dropout bytes."""

    def rows(dim):
        chunks = (dim + VEC - 1) // VEC
        return (block_n * chunks + THREADS - 1) // THREADS * THREADS * VEC

    return rows(head_dim) + rows(head_dim_v) + (RNG_BYTES if dropout else 0)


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
    cu_q: bool | None = None,
    cu_k: bool | None = None,
    sink_tokens: bool = False,
    bias: str = "",
    page_size: int = 0,
    dropout: bool = False,
    has_randval: bool = False,
    softsign: bool = False,
    kv_load: str = "global",
    block_n: int = DEFAULT_BLOCK_N,
    rescale_margin: int = 0,
):
    """Launcher of the kernel for one configuration.

    ``softmax_scale`` does not include the descales. ``uniform`` selects the batched
    layout: the rows of a sequence start at row 0 of its batch. ``cu_q`` / ``cu_k``:
    the lengths of a sequence come from ``CuQ`` / ``CuK`` (always in the packed
    layout), else every sequence has ``seqlen_q`` queries / ``seqlen_k`` keys.
    ``block_m`` is the query rows of a workgroup, 64 or 128. ``sink_tokens``: the
    first ``sink_size`` keys stay visible left of a left window. ``bias`` is
    "elementwise" (fp32 ``[rows, keys]``), "alibi" (bottom-right form) or
    "alibi_vertical" (CK's form with a causal mask). ``page_size`` > 0: K / V are
    pages ``[blocks, page_size, heads, dim]`` that ``BlockTable`` maps for each
    sequence. ``dropout`` drops probabilities with CK's Philox bytes and
    ``has_randval`` stores those bytes. ``softsign``: the soft cap is
    ``x / (1 + |x| / cap)``, not tanh.
    """
    # Reserve exponent headroom for skipping small online-max updates.
    # Even at the largest allowed drift the scaled P stays <= 2**8.
    assert 0 <= rescale_margin <= 4
    shift = P_SHIFT - rescale_margin
    D = head_dim
    DV = head_dim_v
    GROUP = num_heads // num_kv_heads
    fp8 = fx.Float8E4M3FN
    assert D >= VEC and DV >= VEC
    cu_q = (not uniform) if cu_q is None else cu_q
    cu_k = (not uniform) if cu_k is None else cu_k
    assert uniform or (cu_q and cu_k)
    assert bias in ("", "elementwise", "alibi", "alibi_vertical")
    assert masked or not sink_tokens
    assert dropout or not has_randval
    PAGED = page_size > 0
    assert kv_load in ("global", "buffer")
    if kv_load == "buffer":
        assert not PAGED and not dropout and block_m == 128 and D % 16 == DV % 16 == 0
    # With 32 query rows per wave the PV MFMA consumes 64 keys. One
    # such step halves the live scores and the LDS footprint at HD256.
    BLOCK_N = block_n
    assert BLOCK_N in (64, 128, 256) and (not dropout or BLOCK_N == DEFAULT_BLOCK_N)
    # A key tile is inside one page: one block-table entry for a tile.
    PAGE_TILE = PAGED and page_size % BLOCK_N == 0
    M = block_m // NUM_WAVES  # query rows of a wave, and keys of an S^T tile
    assert M in (16, 32)
    GROUPS = WAVE // M  # lanes that hold one query row
    MFMA_K = LANE_K * GROUPS  # 128 for 16 rows, 64 for 32 rows
    ACC = M * M // WAVE  # f32 results of an MFMA in one lane
    STEP_CHUNKS = MFMA_K // VEC  # chunks of a K row that one QK MFMA takes
    assert BLOCK_N % MFMA_K == 0
    PV_STEPS = BLOCK_N // MFMA_K  # PV MFMAs of an O^T tile for one key tile
    ROW_CHUNKS = M // VEC  # V chunks (16 head-dim columns) of an O^T tile
    # 16-byte chunks of a K / V row. When the head dim is not a multiple of 16 the last
    # chunk is bytes [dim - 16, dim): its first half repeats the chunk before it.
    K_CHUNKS = (D + VEC - 1) // VEC
    V_CHUNKS = (DV + VEC - 1) // VEC
    K_ROW = K_CHUNKS * VEC  # LDS bytes of a row
    V_ROW = V_CHUNKS * VEC
    K_OV = K_ROW - D  # leading bytes of the last chunk that repeat the chunk before
    V_OV = V_ROW - DV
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
    # Dropout: a pair of waves (32 query rows) shares its Philox outputs in LDS.
    assert M == 16 or not dropout
    assert lds_bytes(D, DV, dropout, BLOCK_N) <= LDS_BYTES

    def swz(x, period):
        """XOR key of LDS row x (x < period, period > 1): x rotated left by one bit."""
        bits = period.bit_length() - 1
        if isinstance(x, int):
            return ((x << 1) | (x >> (bits - 1))) & (period - 1)
        return ((x << fx.Int32(1)) | (x >> fx.Int32(bits - 1))) & fx.Int32(period - 1)

    # LDS DMA puts lane i of a wave at base + 16 * i, so the rows have no padding: chunk
    # s of LDS row r holds chunk s ^ swz(r % period) of the K / V row. The rotation keeps
    # the rows that one K read or one V^T read takes on different LDS banks.
    if dropout:

        @fx.struct
        class SharedStorage:
            k: fx.Array[fp8, K_LOADS * THREADS * VEC, 16]
            v: fx.Array[fp8, V_LOADS * THREADS * VEC, 16]
            rng: fx.Array[fp8, RNG_BYTES, 16]

    else:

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
        StartQ: fx.Pointer,
        StartK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        Bias: fx.Pointer,
        BlockTable: fx.Pointer,
        Randval: fx.Pointer,
        Rng: fx.Pointer,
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
        d_s_batch: fx.Int32,
        d_s_head: fx.Int32,
        bias_s_batch: fx.Int32,
        bias_s_row: fx.Int32,
        bias_cols: fx.Int32,
        bt_s_batch: fx.Int32,
        rv_s_batch: fx.Int32,
        rv_s_head: fx.Int32,
        rv_s_row: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        sink_size: fx.Int32,
        drop_thr: fx.Int32,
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
        bias_base = fx.Int64(ptrtoint(Bias))
        bt_base = fx.Int64(ptrtoint(BlockTable))
        rv_base = fx.Int64(ptrtoint(Randval))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr
        if const_expr(dropout):
            rng_lds = lds.rng.ptr

        if const_expr(kv_load == "buffer"):
            dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), fp8)
        else:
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

        # The rows of a sequence: first physical row (StartQ / StartK are the cumulative
        # lengths, or the row offsets of padded sequences) and logical length.
        if const_expr(uniform):
            q_beg = fx.Int32(0)
        else:
            q_beg = load_i32(fx.Int64(ptrtoint(StartQ)), batch)
        if const_expr(uniform or PAGED):
            k_beg = fx.Int32(0)
        else:
            k_beg = load_i32(fx.Int64(ptrtoint(StartK)), batch)
        if const_expr(cu_q):
            q_len = load_i32(cuq_base, batch + 1) - load_i32(cuq_base, batch)
        else:
            q_len = seqlen_q
        if const_expr(cu_k):
            kv_len = load_i32(cuk_base, batch + 1) - load_i32(cuk_base, batch)
        else:
            kv_len = seqlen_k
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
            # the row and for the first bytes of a last chunk that starts at D - 16; the K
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
                    if const_expr(K_OV > 0):
                        # The first K_OV bytes of the last chunk are in the chunk before.
                        last = chunk == K_CHUNKS - 1
                        if const_expr(K_OV >= 8):
                            q_lo = last.select(zero64, q_lo)
                        else:
                            q_lo = last.select(q_lo & fx.Int64(-1 << (8 * K_OV)), q_lo)
                        if const_expr(K_OV > 8):
                            q_hi = last.select(
                                q_hi & fx.Int64(-1 << (8 * (K_OV - 8))), q_hi
                            )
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
                if const_expr(sink_tokens):
                    # CK's IsOutOfSinkBound: a key before sink_size is visible to a row
                    # that has a left bound (my < q_len) and is before kv_len, up to
                    # the right bound of the row.
                    has_left = my < q_len
                    sink_end = fx.Int32(
                        (has_left & (q_row < kv_len)).select(sink_size, fx.Int32(0))
                    )
                    sink_hi = fx.Int32(
                        (has_left & (q0 < kv_len)).select(
                            imin(sink_size, kv_hi), fx.Int32(0)
                        )
                    )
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
            n_whole = whole_hi - whole_lo
            n_before = whole_lo - tile_lo
            n_edge = tile_hi - tile_lo - n_whole
            if const_expr(sink_tokens):
                # The tiles of the sink tokens that are before the window run first.
                n_sink = imin((sink_hi + BLOCK_N - 1) // BLOCK_N, tile_lo)
                n_edge = n_edge + n_sink
            n_tiles = n_edge + n_whole

            def edge_tile(step):
                """Key tile of a step of the loop over the tiles on a mask edge."""
                if const_expr(sink_tokens):
                    in_sink = step < n_sink
                    step = step - n_sink
                tile = fx.Int32(
                    (step < n_before).select(tile_lo + step, whole_hi + step - n_before)
                )
                if const_expr(sink_tokens):
                    tile = fx.Int32(in_sink.select(step + n_sink, tile))
                return tile

            def kv_chunks(base, strides, chunks, period, dim, loads):
                """The DMA chunks of a thread for one K or V tile: for each, the row of the
                tile and the address of the chunk in that row of key tile 0."""
                s_batch, s_tok, s_head = strides
                seq = base + kv_head64 * fx.Int64(s_head)
                if const_expr(not PAGED):
                    seq = (
                        seq
                        + batch64 * fx.Int64(s_batch)
                        + fx.Int64(k_beg) * fx.Int64(s_tok)
                    )
                if const_expr(kv_load == "buffer"):
                    # A per-head descriptor zero-fills the tail of each
                    # sequence. The tile offset is common to all lanes.
                    view = ptr_buf_tensor(
                        seq,
                        fp8,
                        unit_elems=VEC,
                        num_records_bytes=fx.Int32(kv_len * s_tok),
                    )
                out = []
                for i in range_constexpr(loads):
                    c = tid + i * THREADS
                    r = c // chunks
                    slot = c % chunks
                    if const_expr(period > 1):
                        slot = slot ^ swz(r % period, period)
                    if const_expr(kv_load == "buffer"):
                        out.append(
                            (r, fx.slice(view, (r * (s_tok // VEC) + slot, None)))
                        )
                    else:
                        col = slot * VEC
                        if const_expr(dim % VEC != 0):
                            col = imin(col, fx.Int32(dim - VEC))
                        # A chunk after the tile repeats its last row.
                        r = imin(r, fx.Int32(BLOCK_N - 1))
                        out.append(
                            (r, seq + fx.Int64(col) + fx.Int64(r) * fx.Int64(s_tok))
                        )
                return s_tok, s_batch, out

            def tile_key(r, kv0, whole):
                """Key of row 0 of a tile for the chunk of row r. On a whole tile every key
                exists. Else a row after kv_len repeats the last key: finite data, which
                the mask and P = 0 discard."""
                if const_expr(whole):
                    return kv0
                return imax(imin(kv0 + r, kv_len - 1), fx.Int32(0)) - r

            def page_offs(plan, kv0, whole):
                """Paged K / V: for each DMA chunk of a tile, the offset of the page of
                its key less the offset of that key in a sequence without pages."""
                s_tok, s_blk, chunks = plan
                bt_row = batch * bt_s_batch

                def page_off(idx):
                    return fx.Int64(load_i32(bt_base, bt_row + idx)) * fx.Int64(
                        s_blk
                    ) - fx.Int64(idx * page_size) * fx.Int64(s_tok)

                out = []
                if const_expr(PAGE_TILE):
                    one = page_off(kv0 // page_size)
                    out = [one for _ in range_constexpr(len(chunks))]
                elif const_expr(PAGED):
                    for i in range_constexpr(len(chunks)):
                        r = chunks[i][0]
                        out.append(page_off((tile_key(r, kv0, whole) + r) // page_size))
                return out

            def issue_kv(lds_buf, plan, kv0, whole, pages):
                """Async DMA of one K or V tile to LDS."""
                s_tok, _, chunks = plan
                for i in range_constexpr(len(chunks)):
                    r, row_addr = chunks[i]
                    dst = fx.make_view(
                        lds_buf + fx.Int32((wave_u * WAVE + i * THREADS) * VEC),
                        fx.make_layout(VEC, 1),
                    )
                    if const_expr(kv_load == "buffer"):
                        fx.copy(dma_atom, row_addr, dst, soffset=fx.Int32(kv0 * s_tok))
                    else:
                        key = tile_key(r, kv0, whole)
                        addr = row_addr + fx.Int64(key) * fx.Int64(s_tok)
                        if const_expr(PAGED):
                            addr = addr + pages[i]
                        src = fx.make_view(
                            gptr(addr, fx.Int64(0), fp8, 1), fx.make_layout(VEC, 1)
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
            # A descale is one value, or one for each (batch, kv head) with strides.
            d_idx = batch * d_s_batch + kv_head * d_s_head
            scale = (
                fx.Float32(softmax_scale)
                * load_f32(fx.Int64(ptrtoint(QDescale)), d_idx)
                * load_f32(fx.Int64(ptrtoint(KDescale)), d_idx)
            )
            c_scale = Vec.from_elements(
                [scale * fx.Float32(LOG2E)], fx.Float32
            ).broadcast_to(ACC)
            c_shift = fx.Float32(float(shift))
            width = fx.Int32(WAVE)
            if const_expr(SOFT_CAP and softsign):
                c_one = Vec.filled(ACC, 1.0, fx.Float32)
                c_cap_rcp = Vec.from_elements(
                    [scale * fx.Float32(1.0 / logits_soft_cap)], fx.Float32
                ).broadcast_to(ACC)

            def lane_keys(kv0, j):
                """Keys of the lane's ACC scores of S^T tile j, in groups of 4 keys."""
                return [
                    kv0 + g * 4 + (j * M + acc_key(b * 4))
                    for b in range_constexpr(ACC // 4)
                ]

            if const_expr(bias == "elementwise"):
                # Row of the bias: the physical row of the query, or the row in the
                # sequence when every batch shares one [seqlen_q, seqlen_k] bias.
                bias_row = fx.Int64(q_tok) * fx.Int64(bias_s_row)
                c_log2e = Vec.filled(ACC, LOG2E, fx.Float32)

                def bias_tile(kv0, with_mask):
                    """The bias of the lane's scores of one key tile. On an edge tile a
                    key can be after the last column: it reads the last one (masked)."""
                    out = []
                    for j in range_constexpr(N_TILES):
                        vals = []
                        for key in lane_keys(kv0, j):
                            if const_expr(with_mask):
                                for i in range_constexpr(4):
                                    col = imin(key + i, bias_cols - 1)
                                    off = (bias_row + fx.Int64(col)) * fx.Int64(4)
                                    vals.append(
                                        gload(bias_base, off, 1, fx.Float32, 4)[0]
                                    )
                            else:
                                off = (bias_row + fx.Int64(key)) * fx.Int64(4)
                                four = gload(bias_base, off, 4, fx.Float32, 4)
                                vals += [four[i] for i in range_constexpr(4)]
                        out.append(Vec.from_elements(vals, fx.Float32))
                    return out

            if const_expr(bias in ("alibi", "alibi_vertical")):
                # CK's ALiBi (block_position_encoding.hpp): slope * key with a causal
                # mask, else -slope * |key - (row + kv_len - q_len)|.
                slope = load_f32(bias_base, batch * bias_s_batch + head) * fx.Float32(
                    LOG2E
                )
                c_slope = Vec.from_elements([slope], fx.Float32).broadcast_to(ACC)
                c_zero_key = Vec.from_elements(
                    [fx.Float32(q_row + kv_len - q_len)], fx.Float32
                ).broadcast_to(ACC)

                def alibi_tile(xv, kv0, j):
                    key0 = fx.Float32(kv0 + g * 4)
                    keys = Vec.from_elements(
                        [
                            key0 + fx.Float32(float(j * M + acc_key(i)))
                            for i in range_constexpr(ACC)
                        ],
                        fx.Float32,
                    )
                    if const_expr(bias == "alibi_vertical"):
                        return xv + c_slope * keys
                    return xv - c_slope * fx.absf(keys - c_zero_key)

            if const_expr(dropout):
                # CK's dropout (block_dropout.hpp RunOnTilePerElement): the byte of row m
                # and key n of a sequence is byte 8 * ((m / 16) % 2) + m % 8 of the 16
                # bytes of the 7-round Philox 4x32 with key seed and counter
                # (offset + 64 * (batch * heads + head) + lane, m / 32, n / 32), where
                # lane = n % 32 + 32 * ((m / 8) % 2). Unsigned types: the products and
                # the shifts are of unsigned words.
                #
                # One output is the bytes of a key for 16 rows: 8 rows of each wave of
                # a pair (m / 32 is the pair, (m / 16) % 2 the wave). A lane computes
                # two outputs for a key tile, and the pair shares them in LDS, where a
                # row of 16 bytes is the bytes of one key for the 16 rows of a wave.
                # The transposed read then gives a lane the bytes of its row for 8 keys.
                u32 = fx.Uint32
                u64 = fx.Uint64
                rng_base = fx.Int64(ptrtoint(Rng))
                seed = u64(gload(rng_base, fx.Int64(0), 1, fx.Int64, 8)[0])
                # This wave computes the outputs of the rows with (m / 8) % 2 = its
                # parity in the pair, for the lane's key group g, keys
                # g * 4 + ph_j * 16 + ph_i + [0, 1] of the tile.
                ph_s = wave % 2
                ph_i = (l16 // 8) * 2
                ph_j = l16 % 8
                ph_off = u64(gload(rng_base, fx.Int64(8), 1, fx.Int64, 8)[0]) + u64(
                    (batch * num_heads + head) * WAVE + ph_s * 32
                )
                ph_keys = [
                    (
                        u32(seed) + u32((r * 0x9E3779B9) & 0xFFFFFFFF),
                        u32(seed >> 32) + u32((r * 0xBB67AE85) & 0xFFFFFFFF),
                    )
                    for r in range_constexpr(7)
                ]
                ph_row = u32(q_row >> 5)
                # LDS of the pair: [wave of the pair][g * 4 + i][j] rows of 16 bytes.
                rng_pair = (wave // 2) * (RNG_BYTES // 2)
                rng_put = rng_pair + ((g * 4 + ph_i) * 8 + ph_j) * 16 + ph_s * 8
                rng_get = (
                    rng_pair
                    + (wave % 2) * (RNG_BYTES // 4)
                    + (g * 4 * 8 + l16 // 2) * 16
                    + (l16 % 2) * 8
                )

                def mulhilo(a, b):
                    prod = u64(b) * u64(a)
                    return u32(prod), u32(prod >> 32)

                def philox(key):
                    """The 4 words of the output for one key."""
                    ctr = ph_off + u64(key & 31)
                    c = [u32(ctr), u32(ctr >> 32), ph_row, u32(key >> 5)]
                    for r in range_constexpr(7):
                        lo0, hi0 = mulhilo(0xD2511F53, c[0])
                        lo1, hi1 = mulhilo(0xCD9E8D57, c[2])
                        c = [
                            hi1 ^ c[1] ^ ph_keys[r][0],
                            lo1,
                            hi0 ^ c[3] ^ ph_keys[r][1],
                            lo0,
                        ]
                    return c

                def rng_fill(kv0):
                    """The lane's two outputs of the key tile, to LDS."""
                    for n in range_constexpr(2):
                        c = philox(kv0 + g * 4 + ph_j * 16 + ph_i + n)
                        for half in range_constexpr(2):
                            words = Vec.from_elements(
                                [fx.Int32(c[half * 2]), fx.Int32(c[half * 2 + 1])],
                                fx.Int32,
                            )
                            fx.make_view(
                                rng_lds
                                + (rng_put + (half * (RNG_BYTES // 4) + n * 8 * 16)),
                                fx.make_layout(8, 1),
                            ).store(words.bitcast(fp8))

                def rng_bytes():
                    """bytes[j][i]: the random byte of the lane's row for score i of
                    S^T tile j."""
                    reads = [
                        lds_load_tr(rng_lds, rng_get + i * 8 * 16).bitcast(fx.Int32)
                        for i in range_constexpr(4)
                    ]
                    return [
                        [
                            (reads[i][j // 4] >> fx.Int32(8 * (j % 4))) & fx.Int32(0xFF)
                            for i in range_constexpr(4)
                        ]
                        for j in range_constexpr(N_TILES)
                    ]

                rv_row = (
                    batch64 * fx.Int64(rv_s_batch)
                    + head64 * fx.Int64(rv_s_head)
                    + fx.Int64(q_beg + q_row) * fx.Int64(rv_s_row)
                )

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running maximum starts at it and l at exp(0) (in one lane of those that
            # share a row). A -inf sink drops out at the first rescale.
            if const_expr(has_sink):
                m_init = load_f32(sink_base, head) * fx.Float32(LOG2E)
                l_init = fx.Float32((g == 0).select(fx.Float32(2.0**shift), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            # No key tile (kv_len can be 0): nothing to load, the loops do not run.
            if n_tiles > 0:
                first = fx.Int32((n_edge > 0).select(edge_tile(fx.Int32(0)), whole_lo))
                issue_kv(
                    k_lds,
                    k_plan,
                    first * BLOCK_N,
                    False,
                    page_offs(k_plan, first * BLOCK_N, False),
                )

            def tile_step(state, kv0, kv_next, with_mask):
                """One key tile. ``with_mask`` is False on a whole tile, whose next tile
                (``kv_next``) is whole too."""
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(DV_TILES)]

                # The global loads of this step that are not DMA come before the wait
                # for K(t): the wait for one of them later would also wait for the DMA
                # in flight.
                v_pages = page_offs(v_plan, kv0, not with_mask)
                k_pages = page_offs(k_plan, kv_next, not with_mask)
                if const_expr(bias == "elementwise"):
                    bias_x = bias_tile(kv0, with_mask)

                # K(t) is in LDS for every wave, and every wave is done with V(t - 1).
                rocdl.wait_asyncmark(0)
                wave_barrier()
                issue_kv(v_lds, v_plan, kv0, not with_mask, v_pages)
                if const_expr(dropout):
                    # Before the next barrier: the other wave of the pair reads them
                    # after it.
                    rng_fill(kv0)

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
                    if const_expr(SOFT_CAP and softsign):
                        xv = (s * c_scale) / (c_one + fx.absf(s * c_cap_rcp))
                    elif const_expr(SOFT_CAP):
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
                    # A bias comes after the soft cap (CK has no kernel with both).
                    if const_expr(bias == "elementwise"):
                        xv = xv + bias_x[j] * c_log2e
                    elif const_expr(bias != ""):
                        xv = alibi_tile(xv, kv0, j)
                    if const_expr(with_mask):
                        xl = []
                        for i in range_constexpr(ACC):
                            key = kv0 + g * 4 + (j * M + acc_key(i))
                            if const_expr(sink_tokens):
                                vis = ((key >= x_start) | (key < sink_end)) & (
                                    key < x_end
                                )
                            elif const_expr(masked):
                                vis = (key >= x_start) & (key < x_end)
                            else:
                                vis = key < kv_len
                            xl.append(fx.Float32(vis.select(xv[i], neg_inf)))
                        xv = Vec.from_elements(xl, fx.Float32)
                    x.append(xv)

                # Every wave is done with K(t): K(t + 1) lands during the softmax and PV.
                if const_expr(rescale_margin == 0):
                    wave_barrier()
                    issue_kv(k_lds, k_plan, kv_next, not with_mask, k_pages)

                maxv = x[0]
                for j in range_constexpr(N_TILES - 1):
                    maxv = maxv.maximumf(x[j + 1])
                tops = [maxv[i] for i in range_constexpr(ACC)]
                while const_expr(len(tops) > 1):
                    tops = [
                        tops[i].maximumf(tops[i + 1])
                        for i in range_constexpr(0, len(tops), 2)
                    ]

                def origin(m):
                    if const_expr(with_mask):
                        # Every score of the row so far can be masked.
                        return fx.Float32((m == neg_inf).select(f_zero, m))
                    return m

                if const_expr(rescale_margin > 0):
                    # Finish the lane-local max before synchronizing for the
                    # next K load. Only shuffle across lanes when a row needs
                    # a new origin. FlyDSL 0.5.5 has no wave-any wrapper.
                    wave_barrier()
                    issue_kv(k_lds, k_plan, kv_next, not with_mask, k_pages)
                    bits = rocdl.ballot(
                        fx.Int64.ir_type,
                        fx.as_ir_value(
                            tops[0] > m_old + fx.Float32(float(rescale_margin))
                        ),
                    )
                    m_new = m_old
                    l_new = l_old
                    if fx.Int64(bits) != fx.Int64(0):
                        row_max = row_reduce(tops[0], lambda a, b: a.maximumf(b))
                        m_new = m_old.maximumf(row_max)
                        alpha = fx.Float32(
                            fx.exp2(m_old - origin(m_new), fastmath="afn")
                        )
                        factor = Vec.from_elements([alpha], fx.Float32).broadcast_to(
                            ACC
                        )
                        o_acc = [o * factor for o in o_acc]
                        l_new = l_old * alpha
                else:
                    row_max = row_reduce(tops[0], lambda a, b: a.maximumf(b))
                    m_new = m_old.maximumf(row_max)
                    alpha = fx.Float32(fx.exp2(m_old - origin(m_new), fastmath="afn"))
                    alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                    l_new = l_old * alpha

                m_use = origin(m_new)
                m_p = Vec.from_elements([m_use - c_shift], fx.Float32).broadcast_to(ACC)
                p = [Vec(fx.exp2(xv - m_p, fastmath="afn")) for xv in x]
                # Row sum by pairs, with no chain of adds.
                sums = p
                while const_expr(len(sums) > 1):
                    sums = [
                        sums[i] + sums[i + 1] for i in range_constexpr(0, len(sums), 2)
                    ]
                l_new = l_new + hsum(sums[0])

                if const_expr(dropout):
                    # After the row sum, as CK: the dropped probabilities are 0 for
                    # the second GEMM only. The 1 / (1 - p) of the kept ones is in the
                    # V descale that the caller gives.
                    rnd_tile = rng_bytes()
                    for j in range_constexpr(N_TILES):
                        kept = []
                        for b in range_constexpr(ACC // 4):
                            key = lane_keys(kv0, j)[b]
                            rnd = rnd_tile[j]
                            kept += [
                                fx.Float32(
                                    (rnd[i] <= drop_thr).select(p[j][b * 4 + i], f_zero)
                                )
                                for i in range_constexpr(4)
                            ]
                            if const_expr(has_randval and not with_mask):
                                if q_ok:
                                    gstore(
                                        rv_base,
                                        rv_row + fx.Int64(key),
                                        Vec.from_elements(
                                            [
                                                fx.Int8(rnd[i])
                                                for i in range_constexpr(4)
                                            ],
                                            fx.Int8,
                                        ),
                                        fx.Int8,
                                        1,
                                    )
                            elif const_expr(has_randval):
                                for i in range_constexpr(4):
                                    if q_ok & (key + i < kv_len):
                                        gstore(
                                            rv_base,
                                            rv_row + fx.Int64(key + i),
                                            Vec.from_elements(
                                                [fx.Int8(rnd[i])], fx.Int8
                                            ),
                                            fx.Int8,
                                            1,
                                        )
                        p[j] = Vec.from_elements(kept, fx.Float32)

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
                    if const_expr(rescale_margin > 0):
                        o = o_acc[dt]
                    else:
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
            v_descale = load_f32(fx.Int64(ptrtoint(VDescale)), d_idx)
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
                                chunk == V_CHUNKS - 1 and V_OV >= 4 and chunk > 0
                            ):
                                # The first V_OV columns of this chunk repeat the chunk
                                # before, with the same values: a group of 4 inside
                                # them is not stored again.
                                if col >= V_OV // 4 * 4:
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
        StartQ: fx.Pointer,
        StartK: fx.Pointer,
        Sink: fx.Pointer,
        QDescale: fx.Pointer,
        KDescale: fx.Pointer,
        VDescale: fx.Pointer,
        Bias: fx.Pointer,
        BlockTable: fx.Pointer,
        Randval: fx.Pointer,
        Rng: fx.Pointer,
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
        d_s_batch: fx.Int32,
        d_s_head: fx.Int32,
        bias_s_batch: fx.Int32,
        bias_s_row: fx.Int32,
        bias_cols: fx.Int32,
        bt_s_batch: fx.Int32,
        rv_s_batch: fx.Int32,
        rv_s_head: fx.Int32,
        rv_s_row: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        sink_size: fx.Int32,
        drop_thr: fx.Int32,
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
            StartQ,
            StartK,
            Sink,
            QDescale,
            KDescale,
            VDescale,
            Bias,
            BlockTable,
            Randval,
            Rng,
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
            d_s_batch,
            d_s_head,
            bias_s_batch,
            bias_s_row,
            bias_cols,
            bt_s_batch,
            rv_s_batch,
            rv_s_head,
            rv_s_row,
            seqlen_q,
            seqlen_k,
            window_left,
            window_right,
            sink_size,
            drop_thr,
            num_q_tiles,
        ).launch(
            grid=(num_heads, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
