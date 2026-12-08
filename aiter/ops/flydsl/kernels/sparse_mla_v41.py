# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA v4.1 attention for gfx950 (``mla_sparse_prefill_v41``).

MXFP8 Q ``[T, H, 512]`` (E8M0 per 32) attends to the rows of two MXFP8 sources
selected by two CSR lists (the prefix pool and the extend/window source), with a
per-head sink in the denominator only; the output is bf16. The arithmetic is
OPUS's ``opus_mla_v41_prefill_a8w8`` one: QK on the scaled FP8 MFMA, PV on bf16
(the KV rows dequantized exactly into bf16), lazy rescale of the running max,
and the sink folded once in the epilogue (or, under split-K, in the reduce).

Derived from the plugin_poc ``ops/sparse_mla`` port of OPUS's ``16mx1_16nx4``
kernel. One CTA has ``KV_TILE // 16`` waves and walks 16-token KV tiles:

* QK is split by token: wave ``w`` scores tokens ``[16w, 16w+16)`` of the tile
  against every head of the CTA. The MFMA takes K as A and Q as B, so the
  accumulator holds ``S[token 4g+v][head s]`` for lane ``(g, s)``, which is
  already the PV B-operand layout.
* PV is split by output dims: wave ``w`` owns ``512 / waves`` dims for every head
  of the CTA, reading the shared bf16 V tile (the K rows dequantized once per CTA)
  with ``ds_read_b64_tr_b16`` and all waves' P from a small LDS exchange.

Head geometry (``head_tiles``, the 16-head MFMA tiles a CTA serves):

* ``1`` -- 16 heads a CTA (``H <= 16``, or ``H / 16`` head-group CTAs a row that
  the grid places on one XCD, so the groups share the row's KV through its L2).
  Small grids (decode): the most CTAs, the shortest walks.
* ``2`` -- 32 heads a CTA: each KV row is gathered and dequantized half as often
  and each V read feeds two MFMAs, while the CTA stays within 256 VGPRs and 72 KB
  of LDS, so two of them share a CU (latency hiding). Large grids (prefill).

Q is staged once a CTA through LDS into registers. The next tile's K is gathered
piece by piece while the current one is consumed, so the gather has most of a
tile to land without a second K buffer.

KV rows: 512 e4m3 values at ``slot * row_stride`` and 16 E8M0 scales at
``slot * scale_stride`` of their own base, so both separate planes and the packed
528-byte row are served. Strides are compile-time.
"""

# No ``from __future__ import annotations``: ``@fx.struct`` reads the LDS field
# annotations as live ``fx.Array`` objects.
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import arith as _arith
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

HEAD_DIM = 512
WAVE = 64
W = 16  #: MFMA M and N
HEAD_TILE = W
MAX_HEADS = 64
#: XCDs (each with its own L2) that workgroups are dealt round-robin across on gfx950.
XCDS = 8
MX_BLOCK = 32  #: one E8M0 scale per 32 values
MX_K = 128  #: K of the scaled MFMA
MX_STEPS = HEAD_DIM // MX_K
PV_K = 32
CHUNK = 8  #: bf16 elements in 16 bytes
#: bf16 V tile row, padded by 32 bytes as OPUS pads it.
V_ROW = HEAD_DIM + 16
V_ROW_BYTES = V_ROW * 2
RESCALE_THRESHOLD = 8.0
LDS_BYTES = 160 * 1024  #: gfx950's LDS a CU
#: A split partial's O row: HEAD_DIM fp16 values, then one biased f32 exponent (as
#: int16) per PART_BLOCK dims, which fills the 8 slots that keep rows 16-byte aligned.
PART_BLOCK = 64
PART_ROW = HEAD_DIM + 8
LOWEST = -3.4028234663852886e38
LOG2E = 1.4426950408889634
SCALE_BYTES = HEAD_DIM // MX_BLOCK  # 16
Q_CHUNKS = 2 * MX_STEPS  #: 16-byte Q pieces a lane holds per head tile


def _splat(scalar, n=CHUNK, dtype=fx.Float32):
    """Broadcast a runtime scalar; ``Vector.filled`` only takes a constant."""
    return fx.Vector.from_elements([scalar] * n, dtype=dtype)


def _cat(a, b, n, dtype):
    """Two n-element vectors as one 2n-element vector."""
    a, b = fx.Vector(a), fx.Vector(b)
    return fx.Vector.from_elements(
        [a[i] for i in range(n)] + [b[i] for i in range(n)], dtype=dtype
    )


def _fp8x8_to_bf16(w0, w1, scale_f32):
    """8 e4m3 values (2 i32 words) -> 8 bf16, scaled (exact: the scale is 2**k).

    Raw rocdl: FlyDSL has no typed scaled fp8->bf16 convert; gfx950 has no pk8 form.
    """
    out = []
    for word in (w0, w1):
        for hi in (False, True):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), word.ir_value(), scale_f32.ir_value(), hi
                )
            )
            out += [pair[0], pair[1]]
    return fx.Vector.from_elements(out, dtype=fx.BFloat16)


def _mx_scale_word(words, sel_lo, sel_hi):
    """Byte e = byte g of word e: the MFMA scales of lane group g for steps 0..3
    (two byte permutes and an or; raw rocdl: no typed byte permute)."""
    lo = fx.Int32(rocdl.perm_b32(words[1], words[0], sel_lo))
    hi = fx.Int32(rocdl.perm_b32(words[3], words[2], sel_hi))
    return lo | hi


def _scale_word_selectors(g):
    """v_perm_b32 selectors: bytes 0,1 <- byte g of (words 0, 1); bytes 2,3 <- of 2, 3."""
    sel_lo = g | ((g + fx.Int32(4)) << fx.Int32(8)) | fx.Int32(0x0C0C0000)
    sel_hi = (
        fx.Int32(0x0C0C) | (g << fx.Int32(16)) | ((g + fx.Int32(4)) << fx.Int32(24))
    )
    return sel_lo, sel_hi


def _e8m0_byte_f32(word, sel):
    """E8M0 byte of ``word`` chosen by ``sel`` (moved to bits 24..31) -> 2**(b-127)."""
    top = fx.Int32(rocdl.perm_b32(word, word, sel))
    return fx.Vector.from_elements([top.shrui(fx.Int32(1))], fx.Int32).bitcast(
        fx.Float32
    )[0]


@functools.cache
def build_sparse_mla_v41_attn(
    *,
    heads: int,
    head_tiles: int,
    two_sources: bool,
    single_split: bool,
    softmax_scale: float,
    kv_tile: int,
    short_rows: bool,
    kv0_strides: tuple,
    kv1_strides: tuple,
    rescale_threshold: float = RESCALE_THRESHOLD,
):
    """Compile-time specialization of the attention kernel and its launcher.

    ``head_tiles``: 16-head MFMA tiles a CTA serves (``heads / (16 head_tiles)``
    CTAs a row). ``kv*_strides`` are each source's ``(row_stride, scale_stride)``
    in bytes.
    """
    if heads <= HEAD_TILE:
        assert head_tiles == 1, (heads, head_tiles)
    else:
        assert heads % HEAD_TILE == 0 and heads <= MAX_HEADS, heads
        assert heads % (HEAD_TILE * head_tiles) == 0, (heads, head_tiles)
    if kv_tile not in (32, 64, 128):
        raise ValueError("kv_tile must be 32, 64, or 128")
    NT = head_tiles
    KV_TILE = kv_tile
    NUM_WAVES = KV_TILE // W
    TILE_SHIFT = KV_TILE.bit_length() - 1
    BLOCK_THREADS = WAVE * NUM_WAVES
    DIMS_PER_WAVE = HEAD_DIM // NUM_WAVES
    DIM_TILES = DIMS_PER_WAVE // W
    PV_STEPS = KV_TILE // PV_K
    G = heads
    HG = max(1, heads // (HEAD_TILE * NT))  # head-group CTAs a row
    GL = heads // HG  # heads a CTA
    temperature = float(softmax_scale) * LOG2E
    K0_ROW, K0_SROW = kv0_strides
    K1_ROW, K1_SROW = kv1_strides

    v_off = 0
    ml_off = v_off + KV_TILE * V_ROW_BYTES
    p_off = ml_off + HEAD_TILE * NT * NUM_WAVES * 4
    total_bytes = p_off + NUM_WAVES * NT * W * W * 2
    #: The epilogue's bf16 output rows, staged in the V tile; padded off one bank.
    O_ROW_BYTES = HEAD_DIM * 2 + 16
    assert HEAD_TILE * NT * O_ROW_BYTES <= KV_TILE * V_ROW_BYTES
    if total_bytes > LDS_BYTES:
        raise ValueError(
            f"{total_bytes} bytes of LDS: kv_tile {kv_tile} x head_tiles {head_tiles}"
        )
    # Q is staged through the V tile, which holds nothing yet.
    q_stage_off = v_off
    assert NT * Q_CHUNKS * 16 * WAVE <= KV_TILE * V_ROW_BYTES

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total_bytes // 4, 16]

    def _gptr(base, elem_ty, align):
        ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
        return fx.recast_iter(ty, base)

    def _iptr(addr_i64, elem_ty, align):
        ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
        return fx.inttoptr(ty, addr_i64)

    @flyc.kernel(known_block_size=(BLOCK_THREADS, 1, 1))
    def sparse_mla_v41_attn_kernel(
        q_ptr: fx.Pointer,
        q_scale_ptr: fx.Pointer,
        kv0_ptr: fx.Pointer,
        kv0_scale_ptr: fx.Pointer,
        kv1_ptr: fx.Pointer,
        kv1_scale_ptr: fx.Pointer,
        idx0_ptr: fx.Pointer,
        ip0_ptr: fx.Pointer,
        idx1_ptr: fx.Pointer,
        ip1_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        sink_ptr: fx.Pointer,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        warp = tid // WAVE
        lane = tid % WAVE
        g = lane // W
        s = lane % W
        # Byte-permute selectors for the MXFP8 scales, hoisted out of the loop: the
        # MFMA scale word, and each dequant piece's scale byte -- dims
        # 128e + 64h + 16g lie in block 4e + 2h + g//2, byte 2h + g//2 of word e.
        word_sel = _scale_word_selectors(g)
        piece_sel = [
            ((fx.Int32(2 * h) + g // fx.Int32(2)) << fx.Int32(24)) | fx.Int32(0x0C0C0C)
            for h in range(2)
        ]
        if const_expr(HG == 1):
            row = fx.Int32(gpu.block_id("x"))
            head0 = fx.Int32(0)
        else:
            # A row's head groups walk the same KV rows: workgroups go to the 8 XCDs
            # round-robin, so in each run of 8 * HG blocks block 8 * hg + r is head
            # group hg of row r, and the second group's reads hit the L2 the first
            # one filled. Rows past the last whole run keep the plain order.
            group_id = fx.Int32(gpu.block_id("x"))
            whole = (fx.Int32(gpu.grid_dim.x) // fx.Int32(XCDS * HG)) * fx.Int32(
                XCDS * HG
            )
            in_run = group_id < whole
            run = group_id // fx.Int32(XCDS * HG)
            pos = group_id % fx.Int32(XCDS * HG)
            row = in_run.select(
                run * fx.Int32(XCDS) + pos % fx.Int32(XCDS), group_id // fx.Int32(HG)
            )
            head0 = in_run.select(
                pos // fx.Int32(XCDS), group_id % fx.Int32(HG)
            ) * fx.Int32(GL)
        split = fx.Int32(gpu.block_id("y"))
        num_splits = fx.Int32(gpu.grid_dim.y)

        zero = fx.Int32(0)
        one = fx.Int32(1)
        neg_inf = fx.Float32(float("-inf"))
        zero_f = fx.Float32(0.0)
        i32x4 = fx.Vector.make_type(4, fx.Int32)

        ip0 = _gptr(ip0_ptr, fx.Int32, 4)
        ip1 = _gptr(ip1_ptr, fx.Int32, 4)
        ip0_addr = fx.Int64(fx.ptrtoint(ip0_ptr))
        idx0_addr = fx.Int64(fx.ptrtoint(idx0_ptr))
        idx1_addr = fx.Int64(fx.ptrtoint(idx1_ptr))
        kv0_addr = fx.Int64(fx.ptrtoint(kv0_ptr))
        kv1_addr = fx.Int64(fx.ptrtoint(kv1_ptr))
        kv0_s_addr = fx.Int64(fx.ptrtoint(kv0_scale_ptr))
        kv1_s_addr = fx.Int64(fx.ptrtoint(kv1_scale_ptr))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)

        def _lds_ptr(byte_off, elem_ty):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            ptr_ty = fx.PointerType.get(
                elem_ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(elem_ty)
            )
            return fx.recast_iter(ptr_ty, p)

        def _lds_load_vec(byte_off, elem_ty, n):
            return fx.Vector(
                fx.ptr_load(
                    _lds_ptr(byte_off, elem_ty),
                    result_type=fx.Vector.make_type(n, elem_ty),
                )
            )

        def _lds_store(byte_off, elem_ty, value):
            fx.ptr_store(value, _lds_ptr(byte_off, elem_ty))

        def _clamp(x, hi):
            x = (x > zero).select(x, zero)
            return (x < hi).select(x, hi)

        # ---- This split's share of the two CSR lists (OPUS split_rows_of): their
        # concatenation cut into num_splits chunks of whole tiles. The indptr loads
        # head every CTA's critical path (indptr -> pool row -> K).
        p0 = fx.ptr_load(fx.add_offset(ip0, row))
        e0 = fx.ptr_load(fx.add_offset(ip0, row + one))
        if const_expr(two_sources):
            p1 = fx.ptr_load(fx.add_offset(ip1, row))
            e1 = fx.ptr_load(fx.add_offset(ip1, row + one))
        rocdl.sched_barrier(0)
        len0 = e0 - p0
        if const_expr(two_sources):
            len1 = e1 - p1
        else:
            p1 = zero
            len1 = zero
        per_split = len0 + len1
        if const_expr(not single_split):
            # Raw arith: the operands are non-negative and FlyDSL's Int32 `//` is signed.
            per_split = fx.Int32(
                _arith.divui(
                    (per_split + num_splits - one).ir_value(), num_splits.ir_value()
                )
            )
        chunk = (per_split + fx.Int32(KV_TILE - 1)) & fx.Int32(-KV_TILE)
        lo = split * chunk
        hi = lo + chunk
        a_off = _clamp(lo, len0)
        a_len = _clamp(hi, len0) - a_off
        b_off = _clamp(lo - len0, len1)
        b_len = _clamp(hi - len0, len1) - b_off
        a_beg = p0 + a_off
        b_beg = p1 + b_off
        tiles_a = (a_len + fx.Int32(KV_TILE - 1)) >> fx.Int32(TILE_SHIFT)
        total_tiles = tiles_a + (
            (b_len + fx.Int32(KV_TILE - 1)) >> fx.Int32(TILE_SHIFT)
        )

        def _segment(tile):
            """(first source?, tile within its segment, segment length)."""
            first = tile < tiles_a
            local = tile - first.select(zero, tiles_a)
            return first, local, first.select(a_len, b_len)

        def _slot(tile, raw=False):
            """The source row lane s scores in `tile`. Tokens past the segment's end
            repeat its last row (finite V under a zero P, so V needs no mask). A
            tile past the end reads its index from the indptr, which always exists,
            and is never used; ``raw`` keeps that value for a caller that only
            reads the slot of a tile it has checked exists."""
            first, local, n = _segment(tile)
            pos = local * KV_TILE + warp * W + s
            pos = (pos < n).select(pos, n - one)
            valid = tile < total_tiles
            beg = first.select(a_beg, b_beg)
            addr = valid.select(
                first.select(idx0_addr, idx1_addr)
                + fx.Int64(beg + valid.select(pos, zero)) * fx.Int64(4),
                ip0_addr,
            )
            slot = fx.ptr_load(_iptr(addr, fx.Int32, 4))
            return slot if raw else valid.select(slot, zero)

        def _k_addrs(tile, slot):
            """This lane's K row and scale-row addresses in `tile`'s source."""
            first, _, _ = _segment(tile)
            slot64 = fx.Int64(slot)
            row_addr = first.select(
                kv0_addr + slot64 * fx.Int64(K0_ROW),
                kv1_addr + slot64 * fx.Int64(K1_ROW),
            )
            sc_addr = first.select(
                kv0_s_addr + slot64 * fx.Int64(K0_SROW),
                kv1_s_addr + slot64 * fx.Int64(K1_SROW),
            )
            return _iptr(row_addr, fx.Int32, 16), sc_addr

        def _k_piece(p, e, h):
            """Step e, half h of the scaled MFMA's operand: dims [128e + 64h + 16g, +16)."""
            return fx.ptr_load(
                fx.add_offset(
                    p, fx.Int64((MX_K * e + 64 * h) // 4) + fx.Int64(4) * fx.Int64(g)
                ),
                result_type=i32x4,
            )

        def _k_scales(sc_addr):
            return fx.ptr_load(_iptr(sc_addr, fx.Int32, 16), result_type=i32x4)

        def _load_k(tile, slot):
            """This lane's K row -- the QK A operand, 8 pieces -- and its scales."""
            p, sc_addr = _k_addrs(tile, slot)
            regs = [_k_piece(p, e, h) for e in range(MX_STEPS) for h in range(2)]
            return regs + [_k_scales(sc_addr)]

        # ---- Q: lane (g, s) of head tile ht holds head 16 ht + s (rows past the
        # last head repeat it), chunk 2e + h = dims [128e + 64h + 16g, +16).
        q_words = _gptr(q_ptr, fx.Int32, 16)
        q_scale_words = _gptr(q_scale_ptr, fx.Int32, 16)

        def _head(ht):
            return (
                head0
                + fx.Int32(HEAD_TILE * ht)
                + (s < fx.Int32(GL)).select(s, fx.Int32(GL - 1))
            )

        q_rows = [fx.Int64(row) * fx.Int64(G) + fx.Int64(_head(ht)) for ht in range(NT)]

        def _q_chunk_words(c):
            return (c >> one) * fx.Int32(MX_K // 4) + (c & one) * fx.Int32(16)

        # Q is loaded once per CTA, not once per wave: each wave loads a share of
        # the 1 KB (head tile, chunk) pieces -- lane (g, s) the 16 bytes it would
        # have loaded itself -- into LDS.
        for j in range_constexpr(NT * Q_CHUNKS // NUM_WAVES):
            cc = warp + fx.Int32(NUM_WAVES * j)  # ht * Q_CHUNKS + c
            ht_of = cc // fx.Int32(Q_CHUNKS)
            c = cc % fx.Int32(Q_CHUNKS)
            q_row = fx.Int64(row) * fx.Int64(G) + fx.Int64(
                head0
                + ht_of * fx.Int32(HEAD_TILE)
                + (s < fx.Int32(GL)).select(s, fx.Int32(GL - 1))
            )
            piece = fx.ptr_load(
                fx.add_offset(
                    q_words,
                    q_row * fx.Int64(HEAD_DIM // 4)
                    + fx.Int64(_q_chunk_words(c) + fx.Int32(4) * g),
                ),
                result_type=i32x4,
            )
            _lds_store(
                q_stage_off + cc * fx.Int32(16 * WAVE) + lane * fx.Int32(16),
                fx.Int32,
                piece,
            )
        q_sc = []
        for ht in range_constexpr(NT):
            q_sw = fx.Vector(
                fx.ptr_load(
                    fx.add_offset(
                        q_scale_words, q_rows[ht] * fx.Int64(SCALE_BYTES // 4)
                    ),
                    result_type=i32x4,
                )
            )
            q_sc.append(_mx_scale_word([q_sw[e] for e in range(MX_STEPS)], *word_sel))
        gpu.barrier()

        def _q_op(ht, e):
            return _cat(
                _lds_load_vec(
                    q_stage_off
                    + fx.Int32((ht * Q_CHUNKS + 2 * e) * 16 * WAVE)
                    + lane * fx.Int32(16),
                    fx.Int32,
                    4,
                ),
                _lds_load_vec(
                    q_stage_off
                    + fx.Int32((ht * Q_CHUNKS + 2 * e + 1) * 16 * WAVE)
                    + lane * fx.Int32(16),
                    fx.Int32,
                    4,
                ),
                4,
                fx.Int32,
            )

        # Q stays in registers: read back once, before any wave writes the V tile
        # over the staging area.
        q_regs = [[_q_op(ht, e) for e in range(MX_STEPS)] for ht in range(NT)]
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()

        # Where lane (g, s) writes its K row into the V tile, with OPUS's swizzle:
        # token bit 2 swaps the two 16-byte halves of every 32 bytes.
        st_row = warp * W + s
        st_swz = ((s >> fx.Int32(2)) & one) * fx.Int32(CHUNK)
        # ds_read_b64_tr_b16 source of PV step ks, half r, dim tile n: token
        # 32ks + 16r + 4g + s//4, dims DIMS_PER_WAVE w + 16n + 4*(s%4), swizzled.
        rd_tok = 4 * g + s // 4
        rd_dim = warp * DIMS_PER_WAVE + 4 * ((s % 4) ^ (2 * (g & one)))

        def _store_v_piece(dim, value):
            _lds_store(
                v_off + (st_row * V_ROW + (dim ^ st_swz)) * 2, fx.BFloat16, value
            )

        def _qk_stage(kregs, stage=True, next_k=None):
            """S[token][head] of this wave's 16 tokens (one f32x4 per head tile), and
            this lane's K row dequantized into the shared bf16 V tile.

            Step by step, so each step's conversions and LDS stores issue while its
            MFMAs run. With ``next_k`` (the next tile's row address), a step's K
            registers are reloaded with the next tile's as soon as the step is done:
            the gather gets most of a tile to land without a second K buffer."""
            loaded = []
            sw = fx.Vector(kregs[2 * MX_STEPS])
            k_sc = _mx_scale_word([sw[e] for e in range(MX_STEPS)], *word_sel)
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(NT)]
            for e in range_constexpr(MX_STEPS):
                k_op = _cat(kregs[2 * e], kregs[2 * e + 1], 4, fx.Int32).ir_value()
                for ht in range_constexpr(NT):
                    # Raw rocdl: the scaled MFMA has no typed FlyDSL atom here.
                    accs[ht] = fx.Vector(
                        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.f32x4,
                            [
                                k_op,
                                q_regs[ht][e].ir_value(),
                                accs[ht],
                                0,  # cbsz: A is e4m3
                                0,  # blgp: B is e4m3
                                e,  # opselA: byte e is step e's scale
                                k_sc,
                                e,
                                q_sc[ht],
                            ],
                        )
                    )
                if const_expr(stage):
                    for h in range_constexpr(2):
                        # Dims 128e + 64h + 16g lie in block 4e + 2h + g//2.
                        scale = _e8m0_byte_f32(sw[e], piece_sel[h])
                        words = fx.Vector(kregs[2 * e + h])
                        base = MX_K * e + 64 * h + 16 * g
                        _store_v_piece(base, _fp8x8_to_bf16(words[0], words[1], scale))
                        _store_v_piece(
                            base + CHUNK, _fp8x8_to_bf16(words[2], words[3], scale)
                        )
                        # Store each piece as it is converted: left alone, the
                        # scheduler converts all 16 first and holds 64 VGPRs of bf16.
                        rocdl.sched_barrier(0)
                if const_expr(next_k is not None):
                    loaded += [_k_piece(next_k, e, h) for h in range(2)]
                    rocdl.sched_barrier(0)
            return accs, loaded

        pv_vec4 = fx.Vector.make_type(4, fx.BFloat16)
        pv_ones = fx.Vector.filled(CHUNK, 1.0, fx.BFloat16)

        def _softmax_pv(tile, v_s, m_row, l_row, v_o):
            """Online softmax of this tile's scores, then O += P . V.

            Per head tile ht: m_row[ht], l_row[ht], v_o[ht][n]. Returns m, l, O."""
            # ---- Online softmax (OPUS attn_softmax) ----
            _, local, n_seg = _segment(tile)
            tok0 = local * KV_TILE + warp * W + 4 * g
            valid = [tok0 + fx.Int32(v) < n_seg for v in range(4)]
            raws = []
            for ht in range_constexpr(NT):
                raw = [valid[v].select(v_s[ht][v], neg_inf) for v in range_constexpr(4)]
                raws.append(raw)
                wmax = fx.maxnumf(
                    fx.maxnumf(raw[0], raw[1]), fx.maxnumf(raw[2], raw[3])
                )
                wmax = fx.maxnumf(wmax, wmax.shuffle_xor(32, WAVE))
                wmax = fx.maxnumf(wmax, wmax.shuffle_xor(16, WAVE))
                if g == zero:
                    _lds_store(
                        ml_off
                        + ((fx.Int32(HEAD_TILE * ht) + s) * NUM_WAVES + warp) * 4,
                        fx.Float32,
                        wmax,
                    )
            gpu.barrier()
            grews = []
            tile_maxes = []
            for ht in range_constexpr(NT):
                mw = _lds_load_vec(
                    ml_off + (fx.Int32(HEAD_TILE * ht) + s) * NUM_WAVES * 4,
                    fx.Float32,
                    NUM_WAVES,
                )
                tile_max = fx.maxnumf(mw[0], mw[1])
                if const_expr(NUM_WAVES >= 4):
                    tile_max = fx.maxnumf(tile_max, fx.maxnumf(mw[2], mw[3]))
                if const_expr(NUM_WAVES == 8):
                    other = fx.maxnumf(
                        fx.maxnumf(mw[4], mw[5]), fx.maxnumf(mw[6], mw[7])
                    )
                    tile_max = fx.maxnumf(tile_max, other)
                tile_max = tile_max * fx.Float32(temperature)
                tile_maxes.append(tile_max)
                grews.append((tile_max - m_row[ht]) > fx.Float32(rescale_threshold))
            need = grews[0]
            for ht in range_constexpr(1, NT):
                need = need | grews[ht]
            # The max moves only when some head grew by more than the threshold; the
            # decision is CTA-uniform (every wave read the same maxima).
            moved = fx.Int64(rocdl.ballot(T.i64, need)) != fx.Int64(0)
            m_new = []
            rescale = []
            p_bf = []
            for ht in range_constexpr(NT):
                mn = moved.select(fx.maxnumf(m_row[ht], tile_maxes[ht]), m_row[ht])
                m_new.append(mn)
                rescale.append(fx.exp2(m_row[ht] - mn, fastmath="fast"))
                probs = [
                    fx.exp2(raws[ht][v] * fx.Float32(temperature) - mn, fastmath="fast")
                    for v in range_constexpr(4)
                ]
                p_bf.append(
                    fx.Vector.from_elements(probs, dtype=fx.Float32).to(fx.BFloat16)
                )

            # ---- O += P . V (OPUS attn_pv): every wave needs all tokens' P ----
            for ht in range_constexpr(NT):
                _lds_store(
                    p_off
                    + ((warp * fx.Int32(NT) + fx.Int32(ht)) * (W * W) + lane * 4) * 2,
                    fx.BFloat16,
                    p_bf[ht],
                )
            gpu.barrier()
            p_ks = []
            l_new = []
            for ht in range_constexpr(NT):
                pw = [
                    _lds_load_vec(
                        p_off + ((i * NT + ht) * W * W) * 2 + lane * fx.Int32(8),
                        fx.BFloat16,
                        4,
                    )
                    for i in range_constexpr(NUM_WAVES)
                ]
                ks_ops = [
                    _cat(pw[2 * ks], pw[2 * ks + 1], 4, fx.BFloat16)
                    for ks in range_constexpr(PV_STEPS)
                ]
                p_ks.append(ks_ops)
                # The row sum as an MFMA of P against ones: every wave holds the same l.
                sum_acc = fx.Vector.filled(4, 0.0, fx.Float32)
                for ks in range_constexpr(PV_STEPS):
                    sum_acc = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [pv_ones, ks_ops[ks].ir_value(), sum_acc, 0, 0, 0]
                        )
                    )
                l_new.append(l_row[ht] * rescale[ht] + sum_acc[0])
            o_new = [
                [v_o[ht][n] * _splat(rescale[ht], 4) for n in range(DIM_TILES)]
                for ht in range(NT)
            ]

            def _v_ops(n):
                """Dim tile n's V operands, one per PV step: tokens 32ks + 16r + .."""
                ops = []
                for ks in range_constexpr(PV_STEPS):
                    halves = [
                        fx.Vector(
                            rocdl.ds_read_tr16_b64(
                                pv_vec4,
                                fx.to_llvm_ptr(
                                    _lds_ptr(
                                        v_off
                                        + (
                                            (fx.Int32(PV_K * ks + 16 * r) + rd_tok)
                                            * V_ROW
                                            + rd_dim
                                            + W * n
                                        )
                                        * 2,
                                        fx.BFloat16,
                                    )
                                ),
                            ).result
                        )
                        for r in range_constexpr(2)
                    ]
                    ops.append(_cat(halves[0], halves[1], 4, fx.BFloat16).ir_value())
                return ops

            # Software-pipelined: dim tile n + 1's V reads go out before n's MFMAs.
            v_next = _v_ops(0)
            for n in range_constexpr(DIM_TILES):
                v_cur = v_next
                if const_expr(n + 1 < DIM_TILES):
                    v_next = _v_ops(n + 1)
                for ks in range_constexpr(PV_STEPS):
                    for ht in range_constexpr(NT):
                        o_new[ht][n] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4,
                                [
                                    v_cur[ks],
                                    p_ks[ht][ks].ir_value(),
                                    o_new[ht][n],
                                    0,
                                    0,
                                    0,
                                ],
                            )
                        )
            gpu.barrier()  # the next tile overwrites the V tile and the exchanges
            return m_new, l_new, o_new

        NK = 2 * MX_STEPS + 1  # K registers carried: 8 value pieces + scales
        NO = NT * DIM_TILES

        def _unpack(state):
            m_row = [state[ht] for ht in range(NT)]
            l_row = [state[NT + ht] for ht in range(NT)]
            v_o = [
                [
                    fx.Vector(state[2 * NT + ht * DIM_TILES + n])
                    for n in range(DIM_TILES)
                ]
                for ht in range(NT)
            ]
            k_cur = [state[2 * NT + NO + i] for i in range(NK)]
            return m_row, l_row, v_o, k_cur, state[2 * NT + NO + NK]

        def _pack(m_row, l_row, v_o, k, slot):
            return m_row + l_row + [x for o in v_o for x in o] + k + [slot]

        if const_expr(single_split and short_rows):
            # Loaded before the loop: read in the epilogue, its wait would also wait
            # on the K prefetch the last tile issued.
            sinks_early = [
                fx.ptr_load(fx.add_offset(_gptr(sink_ptr, fx.Float32, 4), _head(ht)))
                * fx.Float32(LOG2E)
                for ht in range(NT)
            ]

        # ---- Main loop over this split's tiles. Carried: m, l, O, and the current
        # tile's K, loaded a tile ahead; the next tile's row index a tile ahead of that.
        slot0 = _slot(zero)
        init = _pack(
            [fx.Float32(LOWEST)] * NT,
            [zero_f] * NT,
            [
                [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(DIM_TILES)]
                for _ in range(NT)
            ],
            _load_k(zero, slot0),
            _slot(one),
        )
        for it, state in range(zero, total_tiles, one, init=init):
            m_row, l_row, v_o, k_cur, next_slot = _unpack(state)
            tile = fx.Int32(it)
            if const_expr(short_rows):
                v_s, _ = _qk_stage(k_cur)
                # A row of two or three tiles spends a third of the kernel on the
                # prefetch the last tile issues for a tile that does not exist; the
                # guard costs a branch a tile, so only short rows take it.
                k_next = [fx.Vector.filled(4, 0, fx.Int32) for _ in range_constexpr(NK)]
                carried = zero
                if tile + one < total_tiles:
                    k_next = _load_k(tile + one, next_slot)
                    carried = _slot(tile + fx.Int32(2), raw=True)
            else:
                carried = _slot(tile + fx.Int32(2))
                p_next, sc_next = _k_addrs(tile + one, next_slot)
                k_next_scales = _k_scales(sc_next)
                v_s, k_next = _qk_stage(k_cur, next_k=p_next)
                k_next = k_next + [k_next_scales]
            m_new, l_new, o_new = _softmax_pv(tile, v_s, m_row, l_row, v_o)
            results = yield _pack(m_new, l_new, o_new, k_next, carried)
        m_row, l_row, v_o, _, _ = _unpack(results)

        # ---- Epilogue (OPUS store_o). Lane (g, s) holds O[head s][dims
        # DIMS_PER_WAVE w + 16n + 4g .. +4] of each head tile.
        dim0 = warp * DIMS_PER_WAVE + 4 * g
        live = s < fx.Int32(GL)
        if const_expr(single_split):
            # The CTA's output is one contiguous block: heads head0 .. head0 + GL of
            # the row. Stage it in LDS (the V tile is free: the loop ended on a
            # barrier) and store it linearly, 16 bytes a lane and 1 KB a wave, instead
            # of 64-byte pieces of 16 head rows.
            for ht in range_constexpr(NT):
                if const_expr(short_rows):
                    sink = sinks_early[ht]
                else:
                    sink = fx.ptr_load(
                        fx.add_offset(_gptr(sink_ptr, fx.Float32, 4), _head(ht))
                    ) * fx.Float32(LOG2E)
                m_final = fx.maxnumf(m_row[ht], sink)
                alpha = fx.exp2(m_row[ht] - m_final, fastmath="fast")
                l_final = l_row[ht] * alpha + fx.exp2(sink - m_final, fastmath="fast")
                scale = (l_final > zero_f).select(alpha / l_final, zero_f)
                o_row = (fx.Int32(HEAD_TILE * ht) + s) * fx.Int32(O_ROW_BYTES)
                for n in range_constexpr(DIM_TILES):
                    _lds_store(
                        v_off + o_row + (dim0 + W * n) * 2,
                        fx.BFloat16,
                        (v_o[ht][n] * _splat(scale, 4)).to(fx.BFloat16),
                    )
            gpu.barrier()
            out = _gptr(out_ptr, fx.Int32, 16)
            out_base = (fx.Int64(row) * fx.Int64(G) + fx.Int64(head0)) * fx.Int64(
                HEAD_DIM // 2
            )
            n_chunks = GL * (HEAD_DIM * 2 // 16)
            for i in range_constexpr((n_chunks + BLOCK_THREADS - 1) // BLOCK_THREADS):
                c = tid + fx.Int32(i * BLOCK_THREADS)
                h_c = c // fx.Int32(HEAD_DIM * 2 // 16)
                k_c = c % fx.Int32(HEAD_DIM * 2 // 16)
                if c < fx.Int32(n_chunks):
                    fx.ptr_store(
                        _lds_load_vec(
                            v_off + h_c * O_ROW_BYTES + k_c * 16, fx.Int32, 4
                        ),
                        fx.add_offset(out, out_base + fx.Int64(c * fx.Int32(4))),
                    )
        else:
            # The reduce's convention: m in log2 units and l in f32; O normalized by
            # l, in fp16 with a power-of-two scale per PART_BLOCK dims that brings
            # each block's max into [1, 2). A split with no keys leaves m = LOWEST,
            # l = 0, O = 0.
            part_o = _gptr(part_o_ptr, fx.Float16, 8)
            part_e = _gptr(part_o_ptr, fx.Int16, 2)
            for ht in range_constexpr(NT):
                part = (
                    fx.Int64(row) * fx.Int64(num_splits) + fx.Int64(split)
                ) * fx.Int64(G) + fx.Int64(_head(ht))
                inv_l = (l_row[ht] > zero_f).select(fx.Float32(1.0) / l_row[ht], zero_f)
                vals = [
                    v_o[ht][n] * _splat(inv_l, 4) for n in range_constexpr(DIM_TILES)
                ]
                amax = zero_f
                for n in range_constexpr(DIM_TILES):
                    for j in range_constexpr(4):
                        amax = fx.maxnumf(
                            amax, fx.maxnumf(vals[n][j], zero_f - vals[n][j])
                        )
                # Lanes s, s+16, s+32, s+48 hold this head's other dims in this wave.
                amax = fx.maxnumf(amax, amax.shuffle_xor(16, WAVE))
                amax = fx.maxnumf(amax, amax.shuffle_xor(32, WAVE))
                biased = (
                    fx.Vector.from_elements([amax], fx.Float32).bitcast(fx.Int32)[0]
                    >> fx.Int32(23)
                ) & fx.Int32(0xFF)
                down = fx.Vector.from_elements(
                    [(fx.Int32(254) - biased) << fx.Int32(23)], fx.Int32
                ).bitcast(fx.Float32)[0]
                if live:
                    for n in range_constexpr(DIM_TILES):
                        fx.ptr_store(
                            (vals[n] * _splat(down, 4)).to(fx.Float16),
                            fx.add_offset(
                                part_o, part * PART_ROW + fx.Int64(dim0 + W * n)
                            ),
                        )
                    if g == zero:
                        for b in range_constexpr(DIMS_PER_WAVE // PART_BLOCK):
                            fx.ptr_store(
                                fx.Int16(biased),
                                fx.add_offset(
                                    part_e,
                                    part * PART_ROW
                                    + fx.Int64(
                                        HEAD_DIM
                                        + warp * (DIMS_PER_WAVE // PART_BLOCK)
                                        + b
                                    ),
                                ),
                            )
                    if (warp == zero) & (g == zero):
                        fx.ptr_store(
                            m_row[ht],
                            fx.add_offset(_gptr(part_m_ptr, fx.Float32, 4), part),
                        )
                        fx.ptr_store(
                            l_row[ht],
                            fx.add_offset(_gptr(part_l_ptr, fx.Float32, 4), part),
                        )

    @flyc.jit
    def launch(
        q_ptr: fx.Pointer,
        q_scale_ptr: fx.Pointer,
        kv0_ptr: fx.Pointer,
        kv0_scale_ptr: fx.Pointer,
        kv1_ptr: fx.Pointer,
        kv1_scale_ptr: fx.Pointer,
        idx0_ptr: fx.Pointer,
        ip0_ptr: fx.Pointer,
        idx1_ptr: fx.Pointer,
        ip1_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        sink_ptr: fx.Pointer,
        num_rows: fx.Int32,
        num_splits: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            sparse_mla_v41_attn_kernel(
                q_ptr,
                q_scale_ptr,
                kv0_ptr,
                kv0_scale_ptr,
                kv1_ptr,
                kv1_scale_ptr,
                idx0_ptr,
                ip0_ptr,
                idx1_ptr,
                ip1_ptr,
                out_ptr,
                part_m_ptr,
                part_l_ptr,
                part_o_ptr,
                sink_ptr,
            ).launch(
                grid=(num_rows * HG, num_splits, 1),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

    return launch


REDUCE_THREADS = HEAD_DIM // CHUNK  # one wave, 8 dims each


@functools.cache
def build_sparse_mla_v41_reduce(*, heads: int, num_splits: int):
    """The split-merge kernel: one CTA a (row, head), lane d owning 8 output dims.

    The attention sink enters here, once: a term with max ``sink``, weight 1 and
    output 0. The split count is compile-time, so every partial load is issued up
    front.
    """
    G = heads
    NS = num_splits

    def _gptr(base, elem_ty, align):
        ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
        return fx.recast_iter(ty, base)

    @flyc.kernel(known_block_size=(REDUCE_THREADS, 1, 1))
    def sparse_mla_v41_reduce_kernel(
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        sink_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
    ):
        d = fx.Int32(gpu.thread_id("x")) * CHUNK
        row = fx.Int32(gpu.block_id("x"))
        head = fx.Int32(gpu.block_id("y"))
        part_m = _gptr(part_m_ptr, fx.Float32, 4)
        part_l = _gptr(part_l_ptr, fx.Float32, 4)
        part_o = _gptr(part_o_ptr, fx.Float16, 16)
        part_e = _gptr(part_o_ptr, fx.Int16, 2)
        sink = _gptr(sink_ptr, fx.Float32, 4)
        out = _gptr(out_ptr, fx.BFloat16, 16)
        zero_f = fx.Float32(0.0)
        neg_inf = fx.Float32(float("-inf"))

        parts = [
            (fx.Int64(row) * fx.Int64(NS) + fx.Int64(sp)) * fx.Int64(G) + fx.Int64(head)
            for sp in range_constexpr(NS)
        ]
        m_sp = [fx.ptr_load(fx.add_offset(part_m, p)) for p in parts]
        l_sp = [fx.ptr_load(fx.add_offset(part_l, p)) for p in parts]
        block = d // fx.Int32(PART_BLOCK)
        e_sp = [
            fx.ptr_load(
                fx.add_offset(part_e, p * PART_ROW + fx.Int64(HEAD_DIM + block))
            )
            for p in parts
        ]
        h_sp = [
            fx.Vector(
                fx.ptr_load(
                    fx.add_offset(part_o, p * PART_ROW + fx.Int64(d)),
                    result_type=fx.Vector.make_type(CHUNK, fx.Float16),
                )
            )
            for p in parts
        ]
        rocdl.sched_barrier(0)

        def _up(biased):
            """2**(biased - 127): undoes the store's scale."""
            return fx.Vector.from_elements(
                [fx.Int32(biased) << fx.Int32(23)], fx.Int32
            ).bitcast(fx.Float32)[0]

        o_sp = [
            h_sp[i].to(fx.Float32) * _splat(_up(e_sp[i])) for i in range_constexpr(NS)
        ]
        sink_h = fx.ptr_load(fx.add_offset(sink, head)) * fx.Float32(LOG2E)
        m_max = sink_h
        for sp in range_constexpr(NS):
            m_max = fx.maxnumf(m_max, m_sp[sp])
        m_safe = (m_max > neg_inf).select(m_max, zero_f)
        l_sum = fx.exp2(sink_h - m_safe, fastmath="fast")
        o_sum = fx.Vector.filled(CHUNK, 0.0, fx.Float32)
        for sp in range_constexpr(NS):
            w = l_sp[sp] * fx.exp2(m_sp[sp] - m_safe, fastmath="fast")
            l_sum = l_sum + w
            o_sum = o_sum + o_sp[sp] * _splat(w)  # partial O is normalized by its l
        inv = (l_sum > zero_f).select(fx.Float32(1.0) / l_sum, zero_f)
        fx.ptr_store(
            (o_sum * _splat(inv)).to(fx.BFloat16),
            fx.add_offset(
                out,
                (fx.Int64(row) * fx.Int64(G) + fx.Int64(head)) * HEAD_DIM + fx.Int64(d),
            ),
        )

    @flyc.jit
    def launch(
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        sink_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        num_rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            sparse_mla_v41_reduce_kernel(
                part_m_ptr, part_l_ptr, part_o_ptr, sink_ptr, out_ptr
            ).launch(grid=(num_rows, G, 1), block=(REDUCE_THREADS, 1, 1), stream=stream)

    return launch
