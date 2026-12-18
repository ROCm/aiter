# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# GEMM core adapted from amd-kernels PR #12 (moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/kernel.py, b682f71).
"""Ring-core GEMM1 / GEMM2 tiles of the fused small-input MegaMoE kernel.

A tile of ``bm`` rows runs its K loop fully unrolled with the FP4 weights as the
scaled MFMA's operand A, so a lane's accumulator holds four consecutive weight
columns of one tile row. The activation rows reach LDS by async DMA through an
``nbuf``-stage ring of 128-K steps, one 1 KiB slot per 16 rows and 64 K-bytes in
MFMA fragment order; a stage is reissued once the barrier of the step that read it
has passed. The weights of step ``k + pf`` are loaded during step ``k``, one load
every few MFMAs, in the order they are emitted. ``nbuf - 2 >= pf`` keeps the
in-order ``vmcnt`` wait of a weight load from draining the ring.

GEMM1 quantizes clamp-SwiGLU per 32 columns in registers and writes its output in
the fragment order GEMM2's ring copies: per 16-row block and 128-K step one
1 KiB slot for FP4 or two for FP8, and one scale dword per row and step.
"""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..communication_ops_utils import wave_uniform_i64
from ..dpp_utils import swap_max_f32
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import lds_vec_load
from ..tensor_shim import (
    buf_base_i64,
    buf_copy_atom,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .gemm_util import _e8m0_scale, _group_absmax, gated_act_f32

_STEP_K = 128
_SLOT = 1024
# Cache policy (sc0|nt) of GEMM1's weight-scale loads and output stores.
_G1_CM = 3


def _e8m0_scale_fp4(amax):
    """E8M0 exponent of a 1x32 group's |max| for MXFP4 (the staged A4W4 epilogue's: the |max| rounded to its
    nearest power of two, exponent - 2, at least 0) and the dequant scale cvt_scalef32_pk_fp4_f32 takes.
    """
    max_rounded = (amax.bitcast(fx.Int32) + fx.Int32(0x400000)) & fx.Int32(0xFF800000)
    e = (max_rounded >> fx.Int32(23)) - fx.Int32(2)
    e8m0 = (e > fx.Int32(0)).select(e, fx.Int32(0))
    return e8m0, (e8m0 << fx.Int32(23)).bitcast(fx.Float32)


def _load_w(buf, unit, soff_dw, cm, width=4):
    frag = fx.make_rmem_tensor(width, fx.Int32)
    if width == 1:
        src = fx.slice(fx.logical_divide(buf, fx.make_layout(1, 1)), (None, unit))
    else:
        src = fx.slice(buf, (unit, None))
    fx.copy(
        buf_copy_atom(4 * width, fx.Int32, cm), src, frag, soffset=fx.Int32(soff_dw)
    )
    v = Vec(frag.load())
    return v[0] if width == 1 else v


def _dma_view(addr, nbytes):
    return fx.logical_divide(
        ptr_buf_tensor(addr, fx.Int8, num_records_bytes=nbytes), fx.make_layout(1, 1)
    )


def _dma(atom, src, voff, lds_i8, lds_off, soff):
    dst = fx.make_view(fx.add_offset(lds_i8, lds_off), fx.make_layout(1, 1))
    fx.copy(atom, fx.slice(src, (None, voff)), dst, soffset=fx.Int32(soff))


def _lds_i32(lds_base, off, n):
    if n == 1:
        return fx.Int32(lds_vec_load(lds_base, off, T.i32, T.i32))
    return Vec(
        lds_vec_load(lds_base, off, Vec.make_type(n, fx.Int32), fx.Int32, align=16)
    )


def _mfma(atom, acc, w, a, sw, sa):
    wf = fx.make_rmem_tensor(len(w), fx.Int32)
    af = fx.make_rmem_tensor(len(a), fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    wf.store(w)
    af.store(a)
    cf.store(acc)
    fx.gemm(atom, cf, wf, af, cf, scale_a=sw, scale_b=sa)
    return cf.load()


def _lane_ids(unit_zero):
    tx = fx.thread_idx.x + unit_zero
    lane = tx % 64
    wave = fx.Int32(rocdl.readfirstlane(T.i32, tx // 64))
    return lane, lane % 16, lane // 16, wave


class _Ring:
    """One ring K loop: ``kt`` 128-K steps over ``mr`` 16-row tiles, ``a_bytes``
    activation bytes a row and step, ``n_mma`` MFMAs a row tile and step."""

    def __init__(self, *, kt, mr, a_bytes, n_mma, nw, pf, nbuf, act_mr=None):
        assert nbuf >= pf + 2 and 0 < pf < kt and nbuf <= kt
        self.kt, self.mr, self.a_bytes, self.n_mma = kt, mr, a_bytes, n_mma
        self.pf, self.nbuf = pf, nbuf
        self.slots = mr * a_bytes // 64
        # A stage of ``slots`` data slots that the waves do not split evenly (the FP4 unit of 96 rows: 6 slots for
        # 4 waves) is padded to whole waves; a padded slot copies a data slot (src_slot) and is never read.
        self.slots_pad = _ring_slots(mr, a_bytes, nw)
        self.pitch = self.slots_pad * _SLOT
        if act_mr:
            # The ring keeps the ``mr`` row tiles' stages (slots, pitch and so every DMA: each wave its own
            # slots); the K loop and the callers' row loops run the first ``act_mr`` row tiles only (self.mr
            # from here on).
            assert 0 < act_mr <= mr
            self.mr = act_mr

    def slot_ids(self, wave, nw):
        """The ring slots a wave issues each stage (waves share a slot when there are fewer slots than waves)."""
        if self.slots_pad < nw:
            return [wave & fx.Int32(self.slots_pad - 1)]
        return [wave + fx.Int32(nw * j) for j in range(self.slots_pad // nw)]

    def src_slot(self, d):
        """The data slot whose rows ring slot ``d`` copies: itself, or for a padded slot the data slot
        slots_pad - slots below it (a valid slot of the stage; nothing reads the padded copy).
        """
        if self.slots_pad == self.slots:
            return d
        return (d < fx.Int32(self.slots)).select(
            d, d - fx.Int32(self.slots_pad - self.slots)
        )

    @property
    def atom(self):
        return fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)

    def fragment(self, lds_base, lane, k, mi):
        """Row tile ``mi``'s activation operand at step ``k``: two slots (FP8) or one."""
        st = (k % self.nbuf) * self.pitch
        if self.a_bytes == 64:
            return _lds_i32(lds_base, fx.Int32(st + mi * _SLOT) + lane * 16, 4)
        lo = _lds_i32(lds_base, fx.Int32(st + 2 * mi * _SLOT) + lane * 16, 4)
        hi = _lds_i32(lds_base, fx.Int32(st + (2 * mi + 1) * _SLOT) + lane * 16, 4)
        return Vec.from_elements(
            [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
        )

    def run(
        self,
        *,
        issue,
        load_w,
        read_a,
        read_sa,
        mma,
        w_ring,
        a_ahead=True,
        sa_halves=False,
        row_done=None,
        row_lag=0,
    ):
        """The unrolled K loop. ``load_w(k)`` returns step ``k``'s weight loads as
        thunks and a ``finish`` giving its weights; ``w_ring`` holds the first ``pf``
        steps' weights, loaded by the caller. ``a_ahead`` False: a row tile's activation
        operand is read at its own MFMAs, not one row tile ahead (one operand live).
        ``sa_halves``: ``read_sa(k, lo, hi)`` reads the scales of row tiles lo..hi-1, half
        of them at the step's head and half ahead of its second half.
        ``row_done(mi, acc_mi)``: traced once per row tile with its final accumulators, in the last
        step right after row tile mi + ``row_lag``'s MFMAs (the last ``row_lag`` row tiles after the
        loop, in row order); the result is then not to be read."""
        kt, mr, pf, nbuf = self.kt, self.mr, self.pf, self.nbuf
        assert row_done is None or 0 < row_lag < mr
        for t in range(nbuf - 1):
            issue(t)
        w_ring = list(w_ring)
        acc = [
            [fx.full(4, 0.0, fx.Float32) for _ in range(self.n_mma)] for _ in range(mr)
        ]
        rocdl.wait_asyncmark(nbuf - 2)
        fx.gpu.barrier()
        nxt = read_a(0, 0) if a_ahead else None
        issue(nbuf - 1)
        for k in range(kt):
            w = w_ring.pop(0)
            sa = (
                read_sa(k, 0, mr // 2) + [None] * (mr - mr // 2)
                if sa_halves
                else read_sa(k)
            )
            pieces, finish = load_w(k + pf) if k + pf < kt else ([], None)
            gap = max(1, mr * self.n_mma // max(len(pieces), 1))
            n = 0
            for mi in range(mr):
                if sa_halves and mi == mr // 2 - 1:
                    sa[mr // 2 :] = read_sa(k, mr // 2, mr)
                cur = nxt if a_ahead else read_a(k, mi)
                if mi + 1 < mr:
                    if a_ahead:
                        nxt = read_a(k, mi + 1)
                elif k + 1 < kt:
                    rocdl.wait_asyncmark(min(nbuf - 2, kt - 2 - k))
                    rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if a_ahead:
                        nxt = read_a(k + 1, 0)
                    if k + nbuf < kt:
                        issue(k + nbuf)
                for c in range(self.n_mma):
                    if pieces and n % gap == 0:
                        pieces.pop(0)()
                    n += 1
                    acc[mi][c] = mma(k, mi, c, acc[mi][c], w, cur, sa)
                    rocdl.sched_barrier(0)
                if row_done is not None and k == kt - 1 and mi >= row_lag:
                    row_done(mi - row_lag, acc[mi - row_lag])
            for p in pieces:
                p()
            if finish is not None:
                w_ring.append(finish())
        if row_done is not None:
            for mi in range(mr - row_lag, mr):
                row_done(mi, acc[mi])
        return acc


def load_all(step):
    pieces, finish = step
    for p in pieces:
        p()
    return finish()


def _w_scale_pairs(kt):
    return [None] * ((kt + 1) // 2)


def _ring_slots(mr, a_bytes, nw):
    """Slots of a ring stage of ``mr`` 16-row tiles of ``a_bytes`` a row: the data slots, padded to whole waves
    when the waves do not split them evenly (at most as many padded slots as data slots).
    """
    slots = mr * a_bytes // 64
    if slots % nw == 0 or nw % slots == 0:
        return slots
    padded = ceildiv(slots, nw) * nw
    assert padded - slots <= slots
    return padded


def _scale_word_atoms(a_type):
    """[opsel_a][opsel_b] scaled MFMAs for 4-K-step activation scale words: the weight scale's byte opsel_a as
    the plain atoms', the activation scale word's byte opsel_b (k % 4)."""
    return [
        [
            fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16, 16, 128, fx.Float4E2M1FN, a_type, opsel_a=o, opsel_b=b
                )
            )
            for b in range(4)
        ]
        for o in range(4)
    ]


def _held_scale_words(lds_base, words, k, lo, hi, addr):
    """Row tiles lo..hi-1's activation scale words of the 4 K steps k & ~3 .. + 3: read from LDS at
    ``addr(mi, k & ~3)`` at the first of them and held in ``words`` (one a row tile) for the other 3.
    """
    if k % 4 == 0:
        for mi in range(lo, hi):
            words[mi] = _lds_i32(lds_base, addr(mi, k & ~3), 1)
    return [words[mi] for mi in range(lo, hi)]


def _rounds(nbytes, nw):
    return ceildiv(ceildiv(nbytes, _SLOT), nw)


def gemm1_ring_lds_bytes(*, a_fp4, model_dim, bm, nw, nbuf):
    """LDS bytes of make_ring_gemm1's ring (padded stages, _ring_slots) and scale tile."""
    return (
        nbuf * _ring_slots(bm // 16, _STEP_K // (2 if a_fp4 else 1), nw) * _SLOT
        + _rounds(bm * model_dim // 32, nw) * nw * _SLOT
    )


def gemm2_ring_lds_bytes(*, inter_dim, bm, nw, nbuf):
    """LDS bytes of make_ring_gemm2's ring and scale tile."""
    return nbuf * bm * _STEP_K + _rounds(bm * inter_dim // 32, nw) * nw * _SLOT


def make_ring_gemm1(
    *,
    a_fp4,
    model_dim,
    inter_dim,
    tile_n,
    nw,
    bm,
    pf,
    nbuf,
    w_cm,
    swiglu_limit,
    act="silu",
    tile_rows=None,
    tight=0,
    sw_cm=_G1_CM,
    q_cm=_G1_CM,
    act_rows=None,
    map_cm=None,
    q_fp4=False,
    situ=(1.0, 1.0),
    w_fp8=False,
):
    """GEMM1 + ``act`` (gated_act_f32; ``situ``: SiTUv2's (beta, linear_beta)) + MXFP8 quant of one unit
    (``bm`` rows x ``tile_n // 2`` intermediate columns), traced in the kernel by the returned ``tile``; its
    output m-tiles are ``tile_rows`` (default ``bm``) rows apart. ``tight`` (FusedStage1Knobs.epi_tight).
    ``act_rows`` (for m-tiles of at most that many rows): the unit of ``bm`` rows with its ring, DMA (the rows
    past the m-tile's are masked as ever), weight loads and K order, but only the first ``act_rows`` rows' MFMAs,
    activation, quantization and stores. ``map_cm``: the cache modifier of the srcmap slot word loads (activation
    and scale slots), which then follow ``tile``'s ``pre_rows``; None: plain loads.
    ``q_fp4`` (the A4W4 unit; with ``a_fp4``): the output is MXFP4 (E2M1 nibbles, the E8M0 scale of a 32-column
    group as the staged A4W4 epilogue's: amax rounded to its nearest power of two, exponent - 2, at least 0) in
    make_ring_gemm2 a_fp4's layout: 1 KiB per 16 rows and 128-column step, the 16 bytes of lane (g, r) the
    32 columns of group g of row r in order (low nibble first); m-tiles tile_rows * inter_dim / 2 bytes apart.
    With 128-row m-tiles its scales go in words of 4 K steps: the input scales arrive transposed (the lane reads
    word 4 (k // 4) + q16 of its row every 4 steps and the MFMA picks byte k % 4), and the output scale byte of
    group sg of row r goes to (sg // 16) * 256 + (sg % 4) * 64 + r * 4 + (sg // 4) % 4 of the row tile's bytes
    (one word: 4 consecutive GEMM2 K steps, make_ring_gemm2 a_fp4's). Its 128-row unit also swizzles the scale
    tile's 16-byte chunks in LDS (row r's chunk col holds chunk col ^ ((r >> 2) & 3)) and forms each row tile's
    epilogue in the last K step, right after the next row tile's MFMAs (_Ring.run row_done).
    """
    assert not q_fp4 or a_fp4, "q_fp4: the A4W4 unit (FP4 activations in)"
    tile_rows = tile_rows or bm
    # The A4W4 unit of 128-row m-tiles: 4-K-step scale words, and at 128 rows the swizzled scale tile and the row
    # tile epilogues inside the K loop. (A legacy FP4-in unit, a_fp4 without q_fp4, keeps the plain layouts.)
    wide = q_fp4 and tile_rows == 128
    sf_xor = wide and bm == 128
    row_lag = 1 if sf_xor else 0
    n_wave = tile_n // nw
    ni = n_wave // 32
    assert n_wave % 64 == 0 and model_dim % 512 == 0
    ring = _Ring(
        kt=model_dim // _STEP_K,
        mr=bm // 16,
        a_bytes=_STEP_K // (2 if a_fp4 else 1),
        n_mma=2 * ni,
        nw=nw,
        pf=pf,
        nbuf=nbuf,
        **({"act_mr": act_rows // 16} if act_rows else {}),
    )
    row_bytes = model_dim // (2 if a_fp4 else 1)
    sc_row = model_dim // 32
    sc_chunks = sc_row // 16
    sc_rounds = _rounds(bm * sc_row, nw)
    sc_base = nbuf * ring.pitch
    kt2 = inter_dim // _STEP_K
    # The words of 4 K steps: one 16-byte scale chunk a row's 4 lanes (q16) of a group of 4 steps.
    assert not wide or (kt2 % 4 == 0 and ring.kt % 4 == 0 and sc_chunks * 4 == ring.kt)
    # sf_xor: row * sc_row leaves byte bits 4-5 (the chunk inside its group of 4) clear.
    assert not sf_xor or (
        not act_rows and ring.mr == 8 and sc_chunks == 12 and sc_row % 64 == 0
    )
    a_type = fx.Float4E2M1FN if a_fp4 else fx.Float8E4M3FN
    w_type = fx.Float8E4M3FN if w_fp8 else fx.Float4E2M1FN
    atoms = [
        fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, w_type, a_type, opsel_a=o, opsel_b=0)
        )
        for o in range(4)
    ]
    atoms_sf4 = _scale_word_atoms(a_type) if wide else None

    def tile(
        *,
        lds_base,
        lds_i8,
        x,
        sx,
        w,
        sw,
        q,
        qs,
        srcmap,
        x_token,
        scale_token,
        x_bytes,
        expert,
        m_tile,
        n_tile,
        tile_row_base,
        rows,
        row_stride,
        slot_of=None,
        row_ok=None,
        pre_rows=None,
    ):
        """``x`` / ``sx``: the token rows and their scales (``x_token`` bytes /
        ``scale_token`` 16-byte groups into them, out of bounds from ``x_bytes``);
        ``srcmap``: the slot words; ``q`` / ``qs``: the GEMM1 output and scales. Tile
        row r is slot ``tile_row_base + r * row_stride`` (``slot_of(r)`` when given), real below ``rows``
        (where ``row_ok(r)`` when given). ``pre_rows`` (the arrive dispatch): called after the first
        weight loads are issued and before the first load of a slot word or a row."""
        assert map_cm is None or pre_rows is not None, "map_cm: after pre_rows"

        def real(r):
            return row_ok(r) if row_ok is not None else r < rows

        def slot(r):
            return slot_of(r) if slot_of is not None else tile_row_base + r * row_stride

        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        x_view = _dma_view(x, x_bytes)
        sx_view = _dma_view(sx, x_bytes)
        if w_fp8:
            w_e_addr = fx.Int64(
                wave_uniform_i64(
                    buf_base_i64(w)
                    + fx.Int64(expert) * fx.Int64(2 * inter_dim * model_dim)
                )
            )
            wbuf = ptr_buf_tensor(w_e_addr, fx.Int32, unit_elems=4)
        else:
            wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)

        a_rows = []
        for d in ring.slot_ids(wave, nw):
            if a_fp4:
                # (A padded slot of the 96-row FP4 unit copies the rows of a data slot: ring.src_slot.)
                a_rows.append((d, ring.src_slot(d) * 16 + l16, q16 * 16))
            else:
                a_rows.append(
                    (
                        d,
                        (d >> fx.Int32(1)) * 16 + l16,
                        (d & fx.Int32(1)) * 64 + q16 * 16,
                    )
                )
        sc_rows = []
        for qr in range(sc_rounds):
            chunk = (wave + fx.Int32(nw * qr)) * 64 + lane
            r = chunk // fx.Int32(sc_chunks)
            sc_rows.append(
                (fx.Int32(nw * qr) + wave, r, chunk - r * fx.Int32(sc_chunks))
            )

        def map_word(index):
            # The rows a peer has stored since this CTA's last look at the line: a read past the caches.
            if map_cm is None:
                return srcmap[index]
            return fx.Int32(buf_copy_load(srcmap, index, cache_modifier=map_cm))

        def slot_words():
            return [map_word(slot(r)) & fx.Int32(0xFFFFFF) for _d, r, _o in a_rows] + [
                map_word(slot((r < fx.Int32(bm)).select(r, fx.Int32(bm - 1))))
                & fx.Int32(0xFFFFFF)
                for _c, r, _o in sc_rows
            ]

        if pre_rows is None:
            words = slot_words()

        blk0_local = n_tile * fx.Int32(tile_n // 16) + wave * fx.Int32(n_wave // 16)
        blk0 = expert * fx.Int32(2 * inter_dim // 16) + blk0_local
        w_blk0 = blk0_local if w_fp8 else blk0
        w_unit = [
            [
                (w_blk0 + fx.Int32(2 * j + gu))
                * fx.Int32(model_dim if w_fp8 else model_dim // 2)
                + q16 * 16
                + l16
                for gu in range(2)
            ]
            for j in range(ni)
        ]
        sw_unit = [
            ((blk0 >> fx.Int32(1)) + fx.Int32(j)) * fx.Int32(model_dim // 4) + lane
            for j in range(ni)
        ]
        sw_pairs = _w_scale_pairs(ring.kt)
        # The FP8 unit of 8 row tiles has no register for an address a weight load: one lane offset for all of
        # them, the block's (wave-uniform) offset in the load's scalar offset. (The A4W4 unit's too.)
        w_soff = (not a_fp4 or q_fp4) and ring.mr > 4
        if w_soff:
            w_blk = [
                [
                    (w_blk0 + fx.Int32(2 * j + gu))
                    * fx.Int32(model_dim * (4 if w_fp8 else 2))
                    for gu in range(2)
                ]
                for j in range(ni)
            ]
            sw_blk = [
                ((blk0 >> fx.Int32(1)) + fx.Int32(j)) * fx.Int32(model_dim // 4)
                for j in range(ni)
            ]

        def load_w(k):
            if w_fp8:
                lo_box = [[None] * 2 for _ in range(ni)]
                hi_box = [[None] * 2 for _ in range(ni)]
                pieces = []
                for j in range(ni):
                    for gu in range(2):

                        def piece_lo(j=j, gu=gu):
                            if w_soff:
                                lo_box[j][gu] = _load_w(
                                    wbuf,
                                    lane,
                                    w_blk[j][gu] + fx.Int32((2 * k) * 256),
                                    w_cm,
                                )
                            else:
                                lo_box[j][gu] = _load_w(
                                    wbuf, w_unit[j][gu], (2 * k) * 256, w_cm
                                )

                        def piece_hi(j=j, gu=gu):
                            if w_soff:
                                hi_box[j][gu] = _load_w(
                                    wbuf,
                                    lane,
                                    w_blk[j][gu] + fx.Int32((2 * k + 1) * 256),
                                    w_cm,
                                )
                            else:
                                hi_box[j][gu] = _load_w(
                                    wbuf, w_unit[j][gu], (2 * k + 1) * 256, w_cm
                                )

                        pieces.append(piece_lo)
                        pieces.append(piece_hi)
            else:
                box = [[None] * 2 for _ in range(ni)]
                pieces = []
                for j in range(ni):
                    for gu in range(2):

                        def piece(j=j, gu=gu):
                            if w_soff:
                                box[j][gu] = _load_w(
                                    wbuf, lane, w_blk[j][gu] + fx.Int32(k * 256), w_cm
                                )
                            else:
                                box[j][gu] = _load_w(wbuf, w_unit[j][gu], k * 256, w_cm)

                        pieces.append(piece)
            if k % 2 == 0:

                def scales():
                    if w_soff:
                        sw_pairs[k // 2] = [
                            _load_w(
                                swbuf,
                                lane,
                                sw_blk[j] + fx.Int32((k // 2) * 64),
                                sw_cm,
                                1,
                            )
                            for j in range(ni)
                        ]
                        return
                    sw_pairs[k // 2] = [
                        _load_w(swbuf, sw_unit[j], (k // 2) * 64, sw_cm, 1)
                        for j in range(ni)
                    ]

                pieces.append(scales)
            if w_fp8:
                return pieces, lambda: [
                    [
                        Vec.from_elements(
                            [lo_box[j][gu][i] for i in range(4)]
                            + [hi_box[j][gu][i] for i in range(4)],
                            fx.Int32,
                        )
                        for gu in range(2)
                    ]
                    for j in range(ni)
                ]
            return pieces, lambda: box

        w_ring = [load_all(load_w(k)) for k in range(pf)]
        if pre_rows is not None:
            pre_rows()
            words = slot_words()
        a_src = [
            (
                d,
                real(r).select(x_token + word * fx.Int32(row_bytes) + k_off, x_bytes),
            )
            for (d, r, k_off), word in zip(a_rows, words)
        ]
        sc_src = [
            (
                c,
                real(r).select(
                    (
                        scale_token
                        + word * fx.Int32(sc_chunks)
                        + (col ^ ((r >> fx.Int32(2)) & fx.Int32(3)) if sf_xor else col)
                    )
                    * 16,
                    x_bytes,
                ),
            )
            for (c, r, col), word in zip(sc_rows, words[len(a_rows) :])
        ]

        def issue(t):
            if t >= ring.kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    x_view,
                    src,
                    lds_i8,
                    fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                    t * ring.a_bytes,
                )
            if t == 0:
                for c, src in sc_src:
                    _dma(
                        ring.atom,
                        sx_view,
                        src,
                        lds_i8,
                        fx.Int32(sc_base) + c * _SLOT,
                        0,
                    )
            rocdl.asyncmark()

        def sa_off(mi, k):
            if not sf_xor:
                return fx.Int32(sc_base + mi * 16 * sc_row + k * 4) + l16 * sc_row
            # Byte k * 4 of row mi * 16 + l16 lands in chunk (k >> 2) ^ ((l16 >> 2) & 3): bits 4-5 of the row
            # offset carry the lane's group, those of k * 4 flip them.
            row = l16 * sc_row + ((l16 << fx.Int32(2)) & fx.Int32(48))
            m = k * 4 & 48
            return fx.Int32(sc_base + mi * 16 * sc_row + k * 4 - m) + (
                row ^ fx.Int32(m) if m else row
            )

        # wide: the lane's transposed word (q16) of the row's 16-byte chunk of steps k & ~3 .. + 3 (the scale tile is
        # written once, ahead of the K loop).
        sf4_words = [None] * ring.mr

        def read_sa(k, lo=0, hi=ring.mr):
            if wide:
                return _held_scale_words(
                    lds_base,
                    sf4_words,
                    k,
                    lo,
                    hi,
                    lambda mi, k4: sa_off(mi, k4) + q16 * fx.Int32(4),
                )
            return [
                (_lds_i32(lds_base, sa_off(mi, k), 1) >> (q16 * 8)) & fx.Int32(255)
                for mi in range(lo, hi)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            j, gu = c // 2, c % 2
            if wide:
                return _mfma(
                    atoms_sf4[(k % 2) * 2 + gu][k % 4],
                    acc,
                    wk[j][gu],
                    a,
                    sw_pairs[k // 2][j],
                    sa[mi],
                )
            return _mfma(
                atoms[(k % 2) * 2 + gu], acc, wk[j][gu], a, sw_pairs[k // 2][j], sa[mi]
            )

        def epi_ctx():
            if q_fp4:
                q_tile = ptr_buf_tensor(
                    buf_base_i64(q)
                    + fx.Int64(m_tile) * fx.Int64(tile_rows * inter_dim // 2),
                    fx.Int16,
                    num_records_bytes=bm * inter_dim // 2,
                )
            else:
                q_tile = ptr_buf_tensor(
                    buf_base_i64(q)
                    + fx.Int64(m_tile) * fx.Int64(tile_rows * inter_dim),
                    fx.Int32,
                    num_records_bytes=bm * inter_dim,
                )
            qs_tile = ptr_buf_tensor(
                buf_base_i64(qs)
                + fx.Int64(m_tile) * fx.Int64(tile_rows * inter_dim // 32),
                fx.Int8,
                num_records_bytes=bm * inter_dim // 32,
            )
            c16_0 = n_tile * fx.Int32(tile_n // 32) + wave * fx.Int32(n_wave // 32)
            c64 = fx.Int32(64)
            return q_tile, qs_tile, c16_0, c64

        def row_epi(ctx, mi, acc_mi):
            q_tile, qs_tile, c16_0, c64 = ctx
            ok = real(fx.Int32(mi * 16) + l16)
            for g in range(ni // 2):
                y = []
                for t in range(2):
                    gate = Vec(acc_mi[(2 * g + t) * 2])
                    up = Vec(acc_mi[(2 * g + t) * 2 + 1])
                    if q_fp4:
                        # Match the routed gate/up boundary: BF16 before the
                        # clamp, FP32 SwiGLU, then a single MXFP4 quantization.
                        gate = gate.to(fx.BFloat16).to(fx.Float32)
                        up = up.to(fx.BFloat16).to(fx.Float32)
                    y.append(
                        [
                            gated_act_f32(
                                gate[v],
                                up[v],
                                act,
                                swiglu_limit,
                                afn=bool(tight & 1),
                                situ=situ,
                            )
                            for v in range(4)
                        ]
                    )
                if tight & 2:
                    amax = fx.math.absf(y[0][0])
                    for v in (y[0] + y[1])[1:]:
                        amax = amax.maximumf(fx.math.absf(v))
                    amax = swap_max_f32(amax)
                else:
                    amax = _group_absmax(y[0] + y[1], (16, 32), c64)
                if q_fp4:
                    e8m0, dequant = _e8m0_scale_fp4(amax)
                    for t in range(2):
                        # Raw CDNA4 scaled conversion: no packed E2M1 pair
                        # selector in fx.Vector.to; two v_cvt_scalef32_pk_fp4_f32 per short.
                        lo = rocdl.cvt_scalef32_pk_fp4_f32(
                            T.i32, fx.Int32(0), y[t][0], y[t][1], dequant, 0
                        )
                        pk = fx.Int32(
                            rocdl.cvt_scalef32_pk_fp4_f32(
                                T.i32, lo, y[t][2], y[t][3], dequant, 1
                            )
                        )
                        # Lane (g, r)'s 16 bytes of the 128-column step hold group g's 32 columns of row r:
                        # 16-column block c16 at byte 8 * (c16 & 1), the lane's 4 of them at 2 * q16.
                        c16 = c16_0 + fx.Int32(2 * g + t)
                        off = (
                            (fx.Int32(mi * kt2) + (c16 >> fx.Int32(3))) * 512
                            + (((c16 >> fx.Int32(1)) & fx.Int32(3)) * 16 + l16) * 8
                            + (c16 & fx.Int32(1)) * 4
                            + q16
                        )
                        buf_copy_store(
                            q_tile,
                            ok.select(off, fx.Int32(bm * inter_dim // 4)),
                            pk.to(fx.Int16),
                            fx.Int16,
                            cache_modifier=q_cm,
                        )
                else:
                    e8m0, quant = _e8m0_scale(amax)
                    for t in range(2):
                        q0 = y[t][0] * quant
                        lo = rocdl.cvt_pk_fp8_f32(
                            T.i32,
                            q0,
                            y[t][1] * quant,
                            q0.bitcast(fx.Int32) if tight & 2 else fx.Int32(0),
                            False,
                        )
                        pk = fx.Int32(
                            rocdl.cvt_pk_fp8_f32(
                                T.i32, y[t][2] * quant, y[t][3] * quant, lo, True
                            )
                        )
                        c16 = c16_0 + fx.Int32(2 * g + t)
                        off = (
                            (fx.Int32(mi * kt2) + (c16 >> fx.Int32(3))) * 512
                            + ((c16 >> fx.Int32(2)) & fx.Int32(1)) * 256
                            + ((c16 & fx.Int32(3)) * 16 + l16) * 4
                            + q16
                        )
                        buf_copy_store(
                            q_tile,
                            ok.select(off, fx.Int32(bm * inter_dim // 4)),
                            pk,
                            fx.Int32,
                            cache_modifier=q_cm,
                        )
                sg = (c16_0 >> fx.Int32(1)) + fx.Int32(g)
                if wide:
                    s_off = (
                        fx.Int32(mi * kt2 * 64)
                        + (sg >> fx.Int32(4)) * 256
                        + (sg & fx.Int32(3)) * 64
                        + l16 * 4
                        + ((sg >> fx.Int32(2)) & fx.Int32(3))
                    )
                else:
                    s_off = (
                        fx.Int32(mi * kt2 * 64)
                        + (sg >> fx.Int32(2)) * 64
                        + l16 * 4
                        + (sg & fx.Int32(3))
                    )
                buf_copy_store(
                    qs_tile,
                    (ok & (q16 == fx.Int32(0))).select(
                        s_off, fx.Int32(bm * inter_dim // 32)
                    ),
                    e8m0.to(fx.Int8),
                    fx.Int8,
                    cache_modifier=q_cm,
                )

        row_ctx = []

        def row_done(mi, acc_mi):
            # The output tiles are formed at the first row tile's epilogue (the last K step), not held through it.
            if not row_ctx:
                row_ctx.append(epi_ctx())
            row_epi(row_ctx[0], mi, acc_mi)

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
            a_ahead=a_fp4 or ring.mr <= 4,
            sa_halves=w_soff,
            **({"row_done": row_done, "row_lag": row_lag} if row_lag else {}),
        )
        if not row_lag:
            ctx = epi_ctx()
            for mi in range(ring.mr):
                row_epi(ctx, mi, acc[mi])

    return tile


def make_ring_gemm2(
    *,
    model_dim,
    inter_dim,
    bm,
    bn,
    nw,
    pf,
    nbuf,
    tile_rows=None,
    lean2=False,
    act_rows=None,
    a_fp4=False,
    w_fp8=False,
):
    """GEMM2 of one unit (``bm`` rows x ``bn`` hidden columns of an m-tile of
    ``tile_rows``, default ``bm``), traced in the kernel.

    Returns ``(start, run)``: ``start`` issues the first ``pf`` steps' weight loads
    (they do not depend on GEMM1), ``run`` the rest, each with its weight cache
    policy ``w_cm``. The accumulators are transposed fragments
    (``p2p_scatter_epilog`` ``acc_t``). ``lean2`` (the unit of 8 row tiles next to a second CTA on
    its CU; as make_ring_gemm1's FP8 unit of 8 row tiles): one lane offset for every weight load (the
    block's offset in the load's scalar offset), the activation operand read at its own MFMAs and the
    scales in two halves: the same loads, MFMAs and K order with fewer live registers. ``start`` and
    ``run`` each take their own instance's ``lean2``.
    ``act_rows`` (as make_ring_gemm1's): ``run`` stages the ``bm`` rows and accumulates the first ``act_rows``
    only (its result has ``act_rows // 16`` row tiles).
    ``a_fp4`` (the A4W4 unit): the activations are MXFP4 in make_ring_gemm1 q_fp4's layout (1 KiB per 16 rows
    and step, m-tiles tile_rows * inter_dim / 2 bytes apart): one ring slot a row tile and step (padded stages,
    _ring_slots), FP4 x FP4 MFMAs; the weights and K order are the FP8 activations'. With 128-row m-tiles its
    scales are make_ring_gemm1 q_fp4's 4-K-step words: the lane's word of steps k & ~3 .. + 3 is read every 4
    steps and the MFMA picks byte k % 4; a ``lean2`` unit then reads the activation operand one row tile ahead.
    """
    tile_rows = tile_rows or bm
    # The A4W4 unit of 128-row m-tiles (a narrow a_fp4 unit keeps the plain scale layout).
    wide = a_fp4 and tile_rows == 128
    run_reads = {"a_ahead": False, "sa_halves": True} if lean2 else {}
    if wide and lean2:
        run_reads = {"a_ahead": True, "sa_halves": True}
    ni = bn // 16 // nw
    assert ni % 2 == 0 and inter_dim % 256 == 0
    ring = _Ring(
        kt=inter_dim // _STEP_K,
        mr=bm // 16,
        a_bytes=_STEP_K // (2 if a_fp4 else 1),
        n_mma=ni,
        nw=nw,
        pf=pf,
        nbuf=nbuf,
        **({"act_mr": act_rows // 16} if act_rows else {}),
    )
    kc = inter_dim // 256
    sc_bytes = bm * inter_dim // 32
    sc_rounds = _rounds(sc_bytes, nw)
    sc_base = nbuf * ring.pitch
    a_type = fx.Float4E2M1FN if a_fp4 else fx.Float8E4M3FN
    w_type = fx.Float8E4M3FN if w_fp8 else fx.Float4E2M1FN
    atoms = [
        fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16, 16, 128, w_type, a_type, opsel_a=o, opsel_b=0
            )
        )
        for o in range(4)
    ]
    assert not wide or ring.kt % 4 == 0
    atoms_sf4 = _scale_word_atoms(a_type) if wide else None

    def start(*, expert, n_block, unit_zero, w, sw, w_cm):
        lane, l16, q16, wave = _lane_ids(unit_zero)
        if w_fp8:
            w_e_addr = fx.Int64(
                wave_uniform_i64(
                    buf_base_i64(w) + fx.Int64(expert) * fx.Int64(model_dim * inter_dim)
                )
            )
            wbuf = ptr_buf_tensor(w_e_addr, fx.Int32, unit_elems=4)
        else:
            wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)
        blk0_local = n_block * fx.Int32(bn // 16) + wave * fx.Int32(ni)
        blk0 = expert * fx.Int32(model_dim // 16) + blk0_local
        w_blk0 = blk0_local if w_fp8 else blk0
        w_unit = [
            (w_blk0 + fx.Int32(j)) * fx.Int32(inter_dim if w_fp8 else inter_dim // 2)
            + q16 * 16
            + l16
            for j in range(ni)
        ]
        sw_unit = [
            ((blk0 >> fx.Int32(1)) + fx.Int32(p)) * fx.Int32(kc * 64) + q16 * 16 + l16
            for p in range(ni // 2)
        ]
        sw_pairs = _w_scale_pairs(ring.kt)
        if lean2:
            # The block's (wave-uniform) offset goes in the load's scalar offset and every load indexes by
            # the lane (= q16 * 16 + l16).
            w_blk = [
                (w_blk0 + fx.Int32(j)) * fx.Int32(inter_dim * (4 if w_fp8 else 2))
                for j in range(ni)
            ]
            sw_blk = [
                ((blk0 >> fx.Int32(1)) + fx.Int32(p)) * fx.Int32(kc * 64)
                for p in range(ni // 2)
            ]

        def load_w(k, cm, pairs):
            if w_fp8:
                lo_box = [None] * ni
                hi_box = [None] * ni
                pieces = []
                for j in range(ni):

                    def piece_lo(j=j):
                        if lean2:
                            lo_box[j] = _load_w(
                                wbuf, lane, w_blk[j] + fx.Int32((2 * k) * 256), cm
                            )
                        else:
                            lo_box[j] = _load_w(wbuf, w_unit[j], (2 * k) * 256, cm)

                    def piece_hi(j=j):
                        if lean2:
                            hi_box[j] = _load_w(
                                wbuf, lane, w_blk[j] + fx.Int32((2 * k + 1) * 256), cm
                            )
                        else:
                            hi_box[j] = _load_w(wbuf, w_unit[j], (2 * k + 1) * 256, cm)

                    pieces.append(piece_lo)
                    pieces.append(piece_hi)
            else:
                box = [None] * ni
                pieces = []
                for j in range(ni):

                    def piece(j=j):
                        if lean2:
                            box[j] = _load_w(
                                wbuf, lane, w_blk[j] + fx.Int32(k * 256), cm
                            )
                        else:
                            box[j] = _load_w(wbuf, w_unit[j], k * 256, cm)

                    pieces.append(piece)
            if k % 2 == 0:

                def scales():
                    if lean2:
                        pairs[k // 2] = [
                            _load_w(
                                swbuf, lane, sw_blk[p] + fx.Int32((k // 2) * 64), 0, 1
                            )
                            for p in range(ni // 2)
                        ]
                    else:
                        pairs[k // 2] = [
                            _load_w(swbuf, sw_unit[p], (k // 2) * 64, 0, 1)
                            for p in range(ni // 2)
                        ]

                pieces.append(scales)
            if w_fp8:
                return pieces, lambda: [
                    Vec.from_elements(
                        [lo_box[j][i] for i in range(4)]
                        + [hi_box[j][i] for i in range(4)],
                        fx.Int32,
                    )
                    for j in range(ni)
                ]
            return pieces, lambda: box

        w_ring = [load_all(load_w(k, w_cm, sw_pairs)) for k in range(pf)]
        return (lane, l16, q16, wave, load_w, sw_pairs), w_ring

    def run(ctx, w_ring, *, lds_base, lds_i8, m_tile, aq, ascale, w_cm):
        lane, l16, q16, wave, load_w, sw_pairs = ctx
        sw_pairs = list(sw_pairs)
        a_row = inter_dim // (2 if a_fp4 else 1)
        a_view = _dma_view(
            buf_base_i64(aq) + fx.Int64(m_tile) * fx.Int64(tile_rows * a_row),
            bm * a_row,
        )
        s_view = _dma_view(
            buf_base_i64(ascale)
            + fx.Int64(m_tile) * fx.Int64(tile_rows * inter_dim // 32),
            sc_bytes,
        )
        a_src = []
        for d in ring.slot_ids(wave, nw):
            if a_fp4:
                # Slot d: row tile d's step (a padded slot of the 96-row unit: a data slot's, ring.src_slot).
                a_src.append((d, ring.src_slot(d) * (ring.kt * _SLOT) + lane * 16))
            else:
                a_src.append(
                    (
                        d,
                        (d >> fx.Int32(1)) * (ring.kt * 2 * _SLOT)
                        + (d & fx.Int32(1)) * _SLOT
                        + lane * 16,
                    )
                )

        def issue(t):
            if t >= ring.kt:
                return
            for d, src in a_src:
                _dma(
                    ring.atom,
                    a_view,
                    src,
                    lds_i8,
                    fx.Int32((t % nbuf) * ring.pitch) + d * _SLOT,
                    t * ring.a_bytes * 16,
                )
            if t == 0:
                for qr in range(sc_rounds):
                    c = wave + fx.Int32(nw * qr)
                    _dma(
                        ring.atom,
                        s_view,
                        c * _SLOT + lane * 16,
                        lds_i8,
                        fx.Int32(sc_base) + c * _SLOT,
                        0,
                    )
            rocdl.asyncmark()

        # wide: row tile mi's 64 bytes of steps k & ~3 .. + 3 hold its rows' words (row l16, lane q16's byte k % 4).
        sf4_words = [None] * ring.mr

        def read_sa(k, lo=0, hi=ring.mr):
            if wide:
                return _held_scale_words(
                    lds_base,
                    sf4_words,
                    k,
                    lo,
                    hi,
                    lambda mi, k4: fx.Int32(sc_base + (mi * ring.kt + k4) * 64)
                    + lane * 4,
                )
            return [
                (
                    _lds_i32(
                        lds_base,
                        fx.Int32(sc_base + (mi * ring.kt + k) * 64) + l16 * 4,
                        1,
                    )
                    >> (q16 * 8)
                )
                & fx.Int32(255)
                for mi in range(lo, hi)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            return _mfma(
                (
                    atoms_sf4[(k % 2) * 2 + c % 2][k % 4]
                    if wide
                    else atoms[(k % 2) * 2 + c % 2]
                ),
                acc,
                wk[c],
                a,
                sw_pairs[k // 2][c // 2],
                sa[mi],
            )

        return ring.run(
            issue=issue,
            load_w=lambda k: load_w(k, w_cm, sw_pairs),
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
            **run_reads,
        )

    return start, run
