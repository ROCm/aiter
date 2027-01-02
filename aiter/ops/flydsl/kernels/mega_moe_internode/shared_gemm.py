# SPDX-License-Identifier: MIT
"""FP8 shared expert fused into the MegaMoEInternode single kernel (``fuse_shared_expert``).

DeepSeek-V4.1-Flash's shared expert keeps its checkpoint FP8 weights and runs inside the
persistent kernel on this rank's own ``T`` input rows:

* gate_up: ``x [T, 5120]`` MXFP8 (E4M3, row-major ``[T, 160]`` E8M0 1x32 scales) times
  ``W13 [4608, 5120]`` E4M3 (rows 0..2303 gate, 2304..4607 up) -> gate / up rounded to BF16
  -> ``silu(min(g, 10)) * clamp(u, -10, 10)`` rounded to BF16 -> MXFP8 ``h1 [T, 2304]``;
* down: ``h1`` times ``W2 [5120, 2304]`` E4M3 -> ``S [T, 5120]`` BF16.

Stage1's compute CTAs run gate_up tiles while the routed GEMM1 job they claimed is not yet
published; Stage2 runs the down tiles before Phase 3, whose final reduce adds ``S`` to the
routed row (BF16 ``routed + S``).

Numerics: the quantization and rounding points are those of the dense chain an inference
service runs -- AITER's group-32 MXFP8 GEMM on (16, 16)-preshuffled weights with 32x32 E8M0
scales (``gemm_a8w8_blockscale_bpreshuffle``), gate / up rounded to BF16, the clamped
SiLU-mul and MXFP8 quant of vLLM's ``silu_and_mul_mxfp8`` (y rounded to BF16, amax floored
at FLT_MIN, E8M0 = ``clamp(ceil(log2(amax / 448)) + 127, 0, 254)``, E4M3 = round to nearest
even of ``y * 2^(127 - E8M0)``), the down GEMM to BF16 and torch's BF16 add. Each GEMM
output accumulates its K steps sequentially in one FP32 accumulator from zero, K ascending,
so h1, its scales and ``S`` equal, byte for byte, the chain with unsplit-K GEMM kernels. A
tuned dense GEMM that splits K (FP32 partials of K ranges, merged afterwards) can round
differently, so bit equality with a service's chain is not guaranteed where its tuned
table picks split-K kernels. Measured on MI355X with random and checkpoint
(DeepSeek-V4.1-Flash layers 3, 20) inputs at 1..512 rows, AITER's 2/4/5-way split-K gate_up
kernels gave 0 differing h1 / scale / S bytes, but a constructed K-order cancellation
changes them.

Weight layouts (read in place, no copy):

* values: ``aiter.ops.shuffle.shuffle_weight(w, (16, 16))`` of the row-major E4M3 weight,
  i.e. ``[N/16, K/32, 2, 16, 16]``; a 16-row block and 128-K step is 2 KiB, the scaled
  MFMA's FP8 operand fragment;
* scales: row-major E8M0 ``[N/32, K/32]`` (32x32 blocks): ``[144, 160]`` for W13,
  ``[160, 72]`` for W2.

``h1`` uses the down tile's fragment order: per 16-row block ``rb`` and 128-K step ``gk`` two
1 KiB slots (byte ``((rb * 18 + gk) * 2 + half) * 1024 + (kb * 16 + row) * 16 + b``) and one
scale dword per row and step (byte ``(rb * 18 + gk) * 64 + row * 4 + group``).
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_ops
from flydsl._mlir.dialects import rocdl as rocdl_ops
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import buffer_ops, dpp_utils
from ..communication_ops_utils import hw_xcc_id
from ..mxfp4_gemm_common import lds_vec_load
from ..tensor_shim import buf_base_i64, buf_copy_atom, buf_copy_store, ptr_buf_tensor
from . import communication as comm

HIDDEN, INTER, SWIGLU_LIMIT = 5120, 2304, 10.0
STEP_K = 128
SLOT = 1024
WAVES = 8
TILE_M = 64  # rows of a gate_up and of a down tile
GATE_UP_COLS = 64  # h1 columns of a gate_up tile (gate waves 0..3, up waves 4..7)
DOWN_COLS = 128  # S columns of a down tile
GATE_UP_UNITS = INTER // GATE_UP_COLS  # gate_up tiles a 64-row m tile (36)
DOWN_UNITS = HIDDEN // DOWN_COLS  # down tiles a 64-row m tile (40)
XCDS = 8
# Cache policy sc0 | sc1: h1 and S are written write-through and read with system-scope
# loads; their producers and consumers are CTAs of the same launch on any XCD.
CM_SYS = 17
_OOB_UNIT8 = 1 << 27  # an 8-byte store index past every buffer bound

# Control words (``ShareFuseLayout.ctl``), cleared by Stage1's initializer CTA before it
# publishes launch_ready: per-XCD claim heads of the gate_up / down queues, the queues'
# "empty" words, the finished down tile count, then one finished gate_up count per m tile.
CTL_GU_HEAD, CTL_DN_HEAD, CTL_GU_EMPTY, CTL_DN_EMPTY, CTL_DN_DONE = 0, 8, 16, 17, 18
CTL_GU_DONE = 32


class SharedFuseLayout:
    """Byte offsets of the operator's shared-expert buffer for capacity ``max_tokens``:
    ``[h1 E4M3 | h1 E8M0 | control words | S BF16 [max_tokens, 5120]]``."""

    def __init__(self, max_tokens):
        self.max_tokens = int(max_tokens)
        self.m_tiles = -(-self.max_tokens // TILE_M)
        rows = self.m_tiles * TILE_M
        self.h = 0
        self.hs = rows * INTER
        self.ctl = self.hs + rows * INTER // 32
        self.ctl_words = CTL_GU_DONE + self.m_tiles
        self.s = -(-(self.ctl + 4 * self.ctl_words) // 256) * 256
        self.nbytes = self.s + self.max_tokens * HIDDEN * 2


# ----------------------------------------------------------------------------- helpers


def _ceildiv(a, b):
    return -(-a // b)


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
    """16 B a lane, global -> LDS byte ``lds_off + 16 * lane`` (async, closed by asyncmark)."""
    dst = fx.make_view(fx.add_offset(lds_i8, lds_off), fx.make_layout(1, 1))
    fx.copy(atom, fx.slice(src, (None, voff)), dst, soffset=fx.Int32(soff))


def _dma_sys(rsrc, lds_addr, voff, soff):
    """As ``_dma`` with system-scope loads (data other CTAs of this launch stored)."""
    # Raw intrinsic: the BufferLoadAsyncLDS128b copy atom takes no cache policy, and the
    # h1 a down tile reads was stored by CTAs on other XCDs in this launch.
    a = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(lds_addr).ir_value()))
    lds = llvm_ops.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), a.ir_value()).result
    rocdl_ops.raw_ptr_buffer_load_async_lds(
        rsrc,
        lds,
        fx.Int32(16).ir_value(),
        fx.Int32(voff).ir_value(),
        fx.Int32(soff).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), CM_SYS),
    )


def _lds_i32(lds_base, off, n):
    if n == 1:
        return fx.Int32(lds_vec_load(lds_base, off, T.i32, T.i32))
    return Vec(
        lds_vec_load(lds_base, off, Vec.make_type(n, fx.Int32), fx.Int32, align=16)
    )


def _lane_ids(unit_zero):
    # unit_zero (always 0) keeps the lane arithmetic from being hoisted to the entry of
    # the persistent kernel, where it would stay live through the whole job loop.
    tx = fx.Int32(fx.thread_idx.x) + unit_zero
    lane = tx % 64
    wave = fx.Int32(rocdl.readfirstlane(T.i32, tx // 64))
    return lane, lane % 16, lane // 16, wave


def _scale_byte(word, q16):
    return (fx.Int32(word) >> (q16 * 8)) & fx.Int32(255)


def _mfma8(acc, w, a, sw, sa):
    """acc += (W fragment, scale sw) x (A fragment, scale sa); both E4M3, 16x16x128."""
    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.f32x4, [w, a, acc, 0, 0, 0, sw, 0, sa]
    )


class _Ring:
    """One unrolled K loop of ``kt`` 128-K steps over ``mr`` 16-row tiles. The activation
    rows reach LDS by async DMA through an ``nbuf``-stage ring (per stage ``mr`` x two
    1 KiB slots in MFMA fragment order); the weights of step k + ``pf`` are loaded into
    registers during step k, spread over its MFMAs."""

    def __init__(self, *, kt, mr, n_mma, pf, nbuf):
        assert nbuf >= 2 and 0 < pf < kt and pf <= nbuf - 1 and nbuf <= kt
        self.kt, self.mr, self.n_mma, self.pf, self.nbuf = kt, mr, n_mma, pf, nbuf
        self.slots = mr * 2
        self.pitch = self.slots * SLOT
        assert self.slots % WAVES == 0 or WAVES % self.slots == 0

    def slot_ids(self, wave):
        # Fewer slots than waves: two waves DMA the same bytes into the same slot.
        if self.slots < WAVES:
            return [wave & fx.Int32(self.slots - 1)]
        return [wave + fx.Int32(WAVES * j) for j in range(self.slots // WAVES)]

    def slot_off(self, step, d):
        return fx.Int32((step % self.nbuf) * self.pitch) + d * SLOT

    def spare_dst(self, c, n_used, base):
        """LDS destination of one-shot DMA slot ``c`` of ``n_used`` at ``base``. The
        rounds' spare slots (c >= n_used) go to distinct slots of the last ring stage:
        ``run`` waits for every wave's first DMA group (step 0, which carries these)
        and barriers before any wave issues that stage."""
        assert self.nbuf >= 2
        return (c < fx.Int32(n_used)).select(
            fx.Int32(base) + c * SLOT,
            self.slot_off(self.nbuf - 1, c - fx.Int32(n_used)),
        )

    @property
    def atom(self):
        return fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)

    def fragment(self, lds_base, lane, k, mi):
        st = (k % self.nbuf) * self.pitch
        lo = _lds_i32(lds_base, fx.Int32(st + 2 * mi * SLOT) + lane * 16, 4)
        hi = _lds_i32(lds_base, fx.Int32(st + (2 * mi + 1) * SLOT) + lane * 16, 4)
        return Vec.from_elements(
            [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
        )

    def run(self, *, issue, load_w, read_a, read_sa, mma, w_ring):
        """``issue(t)``: DMA step t and close it with asyncmark."""
        kt, mr, pf, nbuf = self.kt, self.mr, self.pf, self.nbuf
        for t in range(nbuf - 1):
            issue(t)
        w_ring = list(w_ring)
        acc = [
            [fx.full(4, 0.0, fx.Float32) for _ in range(self.n_mma)] for _ in range(mr)
        ]
        rocdl.wait_asyncmark(nbuf - 2)
        fx.gpu.barrier()
        nxt = read_a(0, 0)
        issue(nbuf - 1)
        for k in range(kt):
            w = w_ring.pop(0)
            sa = read_sa(k)
            pieces, finish = load_w(k + pf) if k + pf < kt else ([], None)
            gap = max(1, mr * self.n_mma // max(len(pieces), 1))
            n = 0
            for mi in range(mr):
                cur = nxt
                if mi + 1 < mr:
                    nxt = read_a(k, mi + 1)
                elif k + 1 < kt:
                    rocdl.wait_asyncmark(min(nbuf - 2, kt - 2 - k))
                    rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    nxt = read_a(k + 1, 0)
                    if k + nbuf < kt:
                        issue(k + nbuf)
                for c in range(self.n_mma):
                    if pieces and n % gap == 0:
                        pieces.pop(0)()
                    n += 1
                    acc[mi][c] = mma(k, mi, c, acc[mi][c], w, cur, sa)
                    rocdl.sched_barrier(0)
            for p in pieces:
                p()
            if finish is not None:
                w_ring.append(finish())
        return acc


def _load_all(step):
    pieces, finish = step
    for p in pieces:
        p()
    return finish()


def _w_loader(*, wbuf, swbuf, blocks, scale_rows, k_dim):
    """Per-step weight loads of one wave: each 16-row block two 16 B loads (the K halves
    of the step), and one 32x32-scale dword per scale row (4 K groups a step)."""
    sc_dwords = k_dim // STEP_K

    def load_w(k):
        wbox = [None] * len(blocks)
        sbox = [None] * len(scale_rows)
        pieces = []
        for i, unit in enumerate(blocks):

            def piece(i=i, unit=unit):
                lo = _load_w(wbuf, unit, (2 * k) * 256, 0)
                hi = _load_w(wbuf, unit, (2 * k + 1) * 256, 0)
                wbox[i] = Vec.from_elements(
                    [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
                )

            pieces.append(piece)
        for i, row in enumerate(scale_rows):

            def scales(i=i, row=row):
                sbox[i] = _load_w(swbuf, row * fx.Int32(sc_dwords), k, 0, 1)

            pieces.append(scales)
        return pieces, lambda: (wbox, sbox)

    return load_w


def _lds_views(lds_ptr):
    """(i32 base, i8 iterator, f32 iterator) of the caller's LDS."""
    p8 = fx.recast_iter(fx.Int8, lds_ptr)
    return fx.Int32(fx.ptrtoint(p8)), p8, fx.recast_iter(fx.Float32, p8)


def _bf16_round(v):
    return v.to(fx.BFloat16).to(fx.Float32)


def _silu_mul(g, u):
    """BF16-exact gate g / up u -> silu(min(g, L)) * clamp(u, -L, L) in FP32."""
    lim, neg = fx.Float32(SWIGLU_LIMIT), fx.Float32(-SWIGLU_LIMIT)
    g = (g < lim).select(g, lim)
    u = (u < lim).select(u, lim)
    u = (u > neg).select(u, neg)
    e = fx.Float32(fmath.exp(fx.Float32(0.0) - g))
    return g / (fx.Float32(1.0) + e) * u


def _e8m0(amax16):
    """clamp(ceil(log2(a / 448)) + 127, 0, 254) of BF16 magnitude bits ``amax16``:
    a = m * 2^(E - 127) and 448 = 1.75 * 2^8 give E - 8 + (m > 1.75)."""
    e = (
        (amax16 >> 7)
        - fx.Int32(8)
        + ((amax16 & fx.Int32(0x7F)) > fx.Int32(0x60)).select(fx.Int32(1), fx.Int32(0))
    )
    e = (e < fx.Int32(0)).select(fx.Int32(0), e)
    return (e > fx.Int32(254)).select(fx.Int32(254), e)


def _dpp_umax(x, ctrl):
    peer = fx.Int32(dpp_utils.update_dpp_i32(x, x, ctrl, 0xF, 0xF, False))
    return (peer > x).select(peer, x)


# ----------------------------------------------------------------------------- tiles


class SharedGateUp:
    """gate_up + clamped SiLU-mul + MXFP8 quant of one 64-row x 64-column h1 tile.

    Wave w owns one 16-row weight block: gate block ``w % 4`` (waves 0..3) or the matching
    up block (waves 4..7). Gate / up are rounded to BF16 into an LDS staging tile; a row
    pass then applies the activation, quantizes 32-column groups and stores h1 write-through.
    LDS: ``lds_bytes`` from the caller's LDS base (``nbuf`` ring stages + the m tile's input
    scales; the FP32 staging tile reuses them)."""

    def __init__(self, *, pf=1, nbuf=3):
        self.pf, self.nbuf = pf, nbuf
        self.kt = HIDDEN // STEP_K
        self.kt2 = INTER // STEP_K
        self.ring = _Ring(kt=self.kt, mr=TILE_M // 16, n_mma=1, pf=pf, nbuf=nbuf)
        self.sc_row = HIDDEN // 32
        self.sc_chunks = self.sc_row // 16
        self.sc_n = _ceildiv(TILE_M * self.sc_row, SLOT)
        assert _ceildiv(self.sc_n, WAVES) * WAVES - self.sc_n <= self.ring.slots
        self.sc_base = nbuf * self.ring.pitch
        self.stage_cols = 2 * GATE_UP_COLS
        self.lds_bytes = max(
            self.sc_base + self.sc_n * SLOT, TILE_M * self.stage_cols * 4
        )

    def tile(self, *, lds_ptr, x, xs, w, sw, h, hs, m_tile, n_tile, rows):
        """``x`` / ``xs``: ``rows`` MXFP8 input rows and their E8M0 scales; ``w`` / ``sw``:
        W13 and its scales; ``h`` / ``hs``: h1 and its scales."""
        ring, kt2 = self.ring, self.kt2
        sc_row, sc_base, stc = self.sc_row, self.sc_base, self.stage_cols
        # The caller's LDS may still be read by a wave of its previous job.
        fx.gpu.barrier()
        lds_base, lds_i8, lds_f32 = _lds_views(lds_ptr)
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        row0 = m_tile * fx.Int32(TILE_M)
        x_bytes = rows * fx.Int32(HIDDEN)
        xs_bytes = rows * fx.Int32(sc_row)
        x_view = _dma_view(x, x_bytes)
        xs_view = _dma_view(xs, xs_bytes)
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)
        nb16 = GATE_UP_COLS // 16
        j_w = wave % fx.Int32(nb16)
        gu_w = wave // fx.Int32(nb16)
        cb = n_tile * fx.Int32(nb16) + j_w
        blocks = [
            (cb + gu_w * fx.Int32(INTER // 16)) * fx.Int32(HIDDEN) + q16 * 16 + l16
        ]
        scale_rows = [(cb >> fx.Int32(1)) + gu_w * fx.Int32(INTER // 32)]

        a_src = []
        for d in ring.slot_ids(wave):
            r = (d >> fx.Int32(1)) * 16 + l16
            off = (row0 + r) * fx.Int32(HIDDEN) + (d & fx.Int32(1)) * 64 + q16 * 16
            a_src.append((d, (row0 + r < rows).select(off, x_bytes)))
        # Scale slots: a wave past the last one reads out of range (zeros, no memory
        # access) into its own spare slot (_Ring.spare_dst).
        sc_src = []
        for qr in range(_ceildiv(self.sc_n, WAVES)):
            c = wave + fx.Int32(WAVES * qr)
            chunk = c * 64 + lane
            r = chunk // fx.Int32(self.sc_chunks)
            ok = (c < fx.Int32(self.sc_n)) & (r < fx.Int32(TILE_M)) & (row0 + r < rows)
            off = (row0 + r) * fx.Int32(sc_row) + (
                chunk - r * fx.Int32(self.sc_chunks)
            ) * 16
            dst = ring.spare_dst(c, self.sc_n, sc_base)
            sc_src.append((dst, ok.select(off, xs_bytes)))

        load_w = _w_loader(
            wbuf=wbuf, swbuf=swbuf, blocks=blocks, scale_rows=scale_rows, k_dim=HIDDEN
        )
        w_ring = [_load_all(load_w(k)) for k in range(self.pf)]

        def issue(t):
            if t >= ring.kt:
                return
            for d, src in a_src:
                _dma(ring.atom, x_view, src, lds_i8, ring.slot_off(t, d), t * STEP_K)
            if t == 0:
                for dst, src in sc_src:
                    _dma(ring.atom, xs_view, src, lds_i8, dst, 0)
            rocdl.asyncmark()

        def read_sa(k):
            return [
                _scale_byte(
                    _lds_i32(
                        lds_base,
                        fx.Int32(sc_base + mi * 16 * sc_row + k * 4) + l16 * sc_row,
                        1,
                    ),
                    q16,
                )
                for mi in range(ring.mr)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            wv, sv = wk
            return _mfma8(acc, wv[0], a, _scale_byte(sv[0], q16), sa[mi])

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
        )
        # Every wave is past its last ring read: the ring becomes the FP32 staging tile.
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        # Accumulator mi, lane (l16, q16): gate (or up) of h1 columns 16 j_w + 4 q16 .. + 4,
        # tile row 16 mi + l16, rounded to BF16; the staging row is [gate | up].
        for mi in range(ring.mr):
            row = fx.Int32(mi * 16) + l16
            vals = [_bf16_round(fx.Float32(Vec(acc[mi][0])[v])) for v in range(4)]
            col = gu_w * fx.Int32(GATE_UP_COLS) + j_w * fx.Int32(16) + q16 * 4
            ptr = fx.add_offset(lds_f32, fx.make_int_tuple(row * fx.Int32(stc) + col))
            fx.ptr_store(Vec.from_elements(vals, fx.Float32), ptr)
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        # Row pass: a lane owns 8 consecutive columns of a row, a lane quad one 32-column
        # quantization group.
        tx = fx.Int32(fx.thread_idx.x) + unit_zero
        lanes_per_row = GATE_UP_COLS // 8
        rows_per_pass = WAVES * 64 // lanes_per_row
        col0 = (tx % fx.Int32(lanes_per_row)) * fx.Int32(8)
        # h1 bounds (rows padded to 16): stores of rows past them are dropped.
        rows16 = (rows + fx.Int32(15)) >> fx.Int32(4)
        q_buf = ptr_buf_tensor(
            h, fx.Int32, unit_elems=2, num_records_bytes=rows16 * fx.Int32(16 * INTER)
        )
        qs_buf = ptr_buf_tensor(
            hs, fx.Int8, num_records_bytes=rows16 * fx.Int32(16 * INTER // 32)
        )
        gcol = n_tile * fx.Int32(GATE_UP_COLS) + col0
        gk = gcol >> fx.Int32(7)
        half = (gcol >> fx.Int32(6)) & fx.Int32(1)
        kb = (gcol >> fx.Int32(4)) & fx.Int32(3)
        for p in range_constexpr(_ceildiv(TILE_M, rows_per_pass)):
            r = fx.Int32(p * rows_per_pass) + tx // fx.Int32(lanes_per_row)
            r_ok = r < fx.Int32(TILE_M)
            r_safe = r_ok.select(r, fx.Int32(0))
            gate_ptr = fx.add_offset(
                lds_f32, fx.make_int_tuple(r_safe * fx.Int32(stc) + col0)
            )
            up_ptr = fx.add_offset(
                lds_f32,
                fx.make_int_tuple(
                    r_safe * fx.Int32(stc) + fx.Int32(GATE_UP_COLS) + col0
                ),
            )
            gate = Vec(fx.make_view(gate_ptr, fx.make_layout(8, 1)).load())
            up = Vec(fx.make_view(up_ptr, fx.make_layout(8, 1)).load())
            frag = [
                _bf16_round(_silu_mul(fx.Float32(gate[i]), fx.Float32(up[i])))
                for i in range(8)
            ]
            amax = fx.Int32(0x0080)  # FLT_MIN as BF16 bits
            for i in range_constexpr(8):
                b = (fx.Float32(frag[i]).bitcast(fx.Int32) >> fx.Int32(16)) & fx.Int32(
                    0x7FFF
                )
                amax = (b > amax).select(b, amax)
            amax = _dpp_umax(amax, 0xB1)  # quad_perm [1, 0, 3, 2]
            amax = _dpp_umax(amax, 0x4E)  # quad_perm [2, 3, 0, 1]
            code = _e8m0(amax)
            # The reference quantizes y * 2^(127 - code). For code 0, 2^-127 is no normal
            # FP32 scale: convert 2 y (exact) with scale 2^-126 instead.
            code0 = code == fx.Int32(0)
            qcode = code0.select(fx.Int32(1), code)
            scale = (qcode << fx.Int32(23)).bitcast(fx.Float32)
            twice = code0.select(fx.Float32(2.0), fx.Float32(1.0))
            frag = [fx.Float32(frag[i]) * twice for i in range(8)]
            words = []
            for wd in range_constexpr(2):
                packed = fx.full(2, 0, fx.Int16)
                for pair in range_constexpr(2):
                    idx = wd * 4 + pair * 2
                    packed = rocdl.cvt_scalef32_pk_fp8_f32(
                        Vec.make_type(2, fx.Int16),
                        packed,
                        fx.Float32(frag[idx]).ir_value(),
                        fx.Float32(frag[idx + 1]).ir_value(),
                        scale.ir_value(),
                        pair,
                    )
                words.append(Vec(packed).bitcast(fx.Int32)[0])
            rg = row0 + r
            ok = r_ok & (rg < rows)
            rb = rg >> fx.Int32(4)
            rl = rg & fx.Int32(15)
            off = (
                ((rb * fx.Int32(kt2) + gk) * 2 + half) * SLOT
                + (kb * 16 + rl) * 16
                + (gcol & fx.Int32(15))
            )
            buf_copy_store(
                q_buf,
                ok.select(off >> fx.Int32(3), fx.Int32(_OOB_UNIT8)),
                Vec.from_elements(words, fx.Int32),
                fx.Int32,
                unit_elems=2,
                cache_modifier=CM_SYS,
            )
            s_off = (
                (rb * fx.Int32(kt2) + gk) * 64
                + rl * 4
                + ((gcol >> fx.Int32(5)) & fx.Int32(3))
            )
            writer = ok & ((tx & fx.Int32(3)) == fx.Int32(0))
            buf_copy_store(
                qs_buf,
                writer.select(s_off, fx.Int32(0x7FFFFFF0)),
                fx.Int8(code),
                fx.Int8,
                cache_modifier=CM_SYS,
            )
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()


class SharedDown:
    """down of one 64-row x 128-column S tile from h1 (system-scope DMA) -> BF16 S rows,
    stored write-through. Wave w owns 16 S columns. LDS: ``nbuf`` ring stages + the m
    tile's h1 scales."""

    def __init__(self, *, pf=1, nbuf=3):
        self.pf, self.nbuf = pf, nbuf
        self.kt = INTER // STEP_K
        self.ni = DOWN_COLS // 16 // WAVES
        self.ring = _Ring(kt=self.kt, mr=TILE_M // 16, n_mma=self.ni, pf=pf, nbuf=nbuf)
        self.sc_bytes = TILE_M * INTER // 32
        self.sc_n = _ceildiv(self.sc_bytes, SLOT)
        assert _ceildiv(self.sc_n, WAVES) * WAVES - self.sc_n <= self.ring.slots
        self.sc_base = nbuf * self.ring.pitch
        self.lds_bytes = self.sc_base + self.sc_n * SLOT

    def tile(self, *, lds_ptr, h, hs, w, sw, out, m_tile, n_tile, rows):
        """``h`` / ``hs``: h1; ``w`` / ``sw``: W2 and its scales; ``out``: S rows."""
        ni, ring, kt = self.ni, self.ring, self.kt
        fx.gpu.barrier()
        lds_base, _, _ = _lds_views(lds_ptr)
        unit_zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
        lane, l16, q16, wave = _lane_ids(unit_zero)
        # Only the h1 rows that exist (rows padded to 16) are read; the rest DMA as zeros.
        rows_here = ((rows + fx.Int32(15)) >> fx.Int32(4)) * fx.Int32(
            16
        ) - m_tile * fx.Int32(TILE_M)
        rows_here = (rows_here < fx.Int32(TILE_M)).select(rows_here, fx.Int32(TILE_M))
        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            buf_base_i64(h) + fx.Int64(m_tile) * fx.Int64(TILE_M * INTER),
            num_records_bytes=rows_here * fx.Int32(INTER),
        )
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            buf_base_i64(hs) + fx.Int64(m_tile) * fx.Int64(self.sc_bytes),
            num_records_bytes=rows_here * fx.Int32(INTER // 32),
        )
        wbuf = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
        swbuf = ptr_buf_tensor(sw, fx.Int32)
        blk0 = n_tile * fx.Int32(DOWN_COLS // 16) + wave * fx.Int32(ni)
        blocks = [
            (blk0 + fx.Int32(c)) * fx.Int32(INTER) + q16 * 16 + l16 for c in range(ni)
        ]
        scale_rows = [
            (blk0 >> fx.Int32(1)) + fx.Int32(p) for p in range(max(1, ni // 2))
        ]
        load_w = _w_loader(
            wbuf=wbuf, swbuf=swbuf, blocks=blocks, scale_rows=scale_rows, k_dim=INTER
        )
        w_ring = [_load_all(load_w(k)) for k in range(self.pf)]
        a_src = [
            (
                d,
                (d >> fx.Int32(1)) * (kt * 2 * SLOT)
                + (d & fx.Int32(1)) * SLOT
                + lane * 16,
            )
            for d in ring.slot_ids(wave)
        ]
        # Scale slots: a wave past the last one reads out of range (zeros, no memory
        # access) into its own spare slot (_Ring.spare_dst).
        sc_base = self.sc_base
        sc_src = []
        for qr in range(_ceildiv(self.sc_n, WAVES)):
            c = wave + fx.Int32(WAVES * qr)
            src = (c < fx.Int32(self.sc_n)).select(
                c * SLOT + lane * 16, fx.Int32(1 << 30)
            )
            sc_src.append((ring.spare_dst(c, self.sc_n, sc_base), src))

        def issue(t):
            if t >= ring.kt:
                return
            for d, src in a_src:
                _dma_sys(a_rsrc, lds_base + ring.slot_off(t, d), src, t * 2 * SLOT)
            if t == 0:
                for dst, src in sc_src:
                    _dma_sys(s_rsrc, lds_base + dst, src, 0)
            rocdl.asyncmark()

        def read_sa(k):
            return [
                _scale_byte(
                    _lds_i32(
                        lds_base, fx.Int32(sc_base + (mi * kt + k) * 64) + l16 * 4, 1
                    ),
                    q16,
                )
                for mi in range(ring.mr)
            ]

        def mma(k, mi, c, acc, wk, a, sa):
            wv, sv = wk
            return _mfma8(acc, wv[c], a, _scale_byte(sv[c // 2], q16), sa[mi])

        acc = ring.run(
            issue=issue,
            load_w=load_w,
            read_a=lambda k, mi: ring.fragment(lds_base, lane, k, mi),
            read_sa=read_sa,
            mma=mma,
            w_ring=w_ring,
        )
        # Lane (l16, q16) of (mi, c): S columns 16 c + 4 q16 .. + 4 of the wave's, row
        # 16 mi + l16: four BF16 values, one 8-byte store.
        out_rows = ptr_buf_tensor(
            out,
            fx.Int32,
            unit_elems=2,
            num_records_bytes=rows * fx.Int32(HIDDEN * 2),
        )
        col_base = (
            n_tile * fx.Int32(DOWN_COLS) + wave * fx.Int32(DOWN_COLS // WAVES) + q16 * 4
        )
        for mi in range(ring.mr):
            r = m_tile * fx.Int32(TILE_M) + fx.Int32(mi * 16) + l16
            for c in range(ni):
                words = Vec(acc[mi][c]).to(fx.BFloat16).bitcast(fx.Int32)
                idx = (r * fx.Int32(HIDDEN) + col_base + fx.Int32(16 * c)) >> fx.Int32(
                    2
                )
                buf_copy_store(
                    out_rows,
                    (r < rows).select(idx, fx.Int32(_OOB_UNIT8)),
                    words,
                    fx.Int32,
                    unit_elems=2,
                    cache_modifier=CM_SYS,
                )


# ----------------------------------------------------------------------------- tile tasks


def gate_up_tile(cfg, tile, rows, *, lds_ptr, x, xs, w, sw, buf, lay):
    """gate_up tile ``tile`` (n-major in [0, ceil(rows / 64) * 36)); returns its m tile."""
    n_m = (rows + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
    n_tile = fx.Int32(rocdl.readfirstlane(T.i32, (tile // n_m).ir_value()))
    m_tile = fx.Int32(rocdl.readfirstlane(T.i32, (tile - n_tile * n_m).ir_value()))
    cfg.tile(
        lds_ptr=lds_ptr,
        x=x,
        xs=xs,
        w=w,
        sw=sw,
        h=buf + fx.Int64(lay.h),
        hs=buf + fx.Int64(lay.hs),
        m_tile=m_tile,
        n_tile=n_tile,
        rows=rows,
    )
    return m_tile


def down_tile(cfg, tile, rows, *, lds_ptr, w, sw, buf, lay):
    """down tile ``tile`` (n-major in [0, ceil(rows / 64) * 40)) into S, after the 36
    gate_up tiles of its m tile are done."""
    n_m = (rows + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M)
    n_tile = fx.Int32(rocdl.readfirstlane(T.i32, (tile // n_m).ir_value()))
    m_tile = fx.Int32(rocdl.readfirstlane(T.i32, (tile - n_tile * n_m).ir_value()))
    wait_gate_up(buf, m_tile, ctl=lay.ctl)
    cfg.tile(
        lds_ptr=lds_ptr,
        h=buf + fx.Int64(lay.h),
        hs=buf + fx.Int64(lay.hs),
        w=w,
        sw=sw,
        out=buf + fx.Int64(lay.s),
        m_tile=m_tile,
        n_tile=n_tile,
        rows=rows,
    )


def ctl_addr(buf, lay, word):
    return buf + fx.Int64(lay.ctl) + fx.Int64(word) * fx.Int64(4)


@flyc.jit
def wait_gate_up(buf, m_tile, *, ctl):
    """CTA: thread 0 polls m tile ``m_tile``'s finished gate_up count (control word
    ``CTL_GU_DONE + m_tile`` at byte ``ctl``) until all 36 are in."""
    if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
        addr = (
            buf + fx.Int64(ctl) + fx.Int64(m_tile + fx.Int32(CTL_GU_DONE)) * fx.Int64(4)
        )
        got = fx.Int32(comm.load_i32_global_system_relaxed(addr))
        while got < fx.Int32(GATE_UP_UNITS):
            fx.rocdl.s_sleep(8)
            got = fx.Int32(comm.load_i32_global_system_relaxed(addr))
    fx.gpu.barrier()


@flyc.jit
def claim_tile(buf, rows, *, ctl, head, empty, units):
    """Thread 0 only: a tile of one queue, -1 when none is left. The queue's
    ``ceil(rows / 64) * units`` tiles (n-major) are split into eight contiguous ranges,
    one per XCD, so the CTAs that share a weight slice share an L2; a CTA takes from its
    own XCD's range first, then from the others'. The first CTA to find every range
    exhausted sets the queue's empty word, after which a claim is one load. ``ctl``:
    byte offset of the control words in ``buf``; ``head`` / ``empty``: word indices."""
    base = buf + fx.Int64(ctl)
    x0 = fx.Int32(hw_xcc_id()) & fx.Int32(XCDS - 1)
    tiles = (rows + fx.Int32(TILE_M - 1)) // fx.Int32(TILE_M) * fx.Int32(units)
    per = (tiles + fx.Int32(XCDS - 1)) // fx.Int32(XCDS)
    seen = fx.Int32(comm.load_i32_global_system_relaxed(base + fx.Int64(4 * empty)))
    t = (seen == fx.Int32(0)).select(fx.Int32(-1), fx.Int32(-2))
    for d in range_constexpr(XCDS):
        if t == fx.Int32(-1):
            q = (x0 + fx.Int32(d)) & fx.Int32(XCDS - 1)
            i = fx.Int32(
                comm.atomic_add_agent(
                    base + fx.Int64(q + fx.Int32(head)) * fx.Int64(4), fx.Int32(1)
                )
            )
            c = q * per + i
            t = ((i < per) & (c < tiles)).select(c, fx.Int32(-1))
    if t == fx.Int32(-1):
        comm.store_i32_global_system_relaxed(base + fx.Int64(4 * empty), fx.Int32(1))
    return (t >= fx.Int32(0)).select(t, fx.Int32(-1))


# ----------------------------------------------------------------------------- dense fallback

# The one switch, as MegaMoEV2's AITER_MEGA_SHARED_IN: "0" runs every shared_fuse call's shared
# expert as the dense chain below (routed kernel + chain + BF16 add) instead of the _sf kernel.
# Read per call by MegaMoEInternode's launch path; it selects kernels and never changes one.
SHARED_FUSE_ENV = "AITER_MEGAMOE_INTERNODE_SHARED_FUSE"
# The unsplit-K AITER MXFP8 GEMM of the dense chain: one FP32 accumulator per output, K
# ascending, as the fused tiles (split-K tuned kernels can round differently).
DENSE_GEMM_KERNEL = "flydsl_mxpsh_64x128x256_F8_F8_B16_w0_x4_sk1_pf"


def shared_fuse_enabled() -> bool:
    """AITER_MEGAMOE_INTERNODE_SHARED_FUSE (default 1); read per call by forward(shared_fuse=)."""
    return os.environ.get(SHARED_FUSE_ENV, "1") != "0"


def shared_expert_dense(xq, xs, w13, s13, w2, s2):
    """The fused shared expert's arithmetic as separate launches, BF16 ``S`` [T, 5120]: AITER's
    MXFP8 GEMM forced to the unsplit-K ``DENSE_GEMM_KERNEL`` for gate_up and down, and between
    them vLLM's ``silu_and_mul_mxfp8`` arithmetic in torch FP32 (BF16 y, amax floored at FLT_MIN,
    E8M0 = clamp(ceil(log2(amax / 448)) + 127, 0, 254), E4M3 of y * 2^(127 - E8M0) to nearest
    even). Byte for byte the fused kernel's h1 and S. Runs on the current stream."""
    import torch

    from ...mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    e8m0 = torch.float8_e8m0fnu
    rows = xq.shape[0]

    def gemm(a, a_scale, w, w_scale):
        out = torch.empty(rows, w.shape[0], dtype=torch.bfloat16, device=a.device)
        run_gemm_a8w8_mxfp8_gfx950(
            a,
            w,
            a_scale.view(e8m0),
            w_scale.view(e8m0),
            out,
            DENSE_GEMM_KERNEL,
            "32x32",
        )
        return out

    gu = gemm(xq, xs, w13, s13).float()
    g = gu[:, :INTER].clamp(max=SWIGLU_LIMIT)
    u = gu[:, INTER:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    y = (g / (1.0 + torch.exp(-g)) * u).to(torch.bfloat16).float().view(rows, -1, 32)
    amax = y.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    code = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0.0, 254.0)
    hq = (y * torch.exp2(127.0 - code).unsqueeze(-1)).view(rows, INTER)
    return gemm(hq.to(torch.float8_e4m3fn), code.to(torch.uint8), w2, s2)
