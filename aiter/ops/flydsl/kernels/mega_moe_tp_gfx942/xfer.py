# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: I001
# fmt: off

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, rocdl

from ..communication_ops_utils import atomic_add_global_at, atomic_or_global_at
from . import sdma
from .common import _DROP, _EPOCH_BITS, AR_SENTINEL, CHB, CHB_S, ERR_ENTRY, ERR_SUM, SDMA_CHUNK, SDMA_CHUNK_SHIFT
from .common import SDMA_WORLDS, SYS, WORLDS, _address, _ballot_any, _bf16_pair, _bpermute, _entry, _keep, _lds_base
from .common import _lds_inc, _lds_put, _lds_word, _load, _load_if, _loop, _pack64, _perm, _pick, _report_timeout, _rsrc
from .common import _s_load, _spin, _store, _store_if, _tid_lane_wave, _uniform, _when, _when_int, launcher


ROWS = 64
CH_MAX = 1024
PUSH_GROUPS = 8
XORDER_NAME = "a8w4_xag_order"
XO_WAVES, XO_KEYS, XO_U = 16, 512, 4
E_MAX = XO_KEYS - 2


def done_flag(WORLD):
    return WORLD * CH_MAX


def push_flag(WORLD, g):
    return done_flag(WORLD) + WORLD * (1 + g)


def xag_flag(WORLD):
    return push_flag(WORLD, PUSH_GROUPS)


def flag_words(WORLD):
    return xag_flag(WORLD) + WORLD


def chunks_max(rows, chb):
    return -(-(rows // ROWS) // chb)


def _poll(addr, value, interval):
    words = sdma.poll(addr, value)
    return words[:5] + [interval | (0xFFF << 16)]


def _epoch(p_epoch):
    return fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))


def x_tag(epoch, rows):
    return (epoch << 20) + rows


def _idle_wait(ring, wptr, p_err, first, limit):
    failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0]) != 0
    late = _spin(lambda: ring.done() != fx.Int32(wptr), failed.select(fx.Int32(0), limit))
    _when(late & first, lambda: atomic_or_global_at(_address(p_err), ERR_ENTRY))
    return late.select(fx.Int32(1), fx.Int32(0))


XSEND_NAME = "a8w4_xag_sdma"
SEND_NAME = "a8w4_midag_sdma"
PUSH_NAME = "a8w4_sum_push"
PER = 3
POLL_IV = 4
POLL_IV_EARLY = 256


def _queue(spec, desc):
    assert spec.W in SDMA_WORLDS, spec.W
    tid, lane, wave = _tid_lane_wave()
    sending = wave < spec.W - 1
    k = sending.select(wave, fx.Int32(0))
    ring = sdma.Ring(_address(desc), k, lane, spec.W - 1)
    return tid, lane, lane == 0, sending, k, ring, ring.wptr()


@functools.cache
def compile_x_send(spec):
    CROWS, H, WORLD = spec.XROWS, spec.H, spec.W
    assert 0 < CROWS * H <= SDMA_CHUNK, (CROWS, H)

    def body(p_desc, p_src, p_qtab, p_tab, p_epoch, p_err, rank, m, limit):
        _, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        n_chunks = (m + (CROWS - 1)) // CROWS
        qtab = _rsrc(_address(p_qtab), 2 * WORLD * 8)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src)
            dst = _entry(qtab, WORLD, 0, peer) + fx.Int64(rank) * fx.Int64(m) * H
            flag = _entry(tab, WORLD, 1, peer) + fx.Int64(xag_flag(WORLD) * 4) + fx.Int64(rank * 4)
            used = (2 * n_chunks + 1) * sdma.SLOT
            nbytes = (used + 63) & ~63
            offset, pad, new = ring.place(wptr, nbytes)
            ring.pad(wptr, pad)

            def chunk(c):
                rows = m - c * CROWS
                rows = (rows < CROWS).select(rows, fx.Int32(CROWS))
                at = offset + c * (2 * sdma.SLOT)
                off = fx.Int64(c) * (CROWS * H)
                ring.store(at, sdma.copy_linear(src + off, dst + off, rows * H) + sdma.nops(1))
                ring.store(at + sdma.SLOT, sdma.fence(flag, x_tag(want, c * CROWS + rows)) + sdma.nops(4))

            _loop(lane, n_chunks, 64, chunk)
            ring.store(offset + 2 * n_chunks * sdma.SLOT, sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4),
                       first)
            ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
            ring.commit(new)

        busy = _when_int(sending, lambda: _idle_wait(ring, wptr, p_err, first, limit))
        _when(sending & (busy == 0), submit)

    @flyc.kernel(name=XSEND_NAME, known_block_size=[spec.THREADS, 1, 1])
    def kernel(p_desc: fx.Pointer, p_src: fx.Pointer, p_qtab: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer,
               p_err: fx.Pointer, rank: fx.Int32, m: fx.Int32, limit: fx.Int32):
        body(p_desc, p_src, p_qtab, p_tab, p_epoch, p_err, rank, m, limit)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


def _send_packets(spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks, p_cnt, BM=64, p_cs=None,
                  NB=None):
    WORLD, CS = spec.W, p_cs is not None
    (CB, ROWB), NB = ((CHB_S, spec.SROWB) if CS else (CHB, spec.ROWB)), NB or spec.NG
    CH_BYTES = CB * BM * ROWB
    assert BM in (16, 32, 64) and (CS or BM == 64) and 0 < CH_BYTES <= SDMA_CHUNK, (BM, CS, CH_BYTES)
    peer = (rank + 1 + k) & (WORLD - 1)
    slot = fx.Int64(rank) * fx.Int64(rows) * ROWB
    src = _entry(tab, WORLD, 0, rank) + slot
    dst = _entry(tab, WORLD, 0, peer) + slot
    flags = _entry(tab, WORLD, 1, peer)
    total = n_chunks * PER
    used = (total + 2) * sdma.SLOT
    nbytes = (used + 63) & ~63
    offset, pad, new = ring.place(wptr, nbytes)
    ring.pad(wptr, pad)
    cnt_at = _address(p_cnt)

    def chunk(c):
        nb = blocks - c * CB
        nb = (nb < CB).select(nb, fx.Int32(CB))
        at = offset + c * (PER * sdma.SLOT)
        iv = (c == n_chunks - 1).select(fx.Int32(POLL_IV), fx.Int32(POLL_IV_EARLY)) if CS else POLL_IV
        ring.store(at, _poll(cnt_at + fx.Int64(c * 4), nb * NB, iv) + sdma.nops(2))
        off, size = fx.Int64(c) * CH_BYTES, nb * (BM * ROWB)
        if CS:
            cs = _rsrc(_address(p_cs), (blocks + 1) * 4)
            r0 = fx.Int32(_load(cs, c * (CB * 4), 0, 1)[0])
            r1 = fx.Int32(_load(cs, (c * CB + nb) * 4, 0, 1)[0])
            off, size = fx.Int64(r0) * ROWB, (r1 - r0) * ROWB
        ring.store(at + sdma.SLOT, sdma.copy_linear(src + off, dst + off, size) + sdma.nops(1))
        flag = flags + fx.Int64((rank * CH_MAX + c) * 4)
        ring.store(at + 2 * sdma.SLOT, sdma.fence(flag, want) + sdma.nops(4))

    _loop(lane, n_chunks, 64, chunk)
    tail = sdma.fence(flags + fx.Int64((done_flag(WORLD) + rank) * 4), want) + sdma.nops(4)
    tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
    ring.store(offset + total * sdma.SLOT, tail, first)
    ring.store(offset + used, sdma.nops(8), first & (nbytes != used))
    ring.commit(new)


@functools.cache
def compile_send(spec):
    WORLD = spec.W

    def body(p_desc, p_nv, p_cnt, p_tab, p_epoch, rank, rows):
        tid, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        blocks = (nv + 63) // 64
        n_chunks = (blocks + (CHB - 1)) // CHB
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt = _rsrc(_address(p_cnt), n_chunks * 4)
        _loop(tid, n_chunks, spec.THREADS, lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS))
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        _when(sending, lambda: _send_packets(spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks,
                                             p_cnt))
        _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)

    @flyc.kernel(name=SEND_NAME, known_block_size=[spec.THREADS, 1, 1])
    def kernel(p_desc: fx.Pointer, p_nv: fx.Pointer, p_cnt: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer,
               p_err: fx.Pointer, rank: fx.Int32, rows: fx.Int32, limit: fx.Int32):
        body(p_desc, p_nv, p_cnt, p_tab, p_epoch, rank, rows)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


def send_stream(spec, BM, waves, per_block, p_desc, p_nv, p_cnt, p_tab, p_epoch, p_err, rank, rows, limit, p_cs):
    WORLD = spec.W
    tid, lane, wave = _tid_lane_wave()
    first = lane == 0
    want = (_epoch(p_epoch) + 1) & _EPOCH_BITS
    nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
    blocks = (nv + (BM - 1)) // BM
    n_chunks = (blocks + (CHB_S - 1)) // CHB_S
    tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
    for j in range(-(-(WORLD - 1) // waves)):
        sending = wave + j * waves < WORLD - 1
        k = sending.select(wave + j * waves, fx.Int32(0))
        ring = sdma.Ring(_address(p_desc), k, lane, WORLD - 1)
        wptr = ring.wptr()
        busy = _when_int(sending, lambda ring=ring, wptr=wptr: _idle_wait(ring, wptr, p_err, first, limit))
        _when(
            sending & (busy == 0),
            lambda k=k, ring=ring, wptr=wptr: _send_packets(
                spec, ring, wptr, lane, first, k, rank, rows, tab, want, blocks, n_chunks, p_cnt, BM, p_cs, per_block
            ),
        )
    gpu.barrier()
    _store_if(_rsrc(_address(p_epoch), 4), [fx.Uint32(want)], tid == 0, 0, SYS)


@functools.cache
def compile_push(spec, *, GROUP=0):
    assert 0 <= GROUP < PUSH_GROUPS, GROUP
    WORLD = spec.W

    def body(p_desc, p_src, p_tab, p_epoch, rank, nbytes, stride, off):
        _, lane, first, sending, k, ring, wptr = _queue(spec, p_desc)
        want = _epoch(p_epoch)
        tab = _rsrc(_address(p_tab), 3 * WORLD * 8)

        def submit():
            peer = (rank + 1 + k) & (WORLD - 1)
            src = _address(p_src) + fx.Int64(peer) * fx.Int64(nbytes)
            dst = _entry(tab, WORLD, 1, peer) + fx.Int64(rank) * fx.Int64(stride) + fx.Int64(off)
            flags = _entry(tab, WORLD, 2, peer)
            ncp = (nbytes + (SDMA_CHUNK - 1)) >> SDMA_CHUNK_SHIFT
            used = (ncp + 2) * sdma.SLOT
            size = (used + 63) & ~63
            offset, pad, new = ring.place(wptr, size)
            ring.pad(wptr, pad)

            def piece(i):
                n = nbytes - i * SDMA_CHUNK
                n = (n < SDMA_CHUNK).select(n, fx.Int32(SDMA_CHUNK))
                at = fx.Int64(i) * SDMA_CHUNK
                ring.store(offset + i * sdma.SLOT, sdma.copy_linear(src + at, dst + at, n) + sdma.nops(1))

            _loop(lane, ncp, 64, piece)
            tail = sdma.fence(flags + fx.Int64((push_flag(WORLD, GROUP) + rank) * 4), want) + sdma.nops(4)
            tail += sdma.fence(ring.done_address, fx.Int32(new)) + sdma.nops(4)
            ring.store(offset + ncp * sdma.SLOT, tail, first)
            ring.store(offset + used, sdma.nops(8), first & (size != used))
            ring.commit(new)

        _when(sending, submit)

    @flyc.kernel(name=PUSH_NAME + (f"_g{GROUP}" if GROUP else ""), known_block_size=[spec.THREADS, 1, 1])
    def kernel(p_desc: fx.Pointer, p_src: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer, rank: fx.Int32,
               nbytes: fx.Int32, stride: fx.Int32, off: fx.Int32):
        body(p_desc, p_src, p_tab, p_epoch, rank, nbytes, stride, off)

    return launcher(kernel, lambda a: (1, 1, 1), (spec.THREADS, 1, 1))


@functools.cache
def compile_x_order(*, WORLD, TOPK, COLS, E):
    assert E <= E_MAX and TOPK < COLS, (E, TOPK, COLS)
    NT = 64 * XO_WAVES

    def body(p_ids, p_perm, p_tab, rank, m):
        tid, lane, wave = _tid_lane_wave()
        cnt_at = _lds_base(XO_KEYS * 4 + 128)
        wt_at = cnt_at + XO_KEYS * 4
        dummy = wt_at + 64
        ids = _rsrc(_address(p_ids), m * (COLS * 4))
        perm = _rsrc(_address(p_perm), m * 8)
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        mine = tid < XO_KEYS
        _lds_put(mine.select(cnt_at + tid * 4, dummy), 0)
        gpu.barrier()

        def keys(i):
            out = []
            for u in range(XO_U):
                t = (i * XO_U + u) * NT + tid
                ok = t < m
                k = fx.Int32(E)
                for j in range(TOPK):
                    v = fx.Int32(_load_if(ids, ok, (t * COLS + j) * 4, 1)[0])
                    k = ((v >= 0) & (v < k)).select(v, k)
                out.append((t, ok, ok.select(cnt_at + k * 4, dummy)))
            return out

        rounds = (m + (NT * XO_U - 1)) // (NT * XO_U)
        _loop(0, rounds, 1, lambda i: [_lds_inc(at) for _, _, at in keys(i)])
        gpu.barrier()
        tot = _lds_word(mine.select(cnt_at + tid * 4, dummy))
        incl = tot
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put((lane == 63).select(wt_at + wave * 4, dummy), incl)
        gpu.barrier()
        first = incl - tot
        for w in range(XO_KEYS // 64):
            first = first + (wave > w).select(_lds_word(wt_at + w * 4), fx.Int32(0))
        for p in range(WORLD):
            need = _rsrc(_entry(tab, WORLD, 1, fx.Int32(p)), WORLD * E * 4)
            _store_if(need, [first + tot], mine & (tid < E) & (rank != p), (rank * E + tid) * 4, SYS)
        _lds_put(mine.select(cnt_at + tid * 4, dummy), first)
        gpu.barrier()
        rows = [_rsrc(_entry(tab, WORLD, 0, fx.Int32(p)), WORLD * m * 4) for p in range(WORLD)]

        def place(i):
            for t, ok, at in keys(i):
                pos = _lds_inc(at)
                _store_if(perm, [fx.Uint32(t), fx.Uint32(0)], ok, pos * 8)
                for p in range(WORLD):
                    _store_if(rows[p], [rank * m + (rank == p).select(t, pos)], ok, (rank * m + t) * 4, SYS)

        _loop(0, rounds, 1, place)
        rocdl.s_waitcnt(vmcnt=0)

    @flyc.kernel(name=XORDER_NAME, known_block_size=[NT, 1, 1])
    def kernel(p_ids: fx.Pointer, p_perm: fx.Pointer, p_tab: fx.Pointer, rank: fx.Int32, m: fx.Int32):
        body(p_ids, p_perm, p_tab, rank, m)

    return launcher(kernel, lambda a: (1, 1, 1), (NT, 1, 1))


def _missing(words):
    ones = fx.Uint32(0xFFFFFFFF)
    hit = None
    for w in words:
        h = ((w | fx.Uint32(0xFFFF0000)) == ones) | ((w | fx.Uint32(0xFFFF)) == ones)
        hit = h if hit is None else hit | h
    return hit


def _canonical(words):
    out = []
    for w in words:
        w = ((w | fx.Uint32(0xFFFF0000)) == fx.Uint32(0xFFFFFFFF)).select(w ^ fx.Uint32(0x8000), w)
        w = ((w | fx.Uint32(0xFFFF)) == fx.Uint32(0xFFFFFFFF)).select(w ^ fx.Uint32(0x80000000), w)
        out.append(w)
    return out


ROUTE_SUM_NAME = "a8w4_route_sum_h"
Y_NAME = "a8w4_hsplit_y"
CAT_NAME = "a8w4_hsplit_cat_lamport"


def cat_unit_cols(NP):
    return 256 if NP % 256 == 0 else 128


def cat_inbox_words(UNITS, WORLD, UC):
    return 2 * WORLD * UNITS * (UC // 2)


def _rne_words(acc):
    words = []
    for j in range(4):
        lo = acc[2 * j].bitcast(fx.Uint32)
        hi = acc[2 * j + 1].bitcast(fx.Uint32)
        lo = lo + fx.Uint32(0x7FFF) + ((lo >> 16) & fx.Uint32(1))
        hi = hi + fx.Uint32(0x7FFF) + ((hi >> 16) & fx.Uint32(1))
        words.append(_perm(hi, lo, 0x07060302))
    return words


def _add_bf16(a, b):
    acc = []
    for j in range(4):
        x, y = fx.Uint32(a[j]), fx.Uint32(b[j])
        acc.append((x << 16).bitcast(fx.Float32) + (y << 16).bitcast(fx.Float32))
        acc.append((x & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) + (y & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
    return _rne_words(acc)


def _route_words(routes, loc, tw, t, c, *, TOPK, COLS, NP, COL0, TW=True):
    acc = [fx.Float32(0.0)] * 8
    for s in range(TOPK):
        r = fx.Int32(_load(loc, (t * COLS + s) * 4, 0, 1)[0])
        w = _load(tw, (t * COLS + s) * 4, 0, 1)[0].bitcast(fx.Float32) if TW else None
        v = _load_if(routes, r >= 0, r * (NP * 2) + COL0 * 2 + c * 16, 4)
        for j in range(4):
            lo, hi = (v[j] << 16).bitcast(fx.Float32), (v[j] & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
            acc[2 * j] = acc[2 * j] + (lo if w is None else lo * w)
            acc[2 * j + 1] = acc[2 * j + 1] + (hi if w is None else hi * w)
    return _rne_words(acc)


def _route_rsrcs(p_r, p_loc, p_tw, M, COLS):
    return (_rsrc(_address(p_r), fx.Int32(_DROP - 0x100)), _rsrc(_address(p_loc), M * (COLS * 4)),
            _rsrc(_address(p_tw), M * (COLS * 4)))


@functools.cache
def compile_route_sum(*, N, TOPK, COLS, WGS, WORLD, PITCH=0, COL0=0, TW=True):
    assert N % 8 == 0, N
    CH = N // 8
    NP = PITCH or N

    name = ROUTE_SUM_NAME + ("_wt_rs" if TW else "_s") + (f"_c{COL0}" if PITCH else "")

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(p_r: fx.Pointer, p_loc: fx.Pointer, p_ms: fx.Pointer, p_tw: fx.Pointer, p_out: fx.Pointer,
               M: fx.Int32, rank: fx.Int32):
        g = fx.Int32(gpu.block_id("x")) * 256 + fx.Int32(gpu.thread_id("x"))
        rs = _route_rsrcs(p_r, p_loc, p_tw, M, COLS)
        out = _rsrc(_address(p_out), M * (N * 2))
        m = M // WORLD

        def piece(i):
            t = i // CH
            c = i - t * CH
            t = t + (t >= rank * m).select(m, fx.Int32(0))
            words = _route_words(*rs, t, c, TOPK=TOPK, COLS=COLS, NP=NP, COL0=COL0, TW=TW)
            _store(out, words, t * (N * 2) + c * 16, SYS)

        _loop(g, (M - m) * CH, WGS * 256, piece)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1), derived={"p_ms": lambda a: a["p_tw"]})


@functools.cache
def compile_y(*, WORLD, NP, STRIDE, GROUPS, TOPK, COLS, WGS, TW=True, SH=True):
    # GROUPS: (first column, columns, flag) of each push. It lands m * 2 * first column bytes in, computed from the
    # runtime m: given as a constant here, every row count would compile a kernel of its own.
    assert WORLD & (WORLD - 1) == 0 and NP % 8 == 0 and all(n % 8 == 0 for _, n, _ in GROUPS), (WORLD, GROUPS)
    CHO = NP // 8

    @flyc.kernel(name=Y_NAME + ("" if SH else "_s"), known_block_size=[256, 1, 1])
    def kernel(p_land: fx.Pointer, p_sh: fx.Pointer, p_home: fx.Pointer, p_flags: fx.Pointer, p_epoch: fx.Pointer,
               p_err: fx.Pointer, p_r: fx.Pointer, p_loc: fx.Pointer, p_ms: fx.Pointer, p_tw: fx.Pointer,
               M: fx.Int32, rank: fx.Int32, limit: fx.Int32):
        tid, lane, wave = _tid_lane_wave()
        g = fx.Int32(gpu.block_id("x")) * 256 + tid
        m = M // WORLD
        land = _rsrc(_address(p_land), fx.Int32(WORLD * STRIDE))
        sh = _rsrc(_address(p_sh), m * (WORLD * NP * 2))
        home = _rsrc(_address(p_home), m * (WORLD * NP * 2))
        rs = _route_rsrcs(p_r, p_loc, p_tw, M, COLS)

        def own(i):
            t = i // CHO
            c = i - t * CHO
            words = _route_words(*rs, rank * m + t, c, TOPK=TOPK, COLS=COLS, NP=NP, COL0=0, TW=TW)
            hoff = t * (WORLD * NP * 2) + rank * (NP * 2) + c * 16
            _store(home, _add_bf16(words, _load(sh, hoff, 0, 4)) if SH else words, hoff)

        _loop(g, m * CHO, WGS * 256, own)
        flags = _rsrc(_address(p_flags), flag_words(WORLD) * 4)
        want = _epoch(p_epoch)
        peer = (lane < WORLD) & (lane != rank)
        for col0, cols, at in GROUPS:
            CH = cols // 8

            def pending(at=at):
                seen = fx.Int32(_load_if(flags, peer, (at + lane) * 4, 1, aux=SYS)[0])
                return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

            def wait(pending=pending):
                _report_timeout(_spin(pending, limit) & (lane == 0), p_err, ERR_ENTRY)

            _when(wave == 0, wait)
            gpu.barrier()

            def piece(i, col0=col0, CH=CH):
                k = i // (m * CH)
                j = i - k * (m * CH)
                q = (rank + 1 + k) & (WORLD - 1)
                t = j // CH
                c = j - t * CH
                v = _load(land, q * STRIDE + m * (col0 * 2) + j * 16, 0, 4, aux=SYS)
                hoff = t * (WORLD * NP * 2) + (q * NP + col0) * 2 + c * 16
                _store(home, _add_bf16(v, _load(sh, hoff, 0, 4)) if SH else v, hoff)

            _loop(g, (WORLD - 1) * m * CH, WGS * 256, piece)

    return launcher(kernel, lambda a: (WGS, 1, 1), (256, 1, 1), derived={"p_ms": lambda a: a["p_tw"]})


@functools.cache
def compile_cat_lamport(*, WORLD, NP, COLS, UNITS, ROWB):
    assert WORLD in WORLDS and NP % 128 == 0 and 0 < COLS <= 64 and ROWB % 16 == 0, (WORLD, NP, COLS)
    UC = cat_unit_cols(NP)
    NW = UC // 128
    CU = NP // UC
    UB = 2 * UC
    INBOX = cat_inbox_words(UNITS, WORLD, UC) * 4
    ROW = WORLD * NP * 2
    PIECES = COLS * ROWB // 16
    ONES = [fx.Uint32(0xFFFFFFFF)] * NW
    SENT = [fx.Uint32(AR_SENTINEL)] * 4

    def unit(u, lane, M, rank, limit, land, slot, p_loc, p_src, p_out, p_tab, p_parity, p_err):
        t = u // CU
        c = u - t * CU
        col = c * UC + lane * (2 * NW)
        state = [_s_load(p_parity, u), _s_load(p_err, 0)]
        for q in range(0, 2 * WORLD, 4):
            row = _s_load(p_tab, q, count=4)
            state += [fx.Int32(row[i]) for i in range(4)]
        loc_rsrc = _rsrc(_address(p_loc), M * (COLS * 4))
        locs = fx.Int32(_load_if(loc_rsrc, lane < COLS, t * (COLS * 4) + lane * 4, 1)[0])
        src = _rsrc(_address(p_src), fx.Int32(_DROP - 0x100))
        rows = []
        for s in range(COLS):
            r = fx.Int32(rocdl.readlane(fx.Int32.ir_type, locs.ir_value(), fx.Int32(s).ir_value()))
            rows.append(_load_if(src, r >= 0, r * (NP * 2) + col * 2, NW))
        _keep(state)
        acc = None
        for words in rows:
            vals = []
            for w in words:
                vals += [(w << 16).bitcast(fx.Float32), (w & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)]
            acc = vals if acc is None else [a + b for a, b in zip(acc, vals)]
        sent = _canonical([_bf16_pair(acc[2 * j], acc[2 * j + 1]) for j in range(NW)])
        buf, err = state[0], state[1]
        bases = [_pack64(fx.Uint32(state[2 + 2 * i]), fx.Uint32(state[3 + 2 * i])) for i in range(WORLD)]
        out = _rsrc(_address(p_out), M * ROW)
        _store(out, sent, t * ROW + (rank * NP + col) * 2)
        own = _rsrc(_pick(bases, rank), INBOX)
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]

        def at(s):
            return ((buf * WORLD + s) * UNITS + u) * UB + lane * (4 * NW)

        for p in peers:
            _store(_rsrc(_pick(bases, p), INBOX), sent, at(rank), SYS)
        for q in range(WORLD):
            for i in range(-(-PIECES // (CU * 64))):
                k = c * 64 + lane + i * (CU * 64)
                _store_if(land, SENT, k < PIECES, q * slot + t * (COLS * ROWB) + k * 16, SYS)

        def poll():
            words, miss = [], None
            for s in peers:
                got = _load(own, at(s), 0, NW, aux=SYS)
                words += got
                m = _missing(got)
                miss = m if miss is None else miss | m
            return _ballot_any(miss), words

        late, words = _spin(poll, (err != fx.Int32(0)).select(fx.Int32(0), limit), carry=NW * (WORLD - 1),
                            cast=fx.Uint32)
        for k, s in enumerate(peers):
            _store(out, words[NW * k : NW * k + NW], t * ROW + (s * NP + col) * 2)
            _store(own, ONES, at(s), SYS)
        _report_timeout(late & (lane == 0), p_err, ERR_SUM)
        _store_if(_rsrc(_address(p_parity), UNITS * 4), [buf ^ fx.Int32(1)], lane == 0, u * 4)

    @flyc.kernel(name=CAT_NAME, known_block_size=[256, 1, 1])
    def kernel(p_loc: fx.Pointer, p_src: fx.Pointer, p_out: fx.Pointer, p_tab: fx.Pointer, p_parity: fx.Pointer,
               p_err: fx.Pointer, M: fx.Int32, rank: fx.Int32, limit: fx.Int32, p_land: fx.Pointer, p_lpar: fx.Pointer,
               slot: fx.Int32):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid & 63
        u = _uniform(fx.Int32(gpu.block_id("x")) * 4 + (tid >> 6))
        par = fx.Int32(_s_load(p_lpar, 0))
        land = _rsrc(_address(p_land) + fx.Int64(par) * fx.Int64(slot * WORLD), slot * WORLD)
        args = (p_loc, p_src, p_out, p_tab, p_parity, p_err)
        _when(u < M * CU, lambda: unit(u, lane, M, rank, limit, land, slot, *args))
        gpu.barrier()

        def arrive():
            old = fx.Int32(atomic_add_global_at(_address(p_lpar) + fx.Int64(4), 1))
            flip = [fx.Uint32(par ^ fx.Int32(1)), fx.Uint32(0)]
            _when(old == (M * CU + 3) // 4 - 1, lambda: _store(_rsrc(_address(p_lpar), 8), flip, fx.Int32(0), SYS))

        _when(tid == 0, arrive)

    return launcher(kernel, lambda a: ((a["M"] * CU + 3) // 4, 1, 1), (256, 1, 1))
