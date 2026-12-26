# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: I001
# fmt: off

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_add_global_at
from .common import _DROP, _EPOCH_BITS, ERR_ENTRY, SYS, WORLDS, _abs_bits_max, _address, _ballot_any, _bpermute, _entry
from .common import _f32_pairs, _fast_div_ok, _flag_peers, _fp8_byte, _fp8_word_q, _lanes_max, _lds_base, _lds_inc
from .common import _lds_put, _lds_word, _load, _load_if, _loop, _loop_carry, _pack_bytes, _peers_pending, _quant_fast
from .common import _quantizer, _row_scale, _rsrc, _store, _store_if, _tid_lane_wave, _uniform, _uniform_if, _wave0_wait
from .common import _when, launcher


def _ag_x(x_rsrc, r, ok, lane, H):
    cols = [(c * 1024 + lane * 16, ok) for c in range(H // 1024)]
    raw = []
    for col, live in cols:
        at = r * (2 * H) + col * 2
        raw.append(_load_if(x_rsrc, live, at, 4) + _load_if(x_rsrc, live, at + 16, 4))
    return cols, raw


def _ag_routes(ids_rsrc, tw_rsrc, r, ok, lane, WIDTH):
    id_word = _load_if(ids_rsrc, ok & (lane >= 1) & (lane <= WIDTH), (r * WIDTH + lane - 1) * 4, 1)[0]
    tw_word = _load_if(tw_rsrc, ok & (lane > WIDTH) & (lane < 1 + 2 * WIDTH), (r * WIDTH + lane - (1 + WIDTH)) * 4, 1)[0]
    return id_word, tw_word


def _ag_quant(raw):
    values = [_f32_pairs(words) for words in raw]
    peak = _lanes_max(_abs_bits_max([v for chunk in values for v in chunk]), (32, 16, 8, 4, 2, 1))
    scale = _row_scale(peak.bitcast(fx.Float32))
    recip = fx.Float32(1.0) / scale
    return scale, recip, _ag_scale_odd(scale), values


def ag_push(x_rsrc, ids_rsrc, tw_rsrc, inbox, m, rank, lane, wave, H, WIDTH):
    REC = H + AG_META
    MW = 1 + 2 * WIDTH

    def push(q):
        r = q * 4 + wave
        ok = r < m
        g = rank * m + r
        cols, raw = _ag_x(x_rsrc, r, ok, lane, H)
        id_word, tw_word = _ag_routes(ids_rsrc, tw_rsrc, r, ok, lane, WIDTH)
        scale, recip, odd, values = _ag_quant(raw)
        for (col, live), chunk in zip(cols, values):
            words = _ag_fp8_words(chunk, scale, recip, odd)
            _store_if(inbox, words, live, g * REC + col, SYS)
        meta = (lane == 0).select(scale.bitcast(fx.Uint32), (lane <= WIDTH).select(id_word, tw_word))
        _store_if(inbox, [meta], ok & (lane < MW), g * REC + H + lane * 4, SYS)

    _loop(0, (m + 3) // 4, 1, push)


AG_NAME = "a8w4_quant_ag"
AG_NWG_MAX = 256
AG_META = 128
AG_WIDTH_MAX = (AG_META // 4 - 1) // 2
AG_CHUNK = 1024


def ag_inbox_bytes(H, rows):
    return rows * (H + AG_META)


def ag_flag_words(WORLD):
    return AG_NWG_MAX * WORLD


def ag_grid(m, nwg=AG_NWG_MAX):
    return min(nwg, AG_NWG_MAX, -(-m // 4))


def ag_name(PREQ=False, HEAD=False):
    return AG_NAME + ("_pq" if PREQ else "") + ("_head" if HEAD else "")


AG_STREAM_WORDS = 8 * 64


def ag_stream_flag0(WORLD):
    return ag_flag_words(WORLD) + WORLD


def ag_route_flag0(WORLD):
    return ag_stream_flag0(WORLD) + AG_STREAM_WORDS


def ag_entry_flag_words(WORLD):
    return ag_route_flag0(WORLD) + AG_NWG_MAX * WORLD


AG_SDONE = AG_NWG_MAX
AG_EPOCH_WORDS = AG_SDONE + 32
AG_SORT_GEN = 128
AG_SORT_NWG = 64
AG_SCALE_MIN = 2.0**-60


def _ag_scale_odd(scale):
    return _ballot_any(
        (scale < AG_SCALE_MIN) | (scale > 3.0e38) | (scale != scale)  # noqa: PLR0124
    )


def _ag_fp8_words(values, scale, recip, odd):
    fast = [
        _fp8_word_q(*[_quant_fast(v, scale, recip, 1) for v in values[i : i + 4]])
        for i in range(0, len(values), 4)
    ]
    return _uniform_if(
        odd,
        lambda: [_pack_bytes([_fp8_byte(v / scale) for v in values[i : i + 4]]) for i in range(0, len(values), 4)],
        fast,
    )


def quant_ag_body(*, WORLD, H, WIDTH, HEAD=None, SORT=False):
    assert WORLD in WORLDS, WORLD
    assert H % AG_CHUNK == 0, H
    assert 1 <= WIDTH <= AG_WIDTH_MAX, WIDTH
    CHUNKS = H // 1024
    SENT = CHUNKS if HEAD is None else HEAD
    assert 0 <= SENT <= CHUNKS, HEAD
    MW = 1 + 2 * WIDTH

    def body(p_x, p_ids, p_tw, p_xq, p_xs, p_ido, p_two, p_tab, p_epoch, p_err, m, rank, limit, nwg, w=None):
        tid, lane, wave = _tid_lane_wave()
        if w is None:
            w = fx.Int32(gpu.block_id("x"))
        M = m * WORLD
        quads = (m + 3) // 4
        tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
        rec_bytes = M * (H + 4 * MW)
        flag_bytes = (ag_entry_flag_words(WORLD) if SORT else ag_flag_words(WORLD)) * 4
        peers = [(rank + k) & (WORLD - 1) for k in range(1, WORLD)]
        peer_inbox = [_rsrc(_entry(tab, WORLD, 0, p), rec_bytes) for p in peers]
        peer_flags = [_rsrc(_entry(tab, WORLD, 1, p), flag_bytes) for p in peers]
        own_inbox = _rsrc(_entry(tab, WORLD, 0, rank), rec_bytes)
        own_flags = _rsrc(_entry(tab, WORLD, 1, rank), flag_bytes)
        x_rsrc = _rsrc(_address(p_x), m * (2 * H))
        ids_rsrc = _rsrc(_address(p_ids), m * (WIDTH * 4))
        tw_rsrc = _rsrc(_address(p_tw), m * (WIDTH * 4))
        xq_rsrc = _rsrc(_address(p_xq), M * H)
        xs_rsrc = _rsrc(_address(p_xs), M * 4)
        ido_rsrc = _rsrc(_address(p_ido), M * (WIDTH * 4))
        two_rsrc = _rsrc(_address(p_two), M * (WIDTH * 4))
        ep_rsrc = _rsrc(_address(p_epoch), (AG_EPOCH_WORDS if SORT else AG_NWG_MAX) * 4)
        err_rsrc = _rsrc(_address(p_err), 4)
        epoch = fx.Int32(_uniform(_load(ep_rsrc, w * 4, 0, 1)[0])) + 1
        want = epoch & _EPOCH_BITS

        def store_meta(g, ok, word):
            _store_if(xs_rsrc, [word], ok & (lane == 0), g * 4)
            _store_if(ido_rsrc, [word], ok & (lane >= 1) & (lane <= WIDTH), (g * WIDTH + lane - 1) * 4)
            _store_if(two_rsrc, [word], ok & (lane > WIDTH) & (lane < MW), (g * WIDTH + lane - (1 + WIDTH)) * 4)

        def meta_at(g):
            xs0 = M * H
            ido0 = xs0 + M * 4 - 4
            two0 = ido0 + M * (WIDTH * 4) - WIDTH * 4
            return (lane == 0).select(xs0 + g * 4, (lane <= WIDTH).select(ido0, two0) + (g * WIDTH + lane) * 4)

        def push(q):
            r = q * 4 + wave
            ok = r < m
            g = rank * m + r
            if not SORT:
                id_word, tw_word = _ag_routes(ids_rsrc, tw_rsrc, r, ok, lane, WIDTH)
                scale_bits = _load_if(xs_rsrc, ok & (lane == 0), g * 4, 1)[0]
                meta = (lane == 0).select(scale_bits, (lane <= WIDTH).select(id_word, tw_word))
                meta_ok = ok & (lane < MW)
                store_meta(g, ok, meta)
            else:
                cols, raw = _ag_x(x_rsrc, r, ok, lane, H)
                scale, recip, odd, values = _ag_quant(raw)
                for c, ((col, live), chunk) in enumerate(zip(cols, values)):
                    words = _ag_fp8_words(chunk, scale, recip, odd)
                    _store_if(xq_rsrc, words, live, g * H + col)
                    for inbox in peer_inbox if c < SENT else []:
                        _store_if(inbox, words, live, g * H + col, SYS)
                meta, meta_ok = scale.bitcast(fx.Uint32), ok & (lane == 0)
                store_meta(g, meta_ok, meta)
            at = meta_at(g)
            for inbox in peer_inbox:
                _store_if(inbox, [meta], meta_ok, at, SYS)

        def route(q):
            r = q * 4 + wave
            ok = r < m
            id_word, tw_word = _ag_routes(ids_rsrc, tw_rsrc, r, ok, lane, WIDTH)
            word = (lane <= WIDTH).select(id_word, tw_word)
            at = meta_at(rank * m + r)
            for inbox in [own_inbox] + peer_inbox:
                _store_if(inbox, [word], ok & (lane >= 1) & (lane < MW), at, SYS)

        if SORT:
            base = fx.Int32(_uniform(_load(ep_rsrc, AG_SDONE * 4, 0, 1, aux=SYS)[0]))
            _loop(w, quads, nwg, route)
            routed = (ag_route_flag0(WORLD) + w * WORLD + rank) * 4
            _flag_peers(peer_flags + [own_flags], lambda: [want], lambda p: (tid == 0).select(routed, fx.Int32(_DROP)))
        _loop(w, quads, nwg, push)
        _flag_peers(peer_flags, lambda: [want], lambda p: (tid == 0).select((w * WORLD + rank) * 4, fx.Int32(_DROP)))
        pending = _peers_pending(own_flags, w, want, lane, rank, WORLD)
        _wave0_wait(
            pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY)
        if SORT:
            def unsorted():
                seen = fx.Int32(_uniform(_load(ep_rsrc, AG_SDONE * 4, 0, 1, aux=SYS)[0]))
                return fx.Uint32(seen - base) < fx.Uint32(AG_SORT_GEN)

            _wave0_wait(
                unsorted, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY)
        _store_if(ep_rsrc, [epoch], tid == 0, w * 4)

    return body


@functools.cache
def compile_quant_ag(*, WORLD, H, WIDTH):
    body = quant_ag_body(WORLD=WORLD, H=H, WIDTH=WIDTH)

    @flyc.kernel(name=ag_name(True, True), known_block_size=[256, 1, 1])
    def kernel(p_x: fx.Pointer, p_ids: fx.Pointer, p_tw: fx.Pointer, p_xq: fx.Pointer, p_xs: fx.Pointer,
               p_ido: fx.Pointer, p_two: fx.Pointer, p_tab: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer,
               m: fx.Int32, rank: fx.Int32, limit: fx.Int32, nwg: fx.Int32):
        body(p_x, p_ids, p_tw, p_xq, p_xs, p_ido, p_two, p_tab, p_epoch, p_err, m, rank, limit, nwg)

    return launcher(kernel, lambda a: (a["nwg"], 1, 1), (256, 1, 1))


_PREP_PIECE = 256
_PREP_ROUND = 4096
_PREP_SORT_WGS = 64
PREP_CHUNK = 512


def stream_prep_sizes(M, TOPK, E, BM):
    routes = M * TOPK
    blocks = (routes + min(E, routes) * (BM - 1)) // BM
    pieces = -(-routes // _PREP_PIECE)
    span = max(1, -(-pieces // _PREP_SORT_WGS))
    return -(-pieces // span), blocks * BM, blocks


def _sorter(*, TOPK, E, BM, det, starts=False, aux=0):
    LOG_BM = BM.bit_length() - 1
    EPT = -(-E // 256)
    ES = 256 * EPT
    CNT, BEF, CUR = 0, ES + 64, 2 * (ES + 64)
    WTOT = 3 * (ES + 64)
    ZERO_ROUNDS = -(-2 * (ES + 64) // 256)
    WC = max(WTOT + (8 if starts else 4), 256 * ZERO_ROUNDS)
    WC_ROUNDS = -(-(4 * ES + 64) // 256)

    def round_ids(base, tid, ids_rsrc):
        return [
            w
            for u in range(_PREP_ROUND // 1024)
            for w in _load(ids_rsrc, (base + (tid + 256 * u) * 4) * 4, 0, 4, aux=aux)
        ]

    def count(lds, base, tid, lane, R, start, words, before):
        for u in range(_PREP_ROUND // 1024):
            for v in range(4):
                i = base + (tid + 256 * u) * 4 + v
                e = fx.Int32(words[4 * u + v])
                ok = (i < R) & (e >= 0) & (e < E)
                ok = ok & (i % TOPK != TOPK - 1)
                _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
                if before:
                    _lds_inc(lds + (ok & (i < start)).select(BEF + e, BEF + ES + lane) * 4)

    def histogram(lds, base, tid, lane, R, start, words):
        _when(
            base < start,
            lambda: count(lds, base, tid, lane, R, start, words, True),
            lambda: count(lds, base, tid, lane, R, start, words, False),
        )

    def wave_scan(lane, local):
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute((lane - d) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        return incl

    def scan(lds, tid, lane, wave, shift, M):
        counts = [_lds_word(lds + (CNT + tid * EPT + k) * 4) for k in range(EPT)]
        padded = [((c + (BM - 1)) >> LOG_BM) << LOG_BM for c in counts]
        local = padded[0]
        for p in padded[1:]:
            local = local + p
        incl = wave_scan(lane, local)
        _lds_put(lds + (lane == 63).select(WTOT + wave, CNT + ES + lane) * 4, incl)
        if starts:
            ulocal = counts[0]
            for c in counts[1:]:
                ulocal = ulocal + c
            uincl = wave_scan(lane, ulocal)
            _lds_put(lds + (lane == 63).select(WTOT + 4 + wave, CNT + ES + lane) * 4, uincl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        firsts = None
        if starts:
            utotals = [_lds_word(lds + (WTOT + 4 + w) * 4) for w in range(4)]
            ustart = uincl - ulocal + M
            for w in range(3):
                ustart = ustart + (wave > w).select(utotals[w], fx.Int32(0))
            firsts = []
            for k in range(EPT):
                firsts.append(ustart)
                ustart = ustart + counts[k]
            firsts.append(utotals[0] + utotals[1] + utotals[2] + utotals[3] + M)
        offset = incl - local
        if shift is not None:
            offset = offset + shift
        for w in range(3):
            offset = offset + (wave > w).select(totals[w], fx.Int32(0))
        offsets = []
        for k in range(EPT):
            offsets.append(offset)
            offset = offset + padded[k]
            e = tid * EPT + k
            _lds_put(lds + (CUR + e) * 4, offsets[k] + _lds_word(lds + (BEF + e) * 4))
        total = totals[0] + totals[1] + totals[2] + totals[3]
        return counts, padded, offsets, total, firsts

    def scatter(lds, lane, wave, R, i, ids, weights, sid_rsrc, sw_rsrc, loc_rsrc):
        e = fx.Int32(ids)
        ok = (i < R) & (e >= 0) & (e < E)
        ok = ok & (i % TOPK != TOPK - 1)
        if det:
            key = ok.select(e, fx.Int32(-1))
            safe = ok.select(e, fx.Int32(0))
            _lds_inc(lds + ok.select(WC + wave * ES + e, WC + 4 * ES + lane) * 4)
            gpu.barrier()
            counts = [_lds_word(lds + (WC + w * ES + safe) * 4) for w in range(4)]
            before, after, mine = fx.Int32(0), fx.Int32(0), fx.Int32(0)
            for w in range(4):
                before = before + (wave > w).select(counts[w], fx.Int32(0))
                after = after + (wave < w).select(counts[w], fx.Int32(0))
                mine = mine + (wave == w).select(counts[w], fx.Int32(0))

            def lower(j, st):
                other = fx.Int32(rocdl.readlane(fx.Int32.ir_type, key.ir_value(), j.ir_value()))
                return [st[0] + ((other == key) & (lane > j)).select(fx.Int32(1), fx.Int32(0))]

            rank = _loop_carry(0, 64, 1, [fx.Int32(0)], lower)[0]
            pos = _lds_word(lds + (CUR + safe) * 4) + before + rank
        else:
            pos = _lds_inc(lds + ok.select(CUR + e, CUR + ES + lane) * 4)
        token = i // TOPK
        row = ok.select(pos * 4, fx.Int32(_DROP))
        _store(sid_rsrc, [fx.Uint32(token | ((i - token * TOPK) << 24))], row)
        _store(sw_rsrc, [fx.Uint32(weights)], row)
        keep = i < R
        keep = keep & (i % TOPK != TOPK - 1)
        _store_if(loc_rsrc, [fx.Uint32(ok.select(pos, fx.Int32(-1)))], keep, i * 4)
        if det:
            last = ok & (rank == mine - 1) & (after == 0)
            gpu.barrier()
            _lds_put(lds + last.select(CUR + safe, WC + 4 * ES + lane) * 4, pos + 1)
            _lds_put(lds + ok.select(WC + wave * ES + safe, WC + 4 * ES + lane) * 4, fx.Int32(0))
            gpu.barrier()

    def rsrcs(R, rows, p_ids, p_w, p_sid, p_sw, p_se, p_loc):
        return (
            _rsrc(_address(p_ids), (R * 4 + 15) & -16),
            _rsrc(_address(p_w), (R * 4 + 15) & -16),
            _rsrc(_address(p_sid), rows * 4),
            _rsrc(_address(p_sw), rows * 4),
            _rsrc(_address(p_se), (rows >> LOG_BM) * 4),
            _rsrc(_address(p_loc), R * 4),
        )

    def shared_rows(k, tid, M, sb_rows, ids_rsrc, w_rsrc, sid_rsrc, sw_rsrc, se_rsrc, loc_rsrc, cs_rsrc=None):
        p = k * 256 + tid
        real = p < M
        last = p * TOPK + (TOPK - 1)
        first_id = fx.Int32(_load_if(ids_rsrc, real, p * TOPK * 4, 1, aux=aux)[0])
        last_id = fx.Int32(_load_if(ids_rsrc, real, last * 4, 1, aux=aux)[0])
        weight = _load_if(w_rsrc, real, last * 4, 1, aux=aux)[0]
        live = real & (first_id >= 0) & (last_id == E)
        inside = p < sb_rows
        token = real.select(p | ((TOPK - 1) << 24), M)
        _store_if(sid_rsrc, [fx.Uint32(token)], inside, p * 4)
        _store_if(sw_rsrc, [live.select(weight, fx.Uint32(0))], inside, p * 4)
        _store_if(loc_rsrc, [fx.Uint32(live.select(p, fx.Int32(-1)))], real, last * 4)
        head = inside & ((p & (BM - 1)) == 0)
        _store_if(se_rsrc, [fx.Uint32(E)], head, (p >> LOG_BM) * 4)
        if cs_rsrc is not None:
            _store_if(cs_rsrc, [fx.Uint32(p)], head, (p >> LOG_BM) * 4)

    @flyc.jit
    def sort_wg(lds, tid, lane, wave, wg, M, n_sort, rows, ptrs, p_nv, shift=None, p_cnt=None, before=None,
                cs_rsrc=None):
        R = M * TOPK
        span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
        start = wg * span * _PREP_PIECE
        ids_rsrc, w_rsrc, sid_rsrc, sw_rsrc, se_rsrc, loc_rsrc = rsrcs(R, rows, *ptrs)
        if const_expr(before is not None):
            before()
        first = [
            _load(ids_rsrc, (start + tid) * 4, 0, 1, aux=aux)[0],
            _load(w_rsrc, (start + tid) * 4, 0, 1, aux=aux)[0],
        ]
        for j in range_constexpr(ZERO_ROUNDS):
            _lds_put(lds + (tid + 256 * j) * 4, 0)
        if const_expr(det):
            for j in range_constexpr(WC_ROUNDS):
                _lds_put(lds + (WC + tid + 256 * j) * 4, 0)
        gpu.barrier()
        if const_expr(p_cnt is not None):
            cnt_rsrc = _rsrc(_address(p_cnt), n_sort * (ES * 4))
            tot, bef = [fx.Int32(0)] * EPT, [fx.Int32(0)] * EPT
            for w in range_constexpr(_PREP_SORT_WGS):
                got = _load_if(cnt_rsrc, n_sort > w, (w * ES + tid * EPT) * 4, EPT)
                for k in range_constexpr(EPT):
                    c = fx.Int32(got[k])
                    tot[k] = tot[k] + c
                    bef[k] = bef[k] + (wg > w).select(c, fx.Int32(0))
            for k in range_constexpr(EPT):
                _lds_put(lds + (CNT + tid * EPT + k) * 4, tot[k])
                _lds_put(lds + (BEF + tid * EPT + k) * 4, bef[k])
        else:
            for base, ids in range(fx.Int32(0), R, fx.Int32(_PREP_ROUND), init=round_ids(0, tid, ids_rsrc)):
                ahead = round_ids(fx.Int32(base) + _PREP_ROUND, tid, ids_rsrc)
                histogram(lds, fx.Int32(base), tid, lane, R, start, list(ids))
                counted = yield ahead  # noqa: F841
        gpu.barrier()
        counts, padded, offsets, total, firsts = scan(lds, tid, lane, wave, shift, M)
        gpu.barrier()
        for u, own in range(fx.Int32(0), span, fx.Int32(1), init=first):
            i = start + fx.Int32(u) * _PREP_PIECE + tid
            ahead = (i + _PREP_PIECE) * 4
            following = [_load(ids_rsrc, ahead, 0, 1, aux=aux)[0], _load(w_rsrc, ahead, 0, 1, aux=aux)[0]]
            scatter(lds, lane, wave, R, i, own[0], own[1], sid_rsrc, sw_rsrc, loc_rsrc)
            placed = yield following  # noqa: F841
        for k in range_constexpr(EPT):
            expert = tid * EPT + k
            owned = (expert < E) & (expert - (expert // n_sort) * n_sort == wg)
            b0 = offsets[k] >> LOG_BM
            b1 = b0 + owned.select(padded[k] >> LOG_BM, fx.Int32(0))
            for b in range(b0, b1):
                _store(se_rsrc, [fx.Uint32(expert)], b * 4)
                if const_expr(starts):
                    _store(cs_rsrc, [fx.Uint32(firsts[k] + (b - b0) * BM)], b * 4)
            p0 = offsets[k] + counts[k]
            p1 = owned.select(offsets[k] + padded[k], p0)
            p4 = (p0 + 3) & -4
            p4 = (p4 < p1).select(p4, p1)
            for p in range(p0, p4):
                _store(sid_rsrc, [fx.Uint32(M)], p * 4)
                _store(sw_rsrc, [fx.Uint32(0)], p * 4)
            for p in range(p4, p1, fx.Int32(4)):
                _store(sid_rsrc, [fx.Uint32(M)] * 4, p * 4)
                _store(sw_rsrc, [fx.Uint32(0)] * 4, p * 4)
        valid = total
        if const_expr(shift is not None):
            valid = total + shift
        _store_if(_rsrc(_address(p_nv), 8), [fx.Uint32(valid), fx.Uint32(M)], (wg == 0) & (tid == 0), fx.Int32(0))
        if const_expr(starts):
            _store_if(cs_rsrc, [fx.Uint32(firsts[EPT])], (wg == 0) & (tid == 0), (valid >> LOG_BM) * 4)

    return types.SimpleNamespace(
        LDS_WORDS=WC + 256 * WC_ROUNDS if det else WC, CNT=CNT, ES=ES, rsrcs=rsrcs, shared_rows=shared_rows,
        sort_wg=sort_wg,
    )


def compile_stream_prep(*, H, TOPK, E, BM, SPLIT=0):
    assert H % PREP_CHUNK == 0 and BM & (BM - 1) == 0, (H, BM)
    chunks = H // PREP_CHUNK
    LOG_BM = BM.bit_length() - 1
    S = _sorter(TOPK=TOPK, E=E, BM=BM, det=SPLIT > 0)
    CNT, ES = S.CNT, S.ES

    def count_only(tid, lane, wg, lds, p_ids, p_cnt, M, n_sort):
        R = M * TOPK
        span = ((R + (_PREP_PIECE - 1)) // _PREP_PIECE + n_sort - 1) // n_sort
        start = wg * span * _PREP_PIECE
        ids_rsrc = _rsrc(_address(p_ids), (R * 4 + 15) & -16)
        for j in range_constexpr(-(-(ES + 64) // 256)):
            _lds_put(lds + (CNT + tid + 256 * j) * 4, 0)
        gpu.barrier()

        def piece(u, own):
            i = start + u * _PREP_PIECE + tid
            following = fx.Int32(_load(ids_rsrc, (i + _PREP_PIECE) * 4, 0, 1)[0])
            e = own[0]
            ok = (i < R) & (e >= 0) & (e < E)
            ok = ok & (i % TOPK != TOPK - 1)
            _lds_inc(lds + ok.select(CNT + e, CNT + ES + lane) * 4)
            return [following]

        _loop_carry(0, span, 1, [fx.Int32(_load(ids_rsrc, (start + tid) * 4, 0, 1)[0])], piece)
        gpu.barrier()
        cnt_rsrc = _rsrc(_address(p_cnt), n_sort * (ES * 4))
        for j in range_constexpr(ES // 256):
            e = tid + 256 * j
            _store(cnt_rsrc, [fx.Uint32(_lds_word(lds + (CNT + e) * 4))], (wg * ES + e) * 4)

    def quant(q, lane, wave, M, p_x, p_xq, p_xs):
        row = q * 4 + wave
        live = row < M
        in_rsrc = _rsrc(_address(p_x), M * (H * 2))
        values = []
        for c in range(chunks):
            for word in _load_if(in_rsrc, live, row * (H * 2) + (c * 64 + lane) * 16, 4):
                values.append((word << 16).bitcast(fx.Float32))
                values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
        amax = _lanes_max(_abs_bits_max(values), (32, 16, 8, 4, 2, 1)).bitcast(fx.Float32)
        scale = _row_scale(amax)
        quantize = _quantizer(scale, 1)
        quads = [values[k : k + 4] for k in range(0, len(values), 4)]
        fast = [_fp8_word_q(*[quantize(v) for v in quad]) for quad in quads]
        slow = fx.Int64(rocdl.ballot(T.i64, _raw(_fast_div_ok(amax)))) == fx.Int64(0)
        words = _uniform_if(slow, lambda: [_pack_bytes([_fp8_byte(v / scale) for v in quad]) for quad in quads], fast)
        out_rsrc = _rsrc(_address(p_xq), M * H)
        for c in range(chunks):
            _store_if(out_rsrc, words[2 * c : 2 * c + 2], live, row * H + (c * 64 + lane) * 8)
        _store_if(_rsrc(_address(p_xs), M * 4), [scale.bitcast(fx.Uint32)], live & (lane == 0), row * 4)

    KNAME = {1: "a8w4_stream_sort_det_count", 2: "a8w4_stream_sort_det_split"}.get(SPLIT)

    @flyc.kernel(known_block_size=[256, 1, 1], **({"name": KNAME} if SPLIT else {}))
    def a8w4_stream_prep(p_ids: fx.Pointer, p_w: fx.Pointer, p_x: fx.Pointer, p_sid: fx.Pointer, p_sw: fx.Pointer,
                         p_se: fx.Pointer, p_nv: fx.Pointer, p_loc: fx.Pointer, p_xq: fx.Pointer, p_xs: fx.Pointer,
                         p_out: fx.Pointer, M: fx.Int32, n_sort: fx.Int32, rows: fx.Int32):
        tid, lane, wave = _tid_lane_wave()
        wg = fx.Int32(gpu.block_id("x"))
        lds = _lds_base(S.LDS_WORDS * 4)
        sb_rows = None
        if const_expr(SPLIT == 0):
            sb_rows = ((M + (BM - 1)) >> LOG_BM) << LOG_BM
        ptrs = (p_ids, p_w, p_sid, p_sw, p_se, p_loc)
        if const_expr(SPLIT == 1):
            count_only(tid, lane, wg, lds, p_ids, p_xq, M, n_sort)
        elif wg < n_sort:
            S.sort_wg(lds, tid, lane, wave, wg, M, n_sort, rows, ptrs, p_nv, shift=sb_rows,
                      p_cnt=p_xq if SPLIT == 2 else None)
        else:
            if const_expr(SPLIT == 0):
                rows_args = (tid, M, sb_rows, *S.rsrcs(M * TOPK, rows, *ptrs))
                q = wg - n_sort
                nq = (M + 3) // 4
                _when(
                    q < nq,
                    lambda: quant(q, lane, wave, M, p_x, p_xq, p_xs),
                    lambda: S.shared_rows(q - nq, *rows_args),
                )
            else:
                quant(wg - n_sort, lane, wave, M, p_x, p_xq, p_xs)

    def grid(a):
        if SPLIT:
            return (a["n_sort"], 1, 1)
        return (a["n_sort"] + (a["M"] + 3) // 4 + ((a["M"] + (BM - 1)) // BM * BM + 255) // 256, 1, 1)

    return launcher(a8w4_stream_prep, grid, (256, 1, 1))


def kernel_name(HEAD=None):
    return AG_NAME + "_stream" + "_head" * (HEAD is not None) + "_sort_det"


def _sort_arrive(WORLD, p_tab, p_epoch, p_err, rank, limit, nwg, j, n_sort):
    tid, lane, wave = _tid_lane_wave()
    tab = _rsrc(_address(p_tab), 2 * WORLD * 8)
    own_flags = _rsrc(_entry(tab, WORLD, 1, rank), ag_entry_flag_words(WORLD) * 4)
    ep_rsrc = _rsrc(_address(p_epoch), AG_EPOCH_WORDS * 4)
    err_rsrc = _rsrc(_address(p_err), 4)
    live = lane < nwg
    want = (fx.Int32(_load_if(ep_rsrc, live, lane * 4, 1, aux=SYS)[0]) + 1) & _EPOCH_BITS
    flags = (ag_route_flag0(WORLD) + lane * WORLD) * 4

    def pending():
        seen = []
        for q in range(0, WORLD, 4):
            seen += _load_if(own_flags, live, flags if q == 0 else flags + 4 * q, min(4, WORLD - q), aux=SYS)
        late = fx.Int32(seen[0]) != want
        for s in range(1, WORLD):
            late = late | (fx.Int32(seen[s]) != want)
        return _ballot_any(live & late)

    _wave0_wait(pending, limit, err_rsrc, p_err, lane, wave, ERR_ENTRY)
    step = (j == 0).select(fx.Int32(AG_SORT_GEN + 1) - n_sort, fx.Int32(1))
    _when(tid == 0, lambda: atomic_add_global_at(_address(p_epoch) + fx.Int64(AG_SDONE * 4), step))


@functools.cache
def compile_entry_sort(spec, *, BM, HEAD=None):
    WORLD, H, TOPK, E = spec.W, spec.H, spec.COLS, spec.E
    assert H % PREP_CHUNK == 0 and H % AG_CHUNK == 0 and BM in (16, 32, 64), (H, BM)
    LOG_BM = BM.bit_length() - 1
    S = _sorter(TOPK=TOPK, E=E, BM=BM, det=True, starts=True, aux=SYS)
    push = quant_ag_body(WORLD=WORLD, H=H, WIDTH=TOPK, HEAD=HEAD, SORT=True)

    @flyc.kernel(known_block_size=[256, 1, 1], name=kernel_name(HEAD))
    def a8w4_quant_ag_stream_sort(p_ids: fx.Pointer, p_w: fx.Pointer, p_x: fx.Pointer, p_sid: fx.Pointer,
                                  p_sw: fx.Pointer, p_se: fx.Pointer, p_nv: fx.Pointer, p_loc: fx.Pointer,
                                  p_xq: fx.Pointer, p_xs: fx.Pointer, p_out: fx.Pointer, M: fx.Int32, n_sort: fx.Int32,
                                  rows: fx.Int32, p_xl: fx.Pointer, p_idl: fx.Pointer, p_twl: fx.Pointer,
                                  p_tab: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer, m: fx.Int32,
                                  rank: fx.Int32, limit: fx.Int32, nwg: fx.Int32, p_cs: fx.Pointer, p_cnt: fx.Pointer,
                                  chunks: fx.Int32):
        tid, lane, wave = _tid_lane_wave()
        wg = fx.Int32(gpu.block_id("x"))
        n_like = n_sort + ((((M + (BM - 1)) >> LOG_BM) << LOG_BM) + 255) // 256
        entry_sync = (WORLD, p_tab, p_epoch, p_err, rank, limit, nwg)
        wg = (wg < nwg).select(wg + n_like, wg - nwg)
        lds = _lds_base(S.LDS_WORDS * 4)
        cs_rsrc = _rsrc(_address(p_cs), ((rows >> LOG_BM) + 1) * 4)
        sb_rows = ((M + (BM - 1)) >> LOG_BM) << LOG_BM
        ptrs = (p_ids, p_w, p_sid, p_sw, p_se, p_loc)
        if wg < n_sort:
            def before():
                _sort_arrive(*entry_sync, wg, n_like)
                cnt = _rsrc(_address(p_cnt), chunks * 4)
                zero = lambda c: _store_if(cnt, [fx.Uint32(0)], c >= 0, c * 4, SYS)
                _when(wg == 0, lambda: _loop(tid, chunks, 256, zero))

            S.sort_wg(lds, tid, lane, wave, wg, M, n_sort, rows, ptrs, p_nv, shift=sb_rows, before=before,
                      cs_rsrc=cs_rsrc)
        else:
            rows_args = (tid, M, sb_rows, *S.rsrcs(M * TOPK, rows, *ptrs), cs_rsrc)
            k = wg - n_sort

            def rows_after_routes():
                _sort_arrive(*entry_sync, wg, n_like)
                S.shared_rows(k, *rows_args)

            entry = (p_xl, p_idl, p_twl, p_xq, p_xs, p_ids, p_w, p_tab, p_epoch, p_err, m, rank, limit, nwg)
            _when(k < n_like - n_sort, rows_after_routes, lambda: push(*entry, wg - n_like))

    def grid(a):
        wgs = a["n_sort"] + ((a["M"] + (BM - 1)) // BM * BM + 255) // 256
        return (wgs + a["nwg"], 1, 1)

    return launcher(a8w4_quant_ag_stream_sort, grid, (256, 1, 1))
