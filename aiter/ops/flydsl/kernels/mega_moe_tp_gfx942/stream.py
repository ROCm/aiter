# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: I001
# fmt: off

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from ..communication_ops_utils import atomic_add_global_at
from . import xfer
from .common import _DROP, _EPOCH_BITS, _SMALL_SCALE, ACTS, AR_SENTINEL, CHB_S, ERR_ENTRY, LDS_BYTES, SYS
from .common import W16_BLOCK_BYTES, W16_D_BLOCK_BYTES, W_AUX, _address, _atomic_umax, _ballot_any, _bf16_pair
from .common import _bpermute, _decode_pair, _entry, _flag_peers, _if_words, _lanes_max, _lds_base, _lds_store, _lds_vec
from .common import _load, _load_if, _loop, _markstein, _maxnum_of_word, _maxnum_word, _mfma, _pack64, _pack_fp8x4
from .common import _pick, _report_timeout, _row_scale, _rsrc, _s_load, _spin, _store, _store_if, _tid_lane_wave, _umax
from .common import _uniform, _wave0_wait, _when, ar_ptab_words, delta_bytes_w16, delta_dwords_w16, fp8_lut, launcher
from .common import sorted_blocks, weight_bytes
from .entry import AG_CHUNK, AG_STREAM_WORDS, ag_stream_flag0
from .xfer import CH_MAX


def _f32(word):
    return fx.Uint32(word).bitcast(fx.Float32)


def _zeros():
    return Vec.filled(4, 0.0, fx.Float32)


_LUT_LDS = 16 * 8


def _lut_table(lut_lds, lane):
    d = fx.Uint32((lane & 15) * 8) * fx.Uint32(0x01010101)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    _lds_store(lut_lds + (lane & 15) * 8, [lo, hi])


def _lut_at(lut_lds, deltas, j):
    byte = (fx.Uint32(deltas) >> (8 * j)) & fx.Uint32(0xFF)
    pair = _lds_vec(lut_lds + fx.Int32(byte), 2)
    return pair[0], pair[1]


def _lds_barrier():
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


class _Block:
    def __init__(self, position, token, slot, expert):
        self.position, self.token, self.slot, self.expert = (position, token, slot, expert)


def _first(block, subs):
    return _Block(block.position[:subs], block.token[:subs], block.slot[:subs], block.expert)


def _xcd_shared(group, blk, M, BM, G, X):
    sb = (M + (BM - 1)) // BM
    t = sb * G
    lin = group + blk * G
    j = lin // X
    k = lin - j * X
    r = t - (t // X) * X
    v = k * (t // X) + (k < r).select(k, r) + j
    head = blk < sb
    return head.select(v // sb, group), head.select(v - (v // sb) * sb, blk)


def _xcd_routed(group, blk, M, BM, G, C, X, shared):
    sb = (M + (BM - 1)) // BM if shared else fx.Int32(0)
    S = C * G
    u = group + (blk - sb) * G
    j = u // X
    k = u - j * X
    v = ((j // S) * X + k) * S + (j - (j // S) * S)
    routed = blk >= sb
    return routed.select(v - (v // G) * G, group), routed.select(sb + v // G, blk)


def _routed_rows(blocks, M, BM, C, X, shared):
    sb = (M + (BM - 1)) // BM if shared else 0
    return sb + (blocks - sb + (X * C - 1)) // (X * C) * (X * C)


def _block_head(blk, block_m, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows):
    num_valid = _uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0]))
    expert = _uniform(fx.Int32(_load(_rsrc(_address(p_sorted_experts), rows // block_m * 4), blk * 4, 0, 1)[0]))
    sorted_rsrc = _rsrc(_address(p_sorted_ids), rows * 4)
    position = [blk * block_m + 16 * s + (lane & 15) for s in range(block_m // 16)]
    ids = [_load(sorted_rsrc, p * 4, 0, 1)[0] for p in position]
    token = [fx.Int32(i & fx.Uint32(0xFFFFFF)) for i in ids]
    slot = [fx.Int32((i >> 24) & fx.Uint32(0xFF)) for i in ids]
    count = fx.Int32(0)
    for t in token:
        head = fx.Int32(rocdl.readlane(fx.Int32.ir_type, t.ir_value(), fx.Int32(0).ir_value()))
        count = count + (head < M).select(fx.Int32(1), fx.Int32(0))
    live = (blk * block_m < num_valid).select(count, fx.Int32(0))
    return live, _Block(position, token, slot, expert)


def _with_few(live, block, blk, blocks, BM, M, E, lane, p_sorted_ids, p_sorted_experts, rows):
    """An expert's last block with at most 16 rows has no work of its own (live 0): the block before it takes them as
    one more 16-row slice (live BM / 16 + 1), on the weights it reads anyway. -> (live, took the next block, block)."""
    experts, ids = _rsrc(_address(p_sorted_experts), rows // BM * 4), _rsrc(_address(p_sorted_ids), rows * 4)
    position = (blk + 1) * BM + (lane & 15)
    got, row16 = [_load(ids, at * 4, 0, 1)[0] for at in (position, (blk + 1) * BM + 16)]
    before, after = [_load(experts, at * 4, 0, 1)[0] for at in (blk - 1, blk + 1)]  # no load waits for another
    before, after, row16 = [_uniform(fx.Int32(v)) for v in (before, after, row16)]
    routed = block.expert != E
    few = routed & (blk + 1 < blocks) & (after == block.expert) & ((row16 & 0xFFFFFF) >= M)
    alone = routed & (blk > 0) & (before == block.expert) & (live == 1)
    live = alone.select(fx.Int32(0), few.select(fx.Int32(BM // 16 + 1), live))
    token, slot = fx.Int32(got & fx.Uint32(0xFFFFFF)), fx.Int32((got >> 24) & fx.Uint32(0xFF))
    return live, few, _Block(block.position + [position], block.token + [token], block.slot + [slot], block.expert)


QSYNC_WORDS = 160
GROUP_WAVES = 8
PAIR_WAVES = 4
PREFETCH = 5
ACT_BYTES = 16
EU_WAVES = {16: 6, 32: 5, 64: 4}
AG_PUSHERS = 8
AG_PUSH_ROWS = 2


def gateup_name(BM, HEAD=None, MODE="ag_rs"):
    return f"a8w4_gateup_stream_h_{'ar' if MODE == 'ar' else 'rs'}_bm{BM}_sh" + "_ag" * (HEAD is not None) + "_q"


@functools.cache
def compile_gateup_s(spec, *, BM, HEAD=None, RXCD=0, AUX=0, MODE="ag_rs", SXCD=True, SH2=False):
    AR = MODE == "ar"
    assert MODE in ("ag_rs", "ar") and (HEAD is None or not AR), (MODE, HEAD)
    I, K, TOPK, E, NF, T = spec.I, spec.H, spec.COLS, spec.E, spec.NF, spec.T
    N, ROWB = 2 * I, spec.SROWB
    act_clamp, act_fn = ACTS[spec.ACT].clamp, ACTS[spec.ACT].act
    LIMIT, XCDS = spec.LIMIT, spec.XCDS
    NB = I // 16
    assert T in (0, 64) and K % 128 == 0 and BM in (16, 32, 64), (I, K, BM)
    KB = K // 64
    W_BYTES = weight_bytes(N, K)
    UP = I // 16
    SLOT = BM * 64
    wide = BM == 64
    W = GROUP_WAVES if wide and not T and not AR else PAIR_WAVES
    PAIRED = W == PAIR_WAVES and not AR
    ACT_STEPS = max(ACT_BYTES * PAIR_WAVES // BM, 2 if wide else 1)
    LUT_LDS = not wide
    assert ACT_STEPS > 1 and ACT_STEPS & (ACT_STEPS - 1) == 0 and KB % ACT_STEPS == 0, (K, ACT_STEPS)
    SYNC = ACT_STEPS
    LOADER = ACT_STEPS * SLOT // (64 * W)
    assert LOADER * 64 * W == ACT_STEPS * SLOT and LOADER in (4, 8, 16, 32, 64), (BM, LOADER)
    assert SYNC <= PREFETCH and SYNC % 2 == 0, SYNC
    RING = 2 * SYNC
    ACT_LDS = RING * SLOT
    assert not SH2 or (AR and BM == 16), (SH2, MODE, BM)
    # SH2: the shared expert's 16-row blocks paired (the even block's WG takes the next one too, the odd one's has no
    # work): one read of the shared weights for 32 rows, staged with the 32-row block's ring in the same LDS.
    STEPS2 = max(ACT_BYTES * PAIR_WAVES // 32, 1)
    GEO2 = (64 * 32, STEPS2, STEPS2, 2 * STEPS2, STEPS2 * 64 * 32 // (64 * PAIR_WAVES))
    assert not SH2 or GEO2[3] * GEO2[0] == ACT_LDS, (GEO2, ACT_LDS)
    KC, KD = K // 128, delta_dwords_w16(K)
    D_BYTES = delta_bytes_w16(N, K)
    UP16 = UP * KC * W16_BLOCK_BYTES
    UPD16 = UP * KD * W16_D_BLOCK_BYTES
    G = NB // W if PAIRED or AR else spec.NG
    assert BM // 16 <= W and NB == 8 * NF + T // 16 and G <= 16, (BM, NB, NF, T)
    assert not (PAIRED or AR) or NB % W == 0, (NB, W)
    if AR:
        PEERS, AROWB = spec.W - 1, spec.AROWB
        assert ACT_LDS >= BM * (W * 4 + 64), (ACT_LDS, BM)
    AG = spec.W if HEAD is not None else 0
    NP = 0
    if AG:
        assert K % AG_CHUNK == 0, K
        NP = min(AG_PUSHERS, 64 // AG)
        assert NP >= 1, NP
    PROWS = 0 if AR else -(-(NP + 1) // G)
    if AG:
        CH = K // 1024
        AG_FROM = HEAD
        assert 0 <= AG_FROM < CH, AG_FROM
        F0 = ag_stream_flag0(AG)
        assert CH * AG * NP <= AG_STREAM_WORDS
        FLAG_BYTES = (F0 + AG_STREAM_WORDS) * 4

    def ag_push(j, lane, wave, tid, m, rank, tab, want):
        M = m * AG
        RP = (m + (NP - 1)) // NP
        r0 = j * RP
        r1 = r0 + RP
        r1 = (r1 < m).select(r1, m)
        own = _rsrc(_entry(tab, AG, 0, rank), M * K)
        peers = [(rank + k) & (AG - 1) for k in range(1, AG)]
        peer_xq = [_rsrc(_entry(tab, AG, 0, p), M * K) for p in peers]
        peer_flags = [_rsrc(_entry(tab, AG, 1, p), FLAG_BYTES) for p in peers]
        n_it = (RP + (W * AG_PUSH_ROWS - 1)) // (W * AG_PUSH_ROWS)
        for c in range(AG_FROM, CH):
            def rows(i, c=c):
                got = []
                for b in range(AG_PUSH_ROWS):
                    r = r0 + (i * AG_PUSH_ROWS + b) * W + wave
                    ok = r < r1
                    at = (rank * m + r) * K + c * 1024 + lane * 16
                    got.append((_load_if(own, ok, at, 4), ok, at))
                for words, ok, at in got:
                    for px in peer_xq:
                        _store_if(px, words, ok, at, SYS)

            _loop(0, n_it, 1, rows)
            flag = (F0 + (c * AG + rank) * NP + j) * 4
            _flag_peers(peer_flags, lambda: [want], lambda p, flag=flag: (tid == 0).select(flag, fx.Int32(_DROP)))

    def pair_of(group):
        k = group >> 1
        return k, (k < NF if T else None)

    def q_sync(qargs, blk, group):
        k, paired = pair_of(group)
        if T:
            k = paired.select(k, fx.Int32(NF - 1))
        sync = _rsrc(_address(qargs[2]), qargs[5] * (NF * QSYNC_WORDS * 4))
        return sync, _load(sync, (blk * NF + k) * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]

    def peaks_lds(S, values, t, wave, act_lds):
        peaks = [_lanes_max(_maxnum_word(values[s]), (16, 32)) for s in range(S)]
        _lds_barrier()
        for s in range(S):
            _lds_store(act_lds + ((s * 16 + t) * W + wave) * 4, [peaks[s]])
        _lds_barrier()

    def wg_peak(act_lds, row, t):
        parts = _lds_vec(act_lds + (row * 16 + t) * (W * 4), W)
        peak = parts[0]
        for w in range(1, W):
            peak = _umax(peak, parts[w])
        return peak

    def q_word(vals, amax):
        scale = _row_scale(_maxnum_of_word(amax))
        fast = _markstein(scale)
        small = scale < fx.Float32(_SMALL_SCALE)

        def exact():
            return [_pack_fp8x4([small.select(x / scale, fast(x)) for x in vals])]

        return scale, _if_words(_ballot_any(small), exact, lambda: [_pack_fp8x4([fast(x) for x in vals])], 1)[0]

    def q_rows(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs):
        p_q, p_qs, p_qsync, p_qerr, qlimit, blocks, blk, p_cs = qargs
        t = lane & 15
        if PAIRED:
            sync, seen0 = qs
            count = fx.Uint32(_uniform(seen0))
            base = count & fx.Uint32(0xFFFFFFF0)
            half = fx.Int32((count >> 4) & fx.Uint32(1))
            k, paired = pair_of(group)
            at = (blk * NF + (paired.select(k, fx.Int32(NF - 1)) if T else k)) * QSYNC_WORDS

            def lead():
                return (group & 1) == 0

            rows_at = at + 32 + half * 64
        peaks_lds(S, values, t, wave, act_lds)
        amax = [wg_peak(act_lds, s, t) for s in range(S)]
        if PAIRED:
            local = amax

            def merge():
                peak = _pick(local, wave)
                row_at = _address(p_qsync) + fx.Int64((rows_at + wave * 16 + t) * 4)
                live = (lane < 16) & (_pick(block.token, wave) < M)
                _when(live, lambda: _atomic_umax(row_at, peak))
                rocdl.s_waitcnt(vmcnt=0)

            _when((wave < S) & paired if T else wave < S, merge)
            if S > 1:
                gpu.barrier()
            step = lead().select(fx.Int32(15), fx.Int32(1))
            arrive = (wave == 0) & (lane == 0)
            if T:
                arrive = arrive & paired
            _when(arrive, lambda: atomic_add_global_at(_address(p_qsync) + fx.Int64(at * 4), step))

            def pending():
                seen = fx.Uint32(_uniform(fx.Int32(_load(sync, at * 4, 0, 1, aux=SYS)[0])))
                if T:
                    return paired & ((seen - base) < fx.Uint32(16))
                return (seen - base) < fx.Uint32(16)

            err = _rsrc(_address(p_qerr), 4)
            _wave0_wait(pending, qlimit, err, p_qerr, lane, wave, ERR_ENTRY)
            if T:
                amax = [paired.select(fx.Uint32(_load_if(sync, paired, (rows_at + 16 * s + t) * 4, 1, aux=SYS)[0]),
                                      local[s]) for s in range(S)]
            else:
                amax = [_load(sync, (rows_at + 16 * s + t) * 4, 0, 1, aux=SYS)[0] for s in range(S)]
        q_rsrc = _rsrc(_address(p_q), blocks * (BM * ROWB))
        first = _uniform(fx.Int32(_load(_rsrc(_address(p_cs), (blocks + 1) * 4), blk * 4, 0, 1)[0]))
        for s in range(S):
            scale, word = q_word(values[s], amax[s])
            live = block.token[s] < M
            writer = (lead() & (wave == 0) if PAIRED else wave == 0) & (lane < 16) & live
            land_at = (first + 16 * s + t) * ROWB
            _store(q_rsrc, [word], live.select(land_at + channel, fx.Int32(_DROP)), SYS)
            s_at = land_at + I + 4 * ((group >> 1) if PAIRED else group)
            _store(q_rsrc, [scale.bitcast(fx.Uint32)], writer.select(s_at, fx.Int32(_DROP)), SYS)
        if PAIRED:
            _when(
                (lead() & paired if T else lead()) & (wave == 0),
                lambda: _store(sync, [fx.Uint32(0)], (at + 96 - half * 64 + lane) * 4, SYS),
            )
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        cnt_at = _address(p_qs) + fx.Int64((blk // CHB_S) * 4)
        _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(cnt_at, 1))

    def q_sync_ar(qargs, blk):
        sync = _rsrc(_address(qargs[2]), qargs[5] * (QSYNC_WORDS * 4))
        return sync, _load(sync, blk * (QSYNC_WORDS * 4), 0, 1, aux=SYS)[0]

    def q_rows_ar(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs):
        p_q, _, p_qsync, p_qerr, qlimit, _, blk, p_ptab, p_ppar, qpar = qargs
        sync, seen0 = qs
        t = lane & 15
        count = fx.Uint32(_uniform(seen0))
        base = count & fx.Uint32(0xFFFFFFF0)
        half = fx.Int32((count >> 4) & fx.Uint32(1))
        at = blk * QSYNC_WORDS
        rows_at = at + 32 + half * 64
        peaks_lds(S, values, t, wave, act_lds)

        def merge():
            peak = wg_peak(act_lds, wave, t)
            row_at = _address(p_qsync) + fx.Int64((rows_at + wave * 16 + t) * 4)
            live = (lane < 16) & (_pick(block.token, wave) < M)
            _when(live, lambda: _atomic_umax(row_at, peak))
            rocdl.s_waitcnt(vmcnt=0)

        _when(wave < S, merge)
        if S > 1:
            gpu.barrier()
        step = (group == 0).select(fx.Int32(17 - G), fx.Int32(1))
        _when((wave == 0) & (lane == 0), lambda: atomic_add_global_at(_address(p_qsync) + fx.Int64(at * 4), step))

        def pending():
            seen = fx.Uint32(_uniform(fx.Int32(_load(sync, at * 4, 0, 1, aux=SYS)[0])))
            return (seen - base) < fx.Uint32(16)

        err = _rsrc(_address(p_qerr), 4)
        _wave0_wait(pending, qlimit, err, p_qerr, lane, wave, ERR_ENTRY)
        amax = [_load(sync, (rows_at + 16 * s + t) * 4, 0, 1, aux=SYS)[0] for s in range(S)]
        span = M * (TOPK * AROWB)
        poff = fx.Int64(fx.Int32(_s_load(p_ppar, 0))) * fx.Int64(qpar)
        tab = [w for q in range(0, ar_ptab_words(PEERS + 1), 4) for w in _s_load(p_ptab, q, count=4)]
        lands = [_rsrc(_address(p_q) + poff, span)]
        lands += [_rsrc(_pack64(fx.Uint32(tab[2 * k]), fx.Uint32(tab[2 * k + 1])) + poff, span) for k in range(PEERS)]
        staged = []
        for s in range(S):
            scale, word = q_word(values[s], amax[s])
            token = block.token[s]
            live = token < M
            writer = (group == 0) & (wave == 0) & (lane < 16) & live
            s_at = writer.select((token * TOPK + block.slot[s]) * AROWB + I, fx.Int32(_DROP))
            for land in lands:
                _store(land, [scale.bitcast(fx.Uint32)] + [fx.Uint32(0)] * 3, s_at, SYS)
            staged.append(word)
        _when((group == 0) & (wave == 0), lambda: _store(sync, [fx.Uint32(0)], (at + 96 - half * 64 + lane) * 4, SYS))
        stage = act_lds + BM * (W * 4)
        for s in range(S):
            _lds_store(stage + (s * 16 + t) * 64 + (channel - group * 64), [staged[s]])
        _lds_barrier()
        r, piece = lane >> 2, lane & 3
        for s in range(S):
            def put(s=s):
                words = _lds_vec(stage + (s * 16 + r) * 64 + piece * 16, 4)
                token = _bpermute(r * 4, block.token[s])
                at = (token * TOPK + _bpermute(r * 4, block.slot[s])) * AROWB + group * 64 + piece * 16
                at = (token < M).select(at, fx.Int32(_DROP))
                for land in lands:
                    _store(land, [words[e] for e in range(4)], at, SYS)

            _when(wave == s % W, put)

    def body(S, lut_lds, act_lds, block, lane, wave, group, M, ptrs, shared=False, ag=None, qargs=None, geo=None):
        p_x, p_w, p_d, _, p_w_scale, p_x_scale = ptrs
        SLOT_, ACT_STEPS_, SYNC_, RING_, LOADER_ = geo or (SLOT, ACT_STEPS, SYNC, RING, LOADER)
        qs = q_sync(qargs, qargs[6], group) if PAIRED else q_sync_ar(qargs, qargs[6]) if AR else None
        expert = block.expert
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * W_BYTES, W_BYTES)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * D_BYTES, D_BYTES)
        if shared:
            w_rsrc = _rsrc(_address(p_w), N * K)
        x_rsrc = _rsrc(_address(p_x), M * K)
        rb = group * W + wave

        def load_w(u):
            kc, key = u // 2, u % 2
            w_off = (rb * KC + kc) * W16_BLOCK_BYTES + key * UP16
            w = _load(w_rsrc, lane * 16, w_off, 4, W_AUX)
            d = None
            if kc % 4 == 0:
                d_off = (rb * KD + kc // 4) * W16_D_BLOCK_BYTES + key * UPD16
                d = _load(d_rsrc, lane * 4, d_off, 1, W_AUX)[0]
            return w, d

        if shared:
            def load_w(kb):
                off = (rb * KB + kb) * 2048
                return [_load(w_rsrc, lane * 16, off + p * 1024, 4, AUX) for p in range(2)], None

        span_log2 = (ACT_STEPS_ * 64).bit_length() - 1
        chunk = min(LOADER_, 16)
        parts = []
        for q in range(max(LOADER_ // 16, 1)):
            idx = ((q * W + wave) * 64 + lane) * chunk
            ld_sub = idx >> (span_log2 + 4)
            ld_row = (idx >> span_log2) & 15
            off = idx & ((1 << span_log2) - 1)
            within = off & 63
            token = block.token[0]
            for s in range(1, S):
                token = (ld_sub == s).select(block.token[s], token)
            token = _bpermute(ld_row * 4, token)
            ld_voff = (ld_sub < S).select(token * K + off, fx.Int32(_DROP))
            ld_lds = (
                act_lds
                + (off >> 6) * SLOT_
                + ld_sub * 1024
                + ld_row * 64
                + (((within >> 4) ^ ((ld_row >> 1) & 3)) << 4)
                + (within & 15)
            )
            parts.append((ld_voff, ld_lds))

        def load_a(kb):
            aux = SYS if AG else 0
            return [_load(x_rsrc, v, kb * 64, chunk // 4, aux) for v, _ in parts]

        def write_a(kb, loads):
            for (_, address), words in zip(parts, loads):
                _lds_store(address + (kb % RING_) * SLOT_, words)

        row = lane & 15
        rd16 = [
            act_lds + (lane >> 5) * SLOT_ + row * 64 + (((((lane >> 4) & 1) * 2 + h) ^ ((row >> 1) & 3)) << 4)
            for h in range(2)
        ]

        def read_a(kb):
            base = rd16[kb % 2] + ((kb - kb % 2) % RING_) * SLOT_
            xs = [_lds_vec(base + s * 1024, 4) for s in range(S)]
            return [(_pack64(x[0], x[1]), _pack64(x[2], x[3])) for x in xs]

        P = min(PREFETCH, KB)
        PW = min(P, 2) if shared else P
        if AG:
            ag_flags, ag_want, ag_limit, ag_err, ag_rank = ag
            ag_live = (lane < AG * NP) & (lane // NP != ag_rank)

            def ag_flag(c):
                at = (F0 + c * (AG * NP) + lane) * 4
                return fx.Int32(_load_if(ag_flags, ag_live, at, 1, aux=SYS)[0])

            def ag_pending(seen):
                return _ballot_any(ag_live & (seen != ag_want))

            def ag_spin(c):
                late = _spin(lambda: ag_pending(ag_flag(c)), ag_limit)
                _report_timeout(late & (lane == 0), ag_err, ERR_ENTRY)

            ag_seen = {AG_FROM: ag_flag(AG_FROM)}
            plain_load_a = load_a

            def load_a(kb):
                if kb % 16 == 0 and kb // 16 >= AG_FROM:
                    c = kb // 16
                    _when(ag_pending(ag_seen.pop(c)), lambda: ag_spin(c))
                    if c + 1 < CH:
                        ag_seen[c + 1] = ag_flag(c + 1)
                return plain_load_a(kb)

            stages = [load_w(kb) for kb in range(PW)]
        acts = {kb: load_a(kb) for kb in range(0, min(2 * ACT_STEPS_, KB), ACT_STEPS_)}
        if not AG:
            stages = [load_w(kb) for kb in range(PW)]
        for kb in range(0, min(SYNC_, KB), ACT_STEPS_):
            write_a(kb, acts.pop(kb))
        _lds_barrier()
        acc = [[_zeros() for _ in range(S)] for _ in range(2)]
        deltas16, luts16 = [None, None], [None, None]

        def decode(kb, p):
            kc, h = kb // 2, kb % 2
            w, d = stages[2 * kc + p]
            if h == 0:
                if d is not None:
                    deltas16[p] = d
                if LUT_LDS:
                    luts16[p] = _lut_at(lut_lds, deltas16[p], kc % 4)
                else:
                    sel = fx.Uint32((kc % 4) * 0x01010101)
                    luts16[p] = fp8_lut(deltas16[p], sel)
            return _decode_pair(w[2 * h : 2 * h + 2], luts16[p])

        if shared:
            def decode(kb, p):
                w = stages[kb][0][p]
                return [_pack64(w[0], w[1]), _pack64(w[2], w[3])]

        AHEAD = S == 4
        ahead = None
        for kb in range(KB):
            if kb % ACT_STEPS_ == 0 and kb + 2 * ACT_STEPS_ < KB:
                acts[kb + 2 * ACT_STEPS_] = load_a(kb + 2 * ACT_STEPS_)
            if kb + PW < KB:
                stages.append(load_w(kb + PW))
            if AHEAD:
                ops = ahead if kb else [decode(kb, p) for p in range(2)]
                if kb + 1 < KB:
                    ahead = [decode(kb + 1, p) for p in range(2)]
            b = read_a(kb)
            if AHEAD:
                for s in range(S):
                    for p in range(2):
                        for c in range(2):
                            acc[p][s] = _mfma(ops[p][c], b[s][c], acc[p][s])
            else:
                for p in range(2):
                    row = decode(kb, p)
                    for s in range(S):
                        for c in range(2):
                            acc[p][s] = _mfma(row[c], b[s][c], acc[p][s])
            if kb % 2:
                stages[kb - 1] = stages[kb] = None
            if (kb + 1) % ACT_STEPS_ == 0 and kb + 1 < KB:
                write_a(kb + 1, acts.pop(kb + 1))
            if kb + 1 < KB and (kb + 1) % SYNC_ == 0:
                _lds_barrier()
            if AHEAD:
                for _ in range(4 * S):
                    rocdl.sched_group_barrier(0x008, 1, 0)
                    rocdl.sched_group_barrier(0x002, 3, 0)
            rocdl.sched_barrier(0)

        gates = [[acc[0][s][v] for v in range(4)] for s in range(S)]
        ups = [[acc[1][s][v] for v in range(4)] for s in range(S)]
        chan_off = (lane >> 4) * 4
        ws_base = _address(p_w_scale)
        if not shared:
            ws_base = ws_base + fx.Int64(expert) * (N * 4)
        ws_rsrc = _rsrc(ws_base, N * 4)
        xs_rsrc = _rsrc(_address(p_x_scale), M * 4)
        x_scale = [_f32(_load(xs_rsrc, t * 4, 0, 1)[0]) for t in block.token]
        channel = rb * 16 + chan_off
        gate_scale = [_f32(v) for v in _load(ws_rsrc, channel * 4, 0, 4)]
        up_scale = [_f32(v) for v in _load(ws_rsrc, (channel + I) * 4, 0, 4)]
        values = []
        for s in range(S):
            row = []
            for v in range(4):
                g = gates[s][v] * gate_scale[v] * x_scale[s]
                u = ups[s][v] * up_scale[v] * x_scale[s]
                g, u = act_clamp(g, u, LIMIT)
                row.append(fx.Float32(act_fn(g, u)))
            values.append(row)
        (q_rows_ar if AR else q_rows)(S, values, block, channel, lane, wave, group, M, act_lds, qargs, qs)

    AGP = fx.Pointer if AG else fx.Constexpr
    AGI = fx.Int32 if AG else fx.Constexpr
    DPP, DPI = (fx.Constexpr, fx.Constexpr) if AR else (fx.Pointer, fx.Int32)
    ARP, ARI = (fx.Pointer, fx.Int32) if AR else (fx.Constexpr, fx.Constexpr)

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=gateup_name(BM, HEAD, MODE))
    def a8w4_gateup_stream_h(p_x: fx.Pointer, p_w: fx.Pointer, p_d: fx.Pointer, p_out: fx.Pointer,
                             p_sorted_ids: fx.Pointer, p_sorted_experts: fx.Pointer, p_num_valid: fx.Pointer,
                             p_w_scale: fx.Pointer, p_x_scale: fx.Pointer, p_unused: fx.Pointer, M: fx.Int32,
                             rows: fx.Int32, p_sw: fx.Pointer, p_ss: fx.Pointer, p_tab: AGP = None, p_epoch: AGP = None,
                             p_err: AGP = None, m: AGI = None, rank: AGI = None, limit: AGI = None,
                             p_qs: fx.Pointer = None, p_qsync: fx.Pointer = None, p_qerr: fx.Pointer = None,
                             qlimit: fx.Int32 = None, p_qcs: DPP = None, p_desc: DPP = None, p_stab: DPP = None,
                             p_sepoch: DPP = None, srank: DPI = None, srows: DPI = None, p_ptab: ARP = None,
                             p_ppar: ARP = None, qpar: ARI = None):
        tid, lane, wave = _tid_lane_wave()
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        if const_expr(PROWS):
            pusher = group + blk * G
            _when(
                (blk < PROWS) & (pusher == NP),
                lambda: xfer.send_stream(spec, BM, W, G, p_desc, p_num_valid, p_qs, p_stab, p_sepoch, p_qerr, srank,
                                         srows, qlimit, p_qcs),
            )
        ag = None
        if const_expr(AG):
            tab = _rsrc(_address(p_tab), 2 * AG * 8)
            want = fx.Int32(_s_load(p_epoch, 0)) & _EPOCH_BITS
            _when((blk < PROWS) & (pusher < NP), lambda: ag_push(pusher, lane, wave, tid, m, rank, tab, want))
            failed = fx.Int32(_load(_rsrc(_address(p_err), 4), 0, 0, 1, aux=SYS)[0])
            ag = (
                _rsrc(_entry(tab, AG, 1, rank), FLAG_BYTES),
                want,
                (failed != fx.Int32(0)).select(fx.Int32(0), limit),
                p_err,
                rank,
            )
        if const_expr(PROWS):
            blk = blk - PROWS
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BM, G, RXCD, XCDS, True)
        if const_expr(SXCD):
            group, blk = _xcd_shared(group, blk, M, BM, G, XCDS)
        lut_bytes = _LUT_LDS if LUT_LDS else 0
        lds = _lds_base(lut_bytes + ACT_LDS)
        if const_expr(LUT_LDS):
            _lut_table(lds, lane)
        act_lds = lds + lut_bytes
        live, block = _block_head(blk, BM, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
        if const_expr(PROWS):
            live = (fx.Int32(gpu.block_id("y")) < PROWS).select(fx.Int32(0), live)
        ptrs = (p_x, p_w, p_d, p_out, p_w_scale, p_x_scale)
        qargs = (p_out, p_qs, p_qsync, p_qerr, qlimit, rows // BM, blk, p_qcs)
        if const_expr(AR):
            qargs = (*qargs[:7], p_ptab, p_ppar, qpar)
        ptrs_s = (p_x, p_sw, p_sw, p_out, p_ss, p_x_scale)
        routed = block.expert != E
        if const_expr(SH2):
            if (live == 1) & routed:
                body(1, lds, act_lds, block, lane, wave, group, M, ptrs, ag=ag, qargs=qargs)
            if (live == 1) & (block.expert == E) & ((blk & 1) == 0):
                _, nxt = _block_head(blk + 1, BM, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
                two = nxt.expert == E
                pair = _Block(block.position + nxt.position, block.token + [two.select(t, M) for t in nxt.token],
                              block.slot + nxt.slot, E)
                body(2, lds, act_lds, pair, lane, wave, group, M, ptrs_s, True, ag=ag, qargs=qargs, geo=GEO2)
        else:
            for subs in range_constexpr(1, BM // 16 + 1):
                if (live == subs) & routed:
                    body(subs, lds, act_lds, _first(block, subs), lane, wave, group, M, ptrs, ag=ag, qargs=qargs)
                if (live == subs) & (block.expert == E):
                    body(subs, lds, act_lds, _first(block, subs), lane, wave, group, M, ptrs_s, True, ag=ag,
                         qargs=qargs)

    def grid(a):
        blocks = sorted_blocks(a["M"], a["task_num"], TOPK, E)
        if RXCD:
            blocks = _routed_rows(blocks, a["M"], BM, RXCD, XCDS, True)
        return (G, blocks + PROWS if PROWS else blocks, 1)

    return launcher(
        a8w4_gateup_stream_h,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={"p_unused": lambda a: a["p_x_scale"], "rows": lambda a: a["task_num"] * BM},
        attrs={"rocdl.waves_per_eu": EU_WAVES[BM]},
    )


def down_name(BM, MODE="ag_rs", G0=0, NG=0):
    name = f"a8w4_down_stream_h_{'ar' if MODE == 'ar' else 'rs'}_bm{BM}_sh" + ("" if MODE == "ar" else "_g128")
    return name + (f"_c{G0}{NG}" if NG else "")


def down_groups(spec, DOWN_H):
    """The number of column groups (16 * R * W columns each) of compile_down_s's grid."""
    W, R, _ = DOWN_H
    return spec.HN // (16 * R * W)


def down_rows(BM, MODE="ag_rs", FEW=True):
    return BM + 16 * (FEW and BM == 64 and MODE == "ag_rs")  # _with_few


def lds_bytes(spec, BM, MODE="ag_rs", FEW=True):
    return _LUT_LDS + down_rows(BM, MODE, FEW) * (spec.AROWB if MODE == "ar" else spec.SROWB) + 16


@functools.cache
def compile_down_s(spec, *, BM, DOWN_H, RXCD=0, AUX=0, MODE="ag_rs", G0=0, NG=0, FEW=True):
    """NG > 0 (ag_rs): only the column groups [G0, G0 + NG) (the grid's x), so a launch per column range."""
    AR = MODE == "ar"
    assert MODE in ("ag_rs", "ar"), MODE
    W, R, LA = DOWN_H
    WORLD, N, K, NF, T, TOPK, E, XCDS = spec.W, spec.HN, spec.I, spec.NF, spec.T, spec.COLS, spec.E, spec.XCDS
    assert K % 64 == 0 and (T == 0 or WORLD % 2 == 0), (K, WORLD)
    assert N % (16 * R * W) == 0 and R % 2 == 0, (N, R, W)
    assert BM in (16, 32, 64), BM
    KB = K // 64
    PAIRS = R // 2
    UNITS = NF + (T > 0)
    KP = spec.AROWB if AR else spec.SROWB
    ROWS, LDS = down_rows(BM, MODE, FEW), lds_bytes(spec, BM, MODE, FEW)
    assert LDS <= LDS_BYTES, LDS
    G = N // (16 * R * W)
    assert NG == 0 or (not AR and 0 <= G0 and 0 < NG and G0 + NG <= G), (G0, NG, G)
    GL = NG or G
    NKC, KDW = spec.KBLK, delta_dwords_w16(WORLD * K)
    LAG = max(1, LA // 2)
    ar = {}

    def kc_of(q, j):
        return NF * q + j if j < NF else WORLD * NF + q // 2

    def ar_pieces(S, block, lane, wave, M):
        out = []
        for j in range(-(-(S * 16 * KP // 16) // (W * 64))):
            i = wave * 64 + lane + j * (W * 64)
            r = i // (KP // 16)
            at = (r & 15) * 4
            token = _pick([_bpermute(at, block.token[s]) for s in range(S)], r >> 4)
            slot = _pick([_bpermute(at, block.slot[s]) for s in range(S)], r >> 4)
            ok = (i < S * 16 * (KP // 16)) & (token < M)
            out.append(ok.select((token * TOPK + slot) * KP + (i - r * (KP // 16)) * 16, fx.Int32(-1)))
        return out

    def ar_fill(got, q, land, slot, pieces, act_lds, dummy, lane):
        def missing(vals):
            hit = None
            for off, v in zip(pieces, vals):
                for w in range(4):
                    h = (off >= 0) & (v[w] == fx.Uint32(AR_SENTINEL))
                    hit = h if hit is None else hit | h
            return hit

        def again():
            def poll():
                vals = [_load_if(land, off >= 0, q * slot + off, 4, aux=SYS) for off in pieces]
                for (i, ok, _), v in zip(got, vals):
                    _lds_store(ok.select(act_lds + i * 16, dummy), v)
                return _ballot_any(missing(vals))

            _report_timeout(_spin(poll, ar["limit"]) & (lane == 0), ar["err"], ERR_ENTRY)

        _when(_ballot_any(missing([v for _, _, v in got])), again)

    def io(p_land, p_sorted_weights, p_out, rows, slot):
        land = _rsrc(_address(p_land) + ar["off"], slot * WORLD) if AR else _rsrc(_address(p_land), slot * WORLD)
        return land, _rsrc(_address(p_sorted_weights), rows * 4), _rsrc(_address(p_out), rows * (N * 2))

    def acts(S, block, lane, wave, M, land, slot, first, valid, act_lds, dummy):
        pieces = S * 16 * KP // 16
        have = valid * (KP // 16)
        routed = ar_pieces(S, block, lane, wave, M) if AR else None

        def loads(q):
            got = []
            for j in range(-(-pieces // (W * 64))):
                i = wave * 64 + lane + j * (W * 64)
                if AR:
                    ok = routed[j] >= 0
                    got.append((i, ok, _load_if(land, ok, q * slot + routed[j], 4, aux=SYS)))
                    continue
                ok = i < have
                got.append((i, ok, _load_if(land, ok, q * slot + first * KP + i * 16, 4)))
            return got

        def enter(q, got):
            if q > 0:
                gpu.barrier()
            for i, ok, words in got:
                _lds_store(ok.select(act_lds + i * 16, dummy), words)
            if AR:
                ar_fill(got, q, land, slot, routed, act_lds, dummy, lane)
            _lds_barrier()
            return loads(q + 1) if q + 1 < WORLD else None

        return loads, enter

    def group_scale(act_lds, r16, s, j):
        return _lds_vec(act_lds + (s * 16 + r16) * KP + K + 4 * j, 1, fx.Float32)[0]

    def body(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w, p_d,
             p_out, p_sorted_weights, p_w_scale, slot):
        lag = LAG if 16 * S <= BM else min(LAG, 2)  # 16 rows more: LAG 4 would take more than 256 VGPRs
        expert = block.expert
        wb, db = weight_bytes(N, WORLD * K), delta_bytes_w16(N, WORLD * K)
        w_rsrc = _rsrc(_address(p_w) + fx.Int64(expert) * wb, wb)
        d_rsrc = _rsrc(_address(p_d) + fx.Int64(expert) * db, db)
        ws_rsrc = _rsrc(_address(p_w_scale) + fx.Int64(expert) * (N * 4), N * 4)
        land, sw_rsrc, out_rsrc = io(p_land, p_sorted_weights, p_out, rows, slot)
        rb0 = (group * W + wave) * R
        g, r16 = lane >> 4, lane & 15
        t_voff = [((2 * h + (g >> 1)) * 16 + r16) * 16 + (g & 1) * 8 for h in range(2)]
        t_doff = [((2 * h + (g >> 1)) * 16 + r16) * 4 for h in range(2)]

        order = [(q, u, j) for q in range(WORLD) for u in range(PAIRS) for j in range(UNITS)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, j = order[i]
                base = [((rb0 + 2 * u + b) * NKC + kc_of(q, j)) * W16_BLOCK_BYTES for b in range(2)]
                if j < NF:
                    pend[i] = [_load(w_rsrc, lane * 16, base[b], 4, W_AUX) for b in range(2)]
                else:
                    pend[i] = [_load(w_rsrc, t_voff[q % 2], base[b], 2, W_AUX) for b in range(2)]

        def take(i):
            issue(i + lag)
            return pend.pop(i)

        def load_d(q, u):
            kds = sorted({kc_of(q, j) // 4 for j in range(NF)})
            d = {kd: [_load(d_rsrc, lane * 4, ((rb0 + 2 * u + b) * KDW + kd) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                      for b in range(2)] for kd in kds}
            if T:
                kt = kc_of(q, NF) // 4
                d["t"] = [_load(d_rsrc, t_doff[q % 2], ((rb0 + 2 * u + b) * KDW + kt) * W16_D_BLOCK_BYTES, 1, W_AUX)[0]
                          for b in range(2)]
            return d

        act_loads, enter = acts(S, block, lane, wave, M, land, slot, first, valid, act_lds, dummy)
        act_row = act_lds + r16 * KP

        def read_act(s, j):
            at = act_row + s * (16 * KP) + 128 * j + (g * 32 if j < NF else g * 16)
            words = []
            for h in range(2 if j < NF else 1):
                y = _lds_vec(at + 16 * h, 4)
                words += [y[e] for e in range(4)]
            return [_pack64(words[2 * c], words[2 * c + 1]) for c in range(len(words) // 2)]

        def merge(u, b, s, pv, sv):
            av = acc[u][b][s]
            if av is None:
                acc[u][b][s] = Vec.from_elements([pv[e] * sv for e in range(4)], fx.Float32)
            else:
                acc[u][b][s] = Vec.from_elements([fx.Float32(fx.fma(pv[e], sv, av[e])) for e in range(4)], fx.Float32)

        nxt = act_loads(0)
        cf = None
        dl = [load_d(0, u) for u in range(PAIRS)]
        for i in range(lag):
            issue(i)
        acc = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            nxt = enter(q, nxt)
            deltas = dl
            if q + 1 < WORLD:
                dl = [load_d(q + 1, u) for u in range(PAIRS)]
            else:
                cf = [[_load(ws_rsrc, g * 16, (rb0 + 2 * u + b) * 64, 4) for b in range(2)] for u in range(PAIRS)]
            for u in range(PAIRS):
                chain = [[None] * S for _ in range(2)]
                for j in range(UNITS):
                    wk = take(i)
                    i += 1
                    kc = kc_of(q, j)
                    x = [read_act(s, j) for s in range(S)]
                    ops = []
                    for b in range(2):
                        lut = _lut_at(lut_lds, deltas[u][kc // 4][b] if j < NF else deltas[u]["t"][b], kc % 4)
                        ops.append([o for c in range(0, len(wk[b]), 2) for o in _decode_pair(wk[b][c : c + 2], lut)])
                    if AR:
                        for c in range(len(ops[0])):
                            for b in range(2):
                                for s in range(S):
                                    src = _zeros() if chain[b][s] is None else chain[b][s]
                                    chain[b][s] = _mfma(ops[b][c], x[s][c], src)
                        continue
                    part = [[None] * S for _ in range(2)]
                    for c in range(len(ops[0])):
                        for b in range(2):
                            for s in range(S):
                                part[b][s] = _mfma(ops[b][c], x[s][c], _zeros() if c == 0 else part[b][s])
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, part[b][s], group_scale(act_lds, r16, s, j))
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for b in range(2):
                        for s in range(S):
                            merge(u, b, s, chain[b][s], rs[s])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            for b in range(2):
                channel = (rb0 + 2 * u + b) * 16 + g * 4
                f = [_f32(cf[u][b][v]) for v in range(4)]
                for s in range(S):
                    values = [acc[u][b][s][v] * f[v] * sw[s] for v in range(4)]
                    offset = (block.position[s] * N + channel) * 2
                    offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                    _store(out_rsrc, [_bf16_pair(values[0], values[1]), _bf16_pair(values[2], values[3])], offset)

    def body_shared(S, lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land, p_w,
                    p_d, p_out, p_sorted_weights, p_w_scale, slot):
        w_rsrc = _rsrc(_address(p_w), WORLD * N * K)
        ws_rsrc = _rsrc(_address(p_w_scale), WORLD * N * 4)
        land, sw_rsrc, out_rsrc = io(p_land, p_sorted_weights, p_out, rows, slot)
        rb0 = (group * W + wave) * R
        pair0 = (group * W + wave) * PAIRS
        g, r16 = lane >> 4, lane & 15
        order = [(q, u, kb) for q in range(WORLD) for u in range(PAIRS) for kb in range(KB)]
        pend = {}

        def issue(i):
            if i < len(order):
                q, u, kb = order[i]
                off = q * (N * K) + ((pair0 + u) * KB + kb) * 2048
                pend[i] = [_load(w_rsrc, lane * 16, off + x * 1024, 4, AUX) for x in range(2)]

        def take(i):
            issue(i + LA)
            return pend.pop(i)

        def factors(q, u):
            return [_load(ws_rsrc, g * 32 + 16 * h, (q * N + (rb0 + 2 * u) * 16) * 4, 4) for h in range(2)]

        act_loads, enter = acts(S, block, lane, wave, M, land, slot, first, valid, act_lds, dummy)
        act_rd = act_lds + r16 * KP + g * 16

        def read_act(s, kb):
            x = _lds_vec(act_rd + s * (16 * KP) + kb * 64, 4)
            return _pack64(x[0], x[1]), _pack64(x[2], x[3])

        def merge(u, p, s, pv, mv):
            tv = tot[u][p][s]
            if tv is None:
                tot[u][p][s] = Vec.from_elements([pv[v] * mv[v] for v in range(4)], fx.Float32)
            else:
                tot[u][p][s] = Vec.from_elements(
                    [fx.Float32(fx.fma(pv[v], mv[v], tv[v])) for v in range(4)], fx.Float32
                )

        nxt = act_loads(0)
        for i in range(LA):
            issue(i)
        tot = [[[None] * S for _ in range(2)] for _ in range(PAIRS)]
        i = 0
        for q in range(WORLD):
            nxt = enter(q, nxt)
            fq = [factors(q, u) for u in range(PAIRS)]
            for u in range(PAIRS):
                ws = [[_f32(w) for w in h] for h in fq[u]]
                chain = [[None] * S for _ in range(2)]
                for j in range(UNITS):
                    part = chain if AR else [[None] * S for _ in range(2)]
                    for kb in ([2 * j, 2 * j + 1] if j < NF else [2 * NF]):
                        wk = take(i)
                        i += 1
                        b = [read_act(s, kb) for s in range(S)]
                        for p in range(2):
                            ops = [_pack64(wk[p][0], wk[p][1]), _pack64(wk[p][2], wk[p][3])]
                            for c in range(2):
                                for s in range(S):
                                    src = _zeros() if part[p][s] is None else part[p][s]
                                    part[p][s] = _mfma(ops[c], b[s][c], src)
                    if AR:
                        continue
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            sv = group_scale(act_lds, r16, s, j)
                            merge(u, p, s, part[p][s], [f[v] * sv for v in range(4)])
                if AR:
                    rs = [_lds_vec(act_lds + (s * 16 + r16) * KP + K, 1, fx.Float32)[0] for s in range(S)]
                    for p in range(2):
                        f = [ws[v // 2][2 * (v % 2) + p] for v in range(4)]
                        for s in range(S):
                            merge(u, p, s, chain[p][s], [f[v] * rs[s] for v in range(4)])
        sw = [_f32(_load(sw_rsrc, block.position[s] * 4, 0, 1)[0]) for s in range(S)]
        for u in range(PAIRS):
            channel = (rb0 + 2 * u) * 16 + g * 8
            for s in range(S):
                values = []
                for v in range(4):
                    for p in range(2):
                        values.append(tot[u][p][s][v] * sw[s])
                offset = (block.position[s] * N + channel) * 2
                offset = (block.token[s] < M).select(offset, fx.Int32(_DROP))
                _store(out_rsrc, [_bf16_pair(values[2 * v], values[2 * v + 1]) for v in range(4)], offset)

    def run(subs, *args, shared=False):
        lut_lds, act_lds, dummy, block, *rest = args
        (body_shared if shared else body)(subs, lut_lds, act_lds, dummy, _first(block, subs), *rest)

    @flyc.kernel(known_block_size=[64 * W, 1, 1], name=down_name(BM, MODE, G0, NG))
    def a8w4_down_stream_h(p_land: fx.Pointer, p_w: fx.Pointer, p_d: fx.Pointer, p_out: fx.Pointer,
                           p_sorted_ids: fx.Pointer, p_sorted_weights: fx.Pointer, p_sorted_experts: fx.Pointer,
                           p_num_valid: fx.Pointer, p_w_scale: fx.Pointer, M: fx.Int32, p_flags: fx.Pointer,
                           p_epoch: fx.Pointer, p_err: fx.Pointer, rank: fx.Int32, slot: fx.Int32, limit: fx.Int32,
                           p_cs: fx.Pointer, rows: fx.Int32, p_sw: fx.Pointer, p_ss: fx.Pointer):
        _, lane, wave = _tid_lane_wave()
        group = fx.Int32(gpu.block_id("x"))
        blk = fx.Int32(gpu.block_id("y"))
        if const_expr(RXCD):
            group, blk = _xcd_routed(group, blk, M, BM, GL, RXCD, XCDS, True)
        group, blk = _xcd_shared(group, blk, M, BM, GL, XCDS)
        if const_expr(G0):
            group = group + G0
        lut_lds = _lds_base(LDS)
        _lut_table(lut_lds, lane)
        act_lds = lut_lds + _LUT_LDS
        dummy = act_lds + ROWS * KP
        live, block = _block_head(blk, BM, M, lane, p_sorted_ids, p_sorted_experts, p_num_valid, rows)
        if const_expr(AR):
            err = _rsrc(_address(p_err), 4)
            ar["off"] = fx.Int64(fx.Int32(_s_load(p_epoch, 0))) * fx.Int64(slot * WORLD)
            failed = fx.Int32(_load(err, 0, 0, 1, aux=SYS)[0]) != 0
            ar["limit"], ar["err"] = failed.select(fx.Int32(0), limit), p_err
            first = valid = fx.Int32(0)
        else:
            blocks = (_uniform(fx.Int32(_load(_rsrc(_address(p_num_valid), 4), 0, 0, 1)[0])) + (BM - 1)) // BM
            last = blk
            cs = _rsrc(_address(p_cs), (rows // BM + 1) * 4)
            first = _uniform(fx.Int32(_load(cs, blk * 4, 0, 1)[0]))
            end = _uniform(fx.Int32(_load(cs, blk * 4 + 4, 0, 1)[0]))
            if const_expr(ROWS > BM):
                end2 = _uniform(fx.Int32(_load(cs, blk * 4 + 8, 0, 1)[0]))
                live, few, block = _with_few(live, block, blk, blocks, BM, M, E, lane, p_sorted_ids, p_sorted_experts,
                                             rows)
                last, end = few.select(blk + 1, blk), few.select(end2, end)
            valid = end - first
            flags = _rsrc(_address(p_flags), WORLD * CH_MAX * 4)
            want = fx.Int32(_uniform(_load(_rsrc(_address(p_epoch), 4), 0, 0, 1, aux=SYS)[0]))
            nxt_blk = last + 1
            chunk = (nxt_blk < blocks).select(nxt_blk, last) // CHB_S
            peer = (lane < WORLD) & (lane != rank)

            def pending():
                seen = fx.Int32(_load_if(flags, peer, (lane * CH_MAX + chunk) * 4, 1, aux=SYS)[0])
                return _ballot_any(peer & (((seen - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1)))

            err = _rsrc(_address(p_err), 4)
            _when(live > 0, lambda: _wave0_wait(pending, limit, err, p_err, lane, wave, ERR_ENTRY))
        args = (lut_lds, act_lds, dummy, block, lane, wave, group, M, rows, blk, first, valid, p_land)
        tail = (p_out, p_sorted_weights)
        routed = block.expert != E
        for subs in range_constexpr(BM // 16 + 1, ROWS // 16 + 1):  # first: its registers are free after it
            if live == subs:
                run(subs, *args, p_w, p_d, *tail, p_w_scale, slot)
        for subs in range_constexpr(1, BM // 16 + 1):
            if (live == subs) & routed:
                run(subs, *args, p_w, p_d, *tail, p_w_scale, slot)
            if (live == subs) & (block.expert == E):
                run(subs, *args, p_sw, p_sw, *tail, p_ss, slot, shared=True)

    def blocks(a):
        return sorted_blocks(a["M"], a["task_num"], TOPK, E)

    def grid(a):
        if RXCD:
            return (GL, _routed_rows(blocks(a), a["M"], BM, RXCD, XCDS, True), 1)
        return (GL, blocks(a), 1)

    return launcher(
        a8w4_down_stream_h,
        grid,
        (64 * W, 1, 1),
        extra=("task_num",),
        derived={"rows": lambda a: a["task_num"] * BM},
        packed_fp32=False,
    )
