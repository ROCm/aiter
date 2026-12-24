# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: C408, I001
# fmt: off

import functools
import operator

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import _to_ptr_global, atomic_add_global_at, atomic_or_global_at
from .common import _DROP, _EPOCH_BITS, _LOG2E, ACTS, CB_CHOICES, CHB, ERR_ENTRY, SYS, W16_BLOCK_BYTES
from .common import W16_D_BLOCK_BYTES, _address, _ballot_any, _bpermute, _decode_words, _div_240
from .common import _lds_base, _lds_put, _lds_store, _lds_vec, _lds_word, _load, _load_if, _loop, _mfma, _nibbles
from .common import _pack64, _pack_fp8x4, _perm, _recip, _rsrc, _spin, _store, _store_if, _tid_lane_wave, _uniform
from .common import _when, delta_bytes_w16, delta_dwords_w16, fp8_lut, launcher, weight_bytes
from .xfer import CH_MAX, ROWS, x_tag, xag_flag


G128_CLAMP = 2.0**126

BNC = 8
PB = 8192
A_LDS = 2 * PB
E_SET = 2048
E_LDS = 2 * E_SET
Q_SET = 64 * 8 * 4
Q_LDS = 2 * Q_SET
NW = 10
E_MAX = 512
T_LDS = (4 * E_MAX + 16) * 4
TICK_Q = 16
XCDS_MAX = 8
TICK_WORDS = TICK_Q * (XCDS_MAX + 1)
TK_END = (12, 9, 8, 7, 6)


def land_row_bytes(I):
    return I + 4 * -(-I // 128)


XCD_CH = 40
GATEUP_NAME = "a8w4_gateup_lm128_rs_g128"


def _pin(value):
    raw = _raw(value)
    out = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    return Vec(out) if isinstance(value, Vec) else type(value)(out)


def _own(address):
    """The address in scalar registers of its own: a kernel argument else stays part of the 16 registers loaded at once,
    and where one of them is spilled, all 16 come back for every use."""
    lo, hi = [fx.Uint32(_uniform(_pin(fx.Int32(v)))) for v in (address, address >> fx.Int64(32))]
    return fx.Int64(hi) * fx.Int64(1 << 32) + fx.Int64(lo)


def _own_all(*pointers):
    return [_own(_address(p)) for p in pointers]


def _bf16_rne_bits(value):
    bits = value.bitcast(fx.Uint32)
    rounded = bits + ((bits >> 16) & fx.Uint32(1)) + fx.Uint32(0x7FFF)
    return fx.isnan(value).select(fx.Uint32(0x7FC00000), rounded)


def _stage_end():
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)


def _prio(value):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(value)
    rocdl.sched_barrier(0)


def _carry(lb, ub, init, fn):
    loc = ir.Location.unknown()
    op = scf.ForOp(fx.Int32(lb).ir_value(), fx.Int32(ub).ir_value(), fx.Int32(1).ir_value(), list(init), loc=loc)
    with ir.InsertionPoint(op.body):
        out = fn(fx.Int32(op.induction_variable), list(op.inner_iter_args))
        scf.YieldOp(list(out), loc=loc)
    return list(op.results)


def _while(init, cond, fn):
    loc = ir.Location.unknown()
    types = [v.type for v in init]
    op = scf.WhileOp(types, list(init), loc=loc)
    op.regions[0].blocks.append(*types, arg_locs=[loc] * len(types))
    op.regions[1].blocks.append(*types, arg_locs=[loc] * len(types))
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        args = list(op.regions[0].blocks[0].arguments)
        scf.ConditionOp(_raw(cond(args)), args, loc=loc)
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(fn(list(op.regions[1].blocks[0].arguments))), loc=loc)
    return list(op.results)


def _if_vals(cond, then_fn, else_fn, types):
    loc = ir.Location.unknown()
    op = scf.IfOp(_raw(cond), list(types), has_else=True, loc=loc)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp(list(then_fn()), loc=loc)
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(else_fn()), loc=loc)
    return list(op.results)


def _u32s(vals):
    return [fx.Uint32(v).ir_value() for v in vals]


def _spread(counts, n):
    total = max(1, sum(counts))
    out, done = [], 0
    for cnt in counts:
        out.append(min(n - 1, (done * n) // total))
        done += cnt
    return out


def _decode16(raw4, delta, j):
    lut = fp8_lut(delta, fx.Uint32(j & 3) * fx.Uint32(0x01010101))
    return _decode_words(raw4[0:2], lut) + _decode_words(raw4[2:4], lut)


def _decode_half(nib, lut, h):
    r, left, right = nib
    lo, hi = lut
    sign, mag = fx.Uint32(0x80808080), fx.Uint32(0x07070707)
    return (left & sign) | _perm(hi, lo, r & mag) if h == 0 else (r & sign) | _perm(hi, lo, right & mag)


def _tickets(tk, at, q_len, q_item, xcds, cus, tid):
    """A launch's items taken one by one: a counter per XCD at tk (q_len(x) items, the t-th is q_item(x, t)), then
    what the other XCDs have left. at: two LDS words, (the counter's XCD, the item or -1). The last workgroup to finish
    clears the counters."""
    rsrc = _rsrc(tk, TICK_WORDS * 4)

    def add(x):
        return fx.Int32(atomic_add_global_at(tk + fx.Int64(x * (TICK_Q * 4)), 1))

    def steal(home):
        def step(v):
            q, it, i = fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2])
            x = (home + i) & (xcds - 1)
            n = q_len(x)
            seen = fx.Int32(_load(rsrc, x * (TICK_Q * 4), 0, 1, aux=SYS)[0])
            t = fx.Int32(_if_vals(seen < n, lambda: [_raw(add(x))], lambda: [_raw(n)], [T.i32])[0])
            ok = t < n
            return [_raw(ok.select(x, q)), _raw(ok.select(q_item(x, t), it)), _raw(i + 1)]

        init = [_raw(home), _raw(fx.Int32(-1)), _raw(fx.Int32(1))]
        out = _while(init, lambda v: (fx.Int32(v[1]) < 0) & (fx.Int32(v[2]) < xcds), step)
        return fx.Int32(out[0]), fx.Int32(out[1])

    def resolve(q, t):
        got = _if_vals(t < q_len(q), lambda: [_raw(q), _raw(q_item(q, t))], lambda: [_raw(v) for v in steal(q)],
                       [T.i32, T.i32])
        _lds_put(at, got[0])
        _lds_put(at + 4, got[1])

    def read():
        return _uniform(_lds_word(at)), _uniform(_lds_word(at + 4))

    def finish():
        def last():
            for x in range(xcds + 1):
                fx.atomic_xchg(_to_ptr_global(tk + fx.Int64(x * (TICK_Q * 4))), fx.Int32(0))

        def fn():
            n = fx.Int32(atomic_add_global_at(tk + fx.Int64(xcds * (TICK_Q * 4)), 1))
            _when(n == cus - 1, last)

        _when(tid == 0, fn)

    return add, resolve, read, finish


def _gateup_lm(spec):
    """The VALU work of a stage (W decode, epilogue) comes in units of 1-7 instructions, so 1-3 of them follow each
    MFMA. In the K loop of a one-block tile the second pack's stages write and read no x and issue no MFMA.
    -> (body, bytes of LDS).
    An expert's last block with at most 16 rows (few) is not a block of a tile: its one 16-row slice runs beside the
    expert's last tile, its MFMAs after the second pack's on the weights that tile holds anyway. A tile of its own
    would read and decode all of the weights once more for these rows."""
    N, K, E, WORLD, XCDS, CUS = 2 * spec.I, spec.H, spec.E, spec.W, spec.XCDS, spec.CUS
    SWIGLU_LIMIT, P, PF, WPF = spec.LIMIT, 2, 2, 2
    assert E <= E_MAX and CUS % XCDS == 0, (E, CUS)
    assert spec.ACT == "swiglu", spec.ACT
    assert E_MAX == 64 * 8
    assert XCDS <= XCDS_MAX and XCDS & (XCDS - 1) == 0, XCDS
    I = N // 2
    assert I % 64 == 0 and K % 512 == 0, (N, K)
    I16 = I // 16
    NT = -(-I16 // BNC)
    QOUT = spec.ROWB
    GBLK = 64 * QOUT
    NBLK = K // 128
    KD = delta_dwords_w16(K)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes_w16(N, K)
    RS = WPF
    S_ST = 4 * P + 1
    KB_CNT = -(-(S_ST + PF + 2) // P)
    HEAD = KB_CNT + 1
    tk_take, tk_resolve, tk_search, tk_tile, tk_ctx = [NBLK * P - b for b in TK_END]
    TAIL = max(2, RS)
    assert tk_take >= NBLK * P // 2, NBLK
    TAIL = max(TAIL, NBLK - tk_take // P)
    assert tk_ctx + 1 < (NBLK - 2) * P, NBLK
    HEAD += (NBLK - HEAD - TAIL) % RS
    MID = NBLK - HEAD - TAIL
    assert MID > 0 and MID % RS == 0 and PF + 1 <= TAIL * P
    S = NBLK * P
    NA = PF + 1
    NR = RS - 1
    NH = 16
    NDYN = 4
    KEYS = [(p, r, gu) for p in range(P) for r in range(4) for gu in range(2)]
    FEW_KEYS = [(P, 0, gu) for gu in range(2)]
    QP = A_LDS + E_LDS
    TM = QP + Q_LDS
    XR_AT = TM + T_LDS
    FEW_AT = XR_AT + WORLD * (E + 1) * 4
    act_clamp, act_fn = ACTS[spec.ACT].clamp, ACTS[spec.ACT].act
    XAG_AT = xag_flag(WORLD)

    def body(tid, lane, wave, L, lds, ptrs, M, xr):
        p_x, p_w, p_d, p_land, p_cnt, p_ids, p_se, p_nv, p_ws, p_xs, p_tk = ptrs
        grp, tid_ = wave >> 2, tid
        g4, r16 = lane >> 4, lane & 15
        nv = _uniform(fx.Int32(_load(_rsrc(p_nv, 4), 0, 0, 1)[0]))
        nblk = (nv + 63) // 64
        x_rsrc = _rsrc(p_x, M * K)
        xs_rsrc = _rsrc(p_xs, M * 4)
        ids_rsrc = _rsrc(p_ids, nblk * 256)
        se_rsrc = _rsrc(p_se, nblk * 4)
        zero = Vec.filled(4, 0.0, fx.Float32)
        a_row = tid >> 3
        a_w = lds + a_row * 128 + ((a_row ^ (tid & 7)) & 7) * 16
        a_r = [lds + r16 * 128 + ((r16 ^ (2 * g4 + h)) & 7) * 16 for h in range(2)]
        few_w = lds + FEW_AT + (tid >> 5) * 128 + (((tid >> 5) ^ ((tid & 31) >> 2)) & 7) * 16 + (tid & 3) * 4

        first_at, last_at, before_at = lds + TM, lds + TM + 4 * E_MAX, lds + TM + 8 * E_MAX
        wtot_at, dummy = lds + TM + 12 * E_MAX, lds + TM + 12 * E_MAX + 32
        few_at = lds + TM + 12 * E_MAX + 64
        _lds_put(first_at + tid * 4, 0)
        _lds_put(last_at + tid * 4, -1)
        gpu.barrier()

        def bounds(base):
            b = base + tid * 8
            v = [fx.Int32(_load(se_rsrc, (b + i) * 4, 0, 1)[0]) for i in range(-1, 9)]
            for i in range(8):
                e = v[i + 1]
                ok = b + i < nblk
                head = ok & ((b + i == 0) | (v[i] != e))
                tail = ok & ((b + i + 1 == nblk) | (v[i + 2] != e))
                _lds_put(head.select(first_at + e * 4, dummy), b + i)
                _lds_put(tail.select(last_at + e * 4, dummy), b + i)
                row16 = _load_if(ids_rsrc, tail, (b + i) * 256 + 64, 1)[0]
                _lds_put(tail.select(few_at + e * 4, dummy), fx.Int32(row16) & 0xFFFFFF)

        _loop(0, nblk, 512 * 8, bounds)
        gpu.barrier()
        first_, last_ = _lds_word(first_at + tid * 4), _lds_word(last_at + tid * 4)
        few_ = ((last_ > first_) & (_lds_word(few_at + tid * 4) >= M)).select(fx.Int32(1), fx.Int32(0))
        _lds_put(few_at + tid * 4, few_)
        _lds_put(last_at + tid * 4, last_ - few_)
        tiles = (last_ - few_ - first_ + P) // P
        incl = tiles
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put((lane == 63).select(wtot_at + wave * 4, dummy), incl)
        gpu.barrier()
        totals = [_lds_word(wtot_at + w * 4) for w in range(8)]
        before = incl - tiles
        for w in range(7):
            before = before + (wave > w).select(totals[w], fx.Int32(0))
        _lds_put(before_at + tid * 4, before)
        n_tiles = totals[0]
        for t_ in totals[1:]:
            n_tiles = n_tiles + t_
        n_tiles = _uniform(n_tiles)

        xcd = L % XCDS
        n_items = n_tiles * NT
        full = n_items // (XCDS * XCD_CH)

        def q_len(x):
            rest = n_items - full * (XCDS * XCD_CH) - x * XCD_CH
            return full * XCD_CH + (rest < 0).select(fx.Int32(0), (rest > XCD_CH).select(fx.Int32(XCD_CH), rest))

        def q_item(x, t):
            return ((t // XCD_CH) * XCDS + x) * XCD_CH + t % XCD_CH

        gpu.barrier()

        def tile_of(t, e, uni=lambda v: v):
            """The tile's first block, and its blocks (1 .. P) + 4 if few rows run beside it."""
            b0 = uni(_lds_word(first_at + e * 4) + P * (t - _lds_word(before_at + e * 4)))
            left = uni(_lds_word(last_at + e * 4)) - b0 + 1
            few = (left <= P).select(uni(_lds_word(few_at + e * 4)), fx.Int32(0))
            return b0, (left < P).select(left, fx.Int32(P)) + 4 * few

        def search_wave(t):
            def last(ok):
                m = rocdl.ballot(T.i64, _raw(ok))
                return fx.Int32(llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [m], [], [])) - 1

            ln = _pin(lane)
            e8 = _uniform(last(_lds_word(before_at + ln * 32) <= t) * 8)
            return _uniform(e8 + last((ln < 8) & (_lds_word(before_at + (e8 + (ln & 7)) * 4) <= t)))

        p_xrow, p_xneed, p_flags, p_epoch, p_err, rank, limit = xr
        xrow_rsrc = _rsrc(p_xrow, M * 4)
        need_rsrc = _rsrc(p_xneed, WORLD * E * 4)
        base = x_tag(_uniform(fx.Int32(_load(_rsrc(p_epoch, 4), 0, 0, 1, aux=SYS)[0])), 0)
        xr_need, xr_seen = lds + XR_AT, lds + XR_AT + WORLD * E * 4
        _loop(tid, WORLD * E, 512, lambda i: _lds_put(xr_need + ((i % E) * WORLD + i // E) * 4,
                                                      _load(need_rsrc, i * 4, 0, 1)[0]))
        _lds_put((tid < WORLD).select(xr_seen + tid * 4, dummy), -1)
        gpu.barrier()

        def x_wait(e):
            def wave0():
                live = (lane < WORLD) & (lane != rank)
                nv, sv = _lds_vec(xr_need + e * (4 * WORLD), WORLD, fx.Int32), _lds_vec(xr_seen, WORLD, fx.Int32)
                need, seen = nv[0], sv[0]
                for src in range(1, WORLD):
                    need, seen = (lane == src).select(nv[src], need), (lane == src).select(sv[src], seen)

                def spin():
                    err = _rsrc(p_err, 4)
                    failed = fx.Int32(_load(err, 0, 0, 1, aux=SYS)[0]) != 0
                    flags = _rsrc(p_flags, (XAG_AT + WORLD) * 4)

                    def poll():
                        got = fx.Int32(_load(flags, live.select(lane * 4, fx.Int32(_DROP)), XAG_AT * 4, 1, aux=SYS)[0])
                        return _ballot_any(live & (got - base < need)), [got - base]

                    late, (got,) = _spin(poll, failed.select(fx.Int32(0), limit), carry=1)
                    _lds_store(xr_seen, [fx.Int32(rocdl.readlane(T.i32, _raw(got), fx.Int32(src).ir_value()))
                                         for src in range(WORLD)])
                    _when(late & (lane == 0), lambda: atomic_or_global_at(p_err, ERR_ENTRY))

                _when(_ballot_any(live & (seen < need)), spin)

            _when(wave == 0, wave0)

        tk_add, resolve, ticket_read, finish = _tickets(p_tk, wtot_at, q_len, q_item, XCDS, CUS, tid)

        def sid_loads(b0, nb):
            t = _pin(tid)
            at = [b0 * 64 + 64 * p + (t >> 3) for p in range(P)] + [(b0 + (nb & 3)) * 64 + (t >> 5)]
            return [_load(ids_rsrc, i * 4, 0, 1)[0] for i in at]

        def a_live(nb, sids):
            out = []
            for p in range(P + 1):
                token = fx.Int32(sids[p]) & 0xFFFFFF
                ok = token < M
                out.append((token, ok & (nb >= 4) if p == P else ok & (fx.Int32(p) < (nb & 3)) if p > 0 else ok))
            return out

        def row_loads(nb, sids):
            return [_load_if(xrow_rsrc, ok, token * 4, 1)[0] for token, ok in a_live(nb, sids)]

        def a_offs(nb, sids, rows=None):
            live = a_live(nb, sids)
            rows = [token for token, _ in live] if rows is None else [fx.Int32(r) for r in rows]
            t = _pin(tid)
            cols = [(t & 7) * 16] * P + [(t & 31) * 4]
            return [ok.select(r * K + col, fx.Int32(_DROP)) for (_, ok), r, col in zip(live, rows, cols)]

        def context(nt, b0, nb, e):
            cb = nt * BNC + wave
            okc = cb < I16
            return dict(
                nb=nb,
                few=nb >= 4,
                okc=okc,
                w=_rsrc(p_w + fx.Int64(e) * W_BYTES, W_BYTES),
                d=_rsrc(p_d + fx.Int64(e) * D_BYTES, D_BYTES),
                wvo=okc.select(lane * 16, fx.Int32(_DROP)),
                dvo=okc.select(lane * 4, fx.Int32(_DROP)),
                wg=cb * (NBLK * W16_BLOCK_BYTES),
                wu=(cb + I16) * (NBLK * W16_BLOCK_BYTES),
                dg=cb * (KD * W16_D_BLOCK_BYTES),
                du=(cb + I16) * (KD * W16_D_BLOCK_BYTES),
                ws=_rsrc(p_ws + fx.Int64(e) * (N * 4), N * 4),
            )

        def out_of(nt, b0, nb):
            nb, few = nb & 3, nb >> 2
            ln = _pin(lane)
            r16, g4 = ln & 15, ln >> 4
            cb = nt * BNC + wave
            okc = cb < I16
            rs = _rsrc(p_land + fx.Int64(b0) * GBLK, (P + 1) * GBLK)
            qvo, svo = [], []
            for p in range(P + 1):
                live, at = (fx.Int32(p) < nb, p * GBLK) if p < P else (few > 0, nb * GBLK)
                qvo.append((live & okc).select(at + r16 * I + 16 * cb + 4 * g4, fx.Int32(_DROP)))
                sok = live & (wave == 0) & (g4 == 0)
                svo.append(sok.select(at + 64 * I + nt * 256 + r16 * 8, fx.Int32(_DROP)))
            return dict(rs=rs, qvo=qvo, svo=svo, b0=b0, nb=nb + few)

        def load_w(cx, j):
            g = _load(cx["w"], cx["wvo"], cx["wg"] + j * W16_BLOCK_BYTES, 4)
            u = _load(cx["w"], cx["wvo"], cx["wu"] + j * W16_BLOCK_BYTES, 4)
            dg = _load(cx["d"], cx["dvo"], cx["dg"] + (j >> 2) * W16_D_BLOCK_BYTES, 1)[0]
            du = _load(cx["d"], cx["dvo"], cx["du"] + (j >> 2) * W16_D_BLOCK_BYTES, 1)[0]
            return g + u + [dg, du]

        def decode(raw, gu, j):
            w4, d = (raw[0:4], raw[8]) if gu == 0 else (raw[4:8], raw[9])
            return _decode16(w4, d, j)

        def decode_units(raw, gu, j, out):
            w4, d = (raw[0:4], raw[8]) if gu == 0 else (raw[4:8], raw[9])
            lut, nib = {}, {}

            def table():
                lut["t"] = fp8_lut(d, fx.Uint32(j & 3) * fx.Uint32(0x01010101))

            def nibbles(c):
                def fn():
                    nib[c // 2] = _nibbles(w4[c : c + 2])
                return fn

            def half(c, h):
                def fn():
                    out[2 * c + h] = _decode_half(nib[c // 2][c % 2], lut["t"], h)
                return fn

            units = [(table, 4)]
            for c in range(4):
                units += [(nibbles(c), 2)] * (c % 2 == 0) + [(half(c, h), 3) for h in range(2)]
            return units

        def ep_tab(old, p):
            tab, ln = old[1], _pin(lane)
            r16, g4 = ln & 15, ln >> 4
            return (_lds_vec(tab + (64 * p + 4 * r16) * 4, 4, fx.Float32),
                    _lds_vec(tab + 1024 + (16 * wave + 4 * g4) * 4, 4, fx.Float32),
                    _lds_vec(tab + 1536 + (16 * wave + 4 * g4) * 4, 4, fx.Float32))

        def ep1_units(old, p, r, tv, d):
            acc = old[0]
            xsv, sg, su = tv
            g, u = acc[(p, r, 0)], acc[(p, r, 1)]
            pre, ex, vals, xb = {}, {}, [None] * 4, [None] * 4

            def clamp(v):
                def fn():
                    xs = xsv[r]
                    pre[v] = act_clamp(g[v] * sg[v] * xs, u[v] * su[v] * xs, SWIGLU_LIMIT)
                return fn

            def expo(v):
                def fn():
                    ex[v] = rocdl.exp2(T.f32, _raw(pre[v][0] * (-_LOG2E)))
                return fn

            def silu(v):
                def fn():
                    gate, up = pre.pop(v)
                    vals[v] = (gate * rocdl.rcp(T.f32, 1.0 + ex.pop(v))) * up
                return fn

            def bf16(v):
                def fn():
                    xb[v] = (_bf16_rne_bits(vals[v]) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32)
                return fn

            def peak():
                m = abs(xb[0])
                for x in xb[1:]:
                    m = fx.maxnumf(m, abs(x))
                d["xb"], d["m"] = list(xb), m

            units = [u_ for v in range(4) for u_ in ((clamp(v), 6), (expo(v), 5), (silu(v), 7))]
            return units + [(bf16(v), 5) for v in range(4)] + [(peak, 4)]

        def bf16_max(vals):
            xb = [(_bf16_rne_bits(x) & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32) for x in vals]
            m = abs(xb[0])
            for x in xb[1:]:
                m = fx.maxnumf(m, abs(x))
            return xb, m

        def ep_x(p, r, m):
            for sh in (16, 32):
                m = fx.maxnumf(m, _bpermute(((lane ^ sh) & 63) * 4, m.bitcast(fx.Int32)).bitcast(fx.Float32))
            _lds_store(lds + QP + (p % 2) * Q_SET + ((16 * r + r16) * 8 + wave) * 4, [m.bitcast(fx.Uint32)])

        def ep_rd(p, r):
            at = lds + QP + (p % 2) * Q_SET + (16 * r + r16) * 32
            return [_lds_vec(at + 16 * h, 4, fx.Float32) for h in range(2)]

        def ep2_units(old, p, r, xb, vecs):
            o = old[2]
            d = {}

            def peak():
                part = [vec[i] for vec in vecs for i in range(4)]
                a = part[0]
                for v in part[1:]:
                    a = fx.maxnumf(a, v)
                d["a"] = a

            def scale():
                s_ = _div_240(d.pop("a"))
                d["s"] = (s_ == 0.0).select(fx.Float32(1.0), s_)

            def recip():
                d["y"] = fx.minnumf(_recip(d["s"]), fx.Float32(G128_CLAMP))

            def quant():
                d["q"] = _pack_fp8x4([v * d["y"] for v in xb])

            def put():
                _store(o["rs"], [d.pop("q")], o["qvo"][p], soffset=16 * r * I)
                _store(o["rs"], [d["s"].bitcast(fx.Uint32)], o["svo"][p], soffset=(32 * (r % 2) + r // 2) * 4)

            return [(peak, 6), (scale, 7), (recip, 5), (quant, 7), (put, 4)]

        def load_a(aoff, kb, p):
            return _load(x_rsrc, aoff[p], kb * 128, 4)

        def few_x(cx, aoff, kb, store=None):
            """The few rows' x of K block kb, a dword a thread. No load without such rows: even dropped ones, in every K
            block, cost 1% of the kernel."""
            def go():
                if store:
                    store()
                return _u32s(_load(x_rsrc, aoff[P], kb * 128, 1))

            return fx.Uint32(_if_vals(cx["few"], go, lambda: _u32s([0]), [T.i32])[0])

        def read_a(slot):
            return [[w for h in range(2) for w in _lds_vec(a_r[h] + slot * PB + r * 2048, 4)] for r in range(4)]

        def swiglu_vals(old, p):
            acc = old[0]
            xsv, sg, su = ep_tab(old, p)
            out = []
            for r in range(4):
                g, u = acc[(p, r, 0)], acc[(p, r, 1)]
                xs = xsv[r]
                vals = []
                for v in range(4):
                    gg, uu = act_clamp(g[v] * sg[v] * xs, u[v] * su[v] * xs, SWIGLU_LIMIT)
                    vals.append(act_fn(gg, uu))
                out.append(vals)
            return out

        def q_phase1(old, p):
            vals = swiglu_vals(old, p)
            out = []
            for r in range(4):
                xb, m = bf16_max(vals[r])
                ep_x(p, r, m)
                out.append(xb)
            return out

        def q_phase2(old, p, xb):
            for r in range(4):
                for fn, _ in ep2_units(old, p, r, xb[r], ep_rd(p, r)):
                    fn()

        def count(o):
            cnt = p_cnt
            _when(tid < o["nb"], lambda: atomic_add_global_at(cnt + fx.Int64(((o["b0"] + tid) // CHB) * 4), 1))

        def etab_load(b0, nb, nt, e_ws):
            tid = _pin(tid_)
            c = tid - 256
            ch = (c & 127) + nt * 128
            ok = (tid >= 256) & (ch < I)
            at = b0 * 64 + tid - (tid >= 64 * P).select((P - (nb & 3)) * 64, fx.Int32(0))
            sid = _load(ids_rsrc, (tid < 64 * P + 16).select(at * 4, fx.Int32(_DROP)), 0, 1)[0]
            cs = _load(e_ws, ok.select((ch + (c >> 7) * I) * 4, fx.Int32(_DROP)), 0, 1)[0]
            return sid, cs

        def etab_addr(tab):
            tid = _pin(tid_)
            rw = tid & 255
            xs_at = tab + ((rw & ~63) + 4 * (rw & 15) + ((rw >> 4) & 3)) * 4
            return (tid < 256).select(xs_at, tab + 1024 + (tid - 256) * 4)

        def compute(st, p, first, units, act):
            if act is not None:
                for fn, _ in units:
                    fn()
                return
            hg, hu = st["held"]
            aw = st["aw"]
            order = [(c, r, gu) for c in range(4) for r in range(4) for gu in range(2)]
            slot = _spread([n for _, n in units], len(order))
            cnts = [0] * len(order)
            new = {}
            for i, (c, r, gu) in enumerate(order):
                if gu == 0:
                    xop = _pack64(aw[r][2 * c], aw[r][2 * c + 1])
                h = hg if gu == 0 else hu
                k = (p, r, gu)
                src = zero if (first and c == 0) else new.get(k, st["acc"].get(k, zero))
                new[k] = _mfma(_pack64(h[2 * c], h[2 * c + 1]), xop, src)
                for u, (fn, n) in enumerate(units):
                    if slot[u] == i:
                        fn()
                        cnts[i] += n
            for n in cnts:
                rocdl.sched_group_barrier(0x008, 1, 0)
                if n:
                    rocdl.sched_group_barrier(0x402, n, 0)
            st["acc"].update(new)

        def few_mfmas(st, cx, slot, first):
            had = [zero if first else st["acc"][k] for k in FEW_KEYS]

            def go():
                aw = [w for h in range(2) for w in _lds_vec(a_r[h] + FEW_AT + slot * 2048, 4)]
                rocdl.sched_barrier(0)
                acc = list(had)
                for c in range(4):
                    for gu, h in enumerate(st["held"]):
                        acc[gu] = _mfma(_pack64(h[2 * c], h[2 * c + 1]), _pack64(aw[2 * c], aw[2 * c + 1]), acc[gu])
                return [_raw(a) for a in acc]

            out = _if_vals(cx["okc"] & cx["few"], go, lambda: [_raw(a) for a in had], [T.f32x4] * 2)
            st["acc"].update({k: Vec(v) for k, v in zip(FEW_KEYS, out)})

        def few_out(old):
            d = {}
            for fn, _ in ep1_units(old, P, 0, ep_tab(old, P), d):
                fn()
            ep_x(P, 0, d["m"])
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            for fn, _ in ep2_units(old, P, 0, d["xb"], ep_rd(P, 0)):
                fn()

        def stage(st, kb, p, cx, aoff, nxt, kn, old=None, tail=None, act=None, odd=None):
            first = isinstance(kb, int) and kb == 0
            odd = kb % 2 if odd is None else odd
            s_g = kb * P + p if isinstance(kb, int) else None
            last = tail == TAIL - 1 and p == P - 1
            half = act == "half"
            _prio(0)
            if not last:
                words_a = st["a_q"].pop(0)
                if not (half and p == 0):
                    _lds_store(a_w + ((p + 1) % 2) * PB, words_a)
            st["aw"] = None if half and p == 1 else read_a(p % 2)
            if tail is not None and (NBLK - TAIL + tail) * P + p + PF + 1 >= S:
                t = (NBLK - TAIL + tail) * P + p + PF + 1 - S
                st["a_q"].append(load_a(nxt["aoff"], t // P, t % P))
            else:
                st["a_q"].append(load_a(aoff, kb + (p + PF + 1) // P, (p + PF + 1) % P))
            if p == 0:
                word = st["few_q"].pop(0)
                put = lambda: _lds_store(few_w + odd * 2048, [word])
                if tail is not None and tail >= TAIL - 2:
                    _when(cx["few"], put)
                    st["few_q"].append(few_x(nxt["cx"], nxt["aoff"], 2 - TAIL + tail))
                else:
                    st["few_q"].append(few_x(cx, aoff, kb + 2, put))
            rocdl.sched_barrier(0)
            if p == 0:
                if tail is not None and NBLK - TAIL + tail + RS >= NBLK:
                    st["raw"].append(load_w(nxt["cx"], NBLK - TAIL + tail + RS - NBLK))
                else:
                    st["raw"].append(load_w(cx, kb + RS))
            if s_g == tk_take:
                kn["t"] = _if_vals(tid == 0, lambda: [_raw(tk_add(kn["q"]))], lambda: [_raw(fx.Int32(0))], [T.i32])[0]
            elif s_g == tk_resolve:
                t_k = fx.Int32(kn.pop("t"))
                _when(tid == 0, lambda: resolve(kn["q"], t_k))
            elif s_g == tk_search:
                q2, it2 = ticket_read()
                live = it2 >= 0
                nxt["q"], nxt["valid"] = q2, live.select(fx.Int32(1), fx.Int32(0))
                nxt["item"] = live.select(it2, kn["item"])
                t_n = nxt["item"] // NT
                e_n = search_wave(t_n)
                x_wait(e_n)
                nxt["b0"], nxt["nb"] = tile_of(t_n, e_n, _uniform)
                nxt["nt"] = nxt["item"] - t_n * NT
            elif s_g == tk_tile:
                nxt["e"] = _load(se_rsrc, nxt["b0"] * 4, 0, 1)[0]
                nxt["sids"] = sid_loads(nxt["b0"], nxt["nb"])
            elif s_g == tk_ctx:
                nxt["e"] = _uniform(fx.Int32(nxt["e"]))
                nxt["rows"] = row_loads(nxt["nb"], nxt["sids"])
                nxt["cx"] = context(nxt["nt"], nxt["b0"], nxt["nb"], nxt["e"])
            elif s_g == tk_ctx + 1:
                nxt["aoff"] = a_offs(nxt["nb"], nxt["sids"], nxt.pop("rows"))
            if tail == TAIL - 2 and p == 0:
                st["e1"] = etab_load(st["b0"], cx["nb"], st["nt"], cx["ws"])
            if tail == TAIL - 1 and p == 0:
                sid, cs = st.pop("e1")
                t = _pin(tid)
                xs = _load(xs_rsrc, (t < 64 * P + 16).select((fx.Int32(sid) & 0xFFFFFF) * 4, fx.Int32(_DROP)), 0, 1)[0]
                st["e2"] = (t < 256).select(fx.Int32(xs), fx.Int32(cs))
            if tail == TAIL - 1 and p == 1:
                _lds_store(etab_addr(st["tab"]), [st.pop("e2")])
            if old is not None:
                ep = st.setdefault("ep", {})
                if 1 <= s_g <= 4 * P:
                    ep_x((s_g - 1) % P, (s_g - 1) // P, ep[s_g - 1].pop("m"))
                if 2 <= s_g <= 4 * P + 1:
                    ep[s_g - 2]["part"] = ep_rd((s_g - 2) % P, (s_g - 2) // P)
                if s_g < 4 * P:
                    st["tv"] = ep_tab(old, p)
            if old is not None and kb == KB_CNT and p == 0:
                count(old[2])
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _prio(3)
            units = []
            if old is not None and 2 <= s_g <= 4 * P + 1:
                e2 = st["ep"].pop(s_g - 2)
                units += ep2_units(old, (s_g - 2) % P, (s_g - 2) // P, e2["xb"], e2["part"])
            if old is not None and s_g < 4 * P:
                units += ep1_units(old, p, kb, st.pop("tv"), st["ep"].setdefault(s_g, {}))
            words = [None] * 8
            dec = act is None or half
            if dec:
                units += decode_units(st["raw"][0], p, kb + 1, words)
            compute(st, p, first, units, None if act is None or (half and p == 0) else 0)
            pin = _pin if dec else (lambda w: w)
            st.setdefault("held_n", [None] * P)[p] = [pin(w) for w in (words if dec else st["held"][p])]
            if old is not None and s_g < 4 * P:
                e1 = st["ep"][s_g]
                e1["m"], e1["xb"] = _pin(e1["m"]), [_pin(x) for x in e1["xb"]]
            if p == 1 and dec:  # after the pins, else the VALU work above sinks below this branch, behind all MFMAs
                few_mfmas(st, cx, odd, first)
            if p == P - 1:
                st["raw"].pop(0)
                st["held"] = tuple(st.pop("held_n"))
            _prio(0)
            _stage_end()

        def pack_loop(st):
            out = [_raw(st["acc"][k]) for k in KEYS + FEW_KEYS] + _u32s(st["few_q"])
            out += _u32s([w for raw in st["raw"] for w in raw])
            out += _u32s([w for a in st["a_q"] for w in a])
            out += _u32s([w for h in st["held"] for w in h])
            return out

        def unpack_loop(st, vals):
            n = len(KEYS + FEW_KEYS)
            st["acc"] = {k: Vec(v) for k, v in zip(KEYS + FEW_KEYS, vals[:n])}
            st["few_q"], w = [fx.Uint32(v) for v in vals[n : n + 2]], [fx.Uint32(v) for v in vals[n + 2 :]]
            st["raw"] = [w[NW * q : NW * q + NW] for q in range(NR)]
            i = NW * NR
            st["a_q"] = [w[i + 4 * q : i + 4 * q + 4] for q in range(PF)]
            i += 4 * PF
            st["held"] = (w[i : i + 8], w[i + 8 : i + 16])

        def item(k, vals):
            nt, b0, nb, e = [_uniform(fx.Int32(v)) for v in vals[:4]]
            aoff = [fx.Int32(v) for v in vals[4 : 5 + P]]
            i = 7 + P
            w = [fx.Uint32(v) for v in vals[i : i + 4 * NA + NW * NR + NH]]
            st = dict(
                acc={},
                few_q=[fx.Uint32(v) for v in vals[5 + P : i]],
                a_q=[w[4 * q : 4 * q + 4] for q in range(NA)],
                raw=[w[4 * NA + NW * q : 4 * NA + NW * q + NW] for q in range(NR)],
                b0=b0,
                nt=nt,
                tab=lds + A_LDS + (k & 1) * E_SET,
            )
            j = 4 * NA + NW * NR
            st["held"] = (w[j : j + 8], w[j + 8 : j + 16])
            i += 4 * NA + NW * NR + NH
            old = unpack_old(vals[i : len(vals) - NDYN], lds + A_LDS + ((k & 1) ^ 1) * E_SET)
            cx = context(nt, b0, nb, e)
            _lds_store(a_w, st["a_q"].pop(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _when(grp == 1, _stage_end)
            kn = dict(item=_uniform(fx.Int32(vals[-NDYN])), q=_uniform(fx.Int32(vals[1 - NDYN])))
            nxt = {}
            for kb in range(HEAD):
                for p in range(P):
                    stage(st, kb, p, cx, aoff, nxt, kn, old)

            def mid_loop(act):
                def mid(it, lv):
                    st2 = dict(b0=b0)
                    unpack_loop(st2, lv)
                    kb0 = HEAD + it * RS
                    for jj in range(RS):
                        for p in range(P):
                            stage(st2, kb0 + jj, p, cx, aoff, nxt, kn, act=act, odd=(HEAD + jj) % 2)
                    return pack_loop(st2)

                return _carry(0, MID // RS, pack_loop(st), mid)

            types = [v.type for v in pack_loop(st)]

            def mfma_loop():
                return _if_vals((nb & 3) > 1, lambda: mid_loop(None), lambda: mid_loop("half"), types)

            unpack_loop(st, _if_vals(cx["okc"], mfma_loop, lambda: mid_loop(0), types))
            for t in range(TAIL):
                for p in range(P):
                    stage(st, NBLK - TAIL + t, p, cx, aoff, nxt, kn, tail=t)
            _when(grp == 0, _stage_end)
            assert len(st["a_q"]) == NA and len(st["raw"]) == NR and not st.get("ep")
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _when(cx["few"], lambda: few_out((st["acc"], st["tab"], out_of(nt, b0, nb))))
            out = [_raw(fx.Int32(nxt[kk])) for kk in ("nt", "b0", "nb", "e")]
            out += [_raw(fx.Int32(v)) for v in nxt["aoff"]]
            out += _u32s(st["few_q"])
            out += _u32s([w for a in st["a_q"] for w in a])
            out += _u32s([w for raw in st["raw"] for w in raw])
            out += _u32s([w for h in st["held"] for w in h])
            out += pack_old(st["acc"], (nt, b0, nb))
            out += [_raw(fx.Int32(v)) for v in (nxt["item"], nxt["q"], k + 1, nxt["valid"])]
            return out

        def pack_old(acc, ctx3):
            return [_raw(acc.get(k, zero)) for k in KEYS] + [_raw(fx.Int32(v)) for v in ctx3]

        def unpack_old(vals, tab):
            n = len(KEYS)
            acc = {k: Vec(v) for k, v in zip(KEYS, vals[:n])}
            nt_o, b0_o, nb_o = [_uniform(fx.Int32(v)) for v in vals[n:]]
            return acc, tab, out_of(nt_o, b0_o, nb_o)

        def run(q0, it0):
            t0 = it0 // NT
            e0 = search_wave(t0)
            x_wait(e0)
            gpu.barrier()
            b00, nb0 = tile_of(t0, e0, _uniform)
            nt0 = it0 - t0 * NT
            e0 = _uniform(fx.Int32(_load(se_rsrc, b00 * 4, 0, 1)[0]))
            sids0 = sid_loads(b00, nb0)
            aoff0 = a_offs(nb0, sids0, row_loads(nb0, sids0))
            cx0 = context(nt0, b00, nb0, e0)
            raws = [load_w(cx0, j) for j in range(RS)]
            init = [_raw(fx.Int32(v)) for v in (nt0, b00, nb0, e0)] + [_raw(v) for v in aoff0]
            init += _u32s([few_x(cx0, aoff0, kb) for kb in range(2)])
            for t in range(NA):
                init += _u32s(load_a(aoff0, t // P, t % P))
            held = [w for gu in range(2) for w in decode(raws[0], gu, 0)]
            raws = raws[1:]
            init += _u32s([w for raw in raws for w in raw])
            init += _u32s(held)
            z = fx.Int32(0)
            init += pack_old({}, (z, z, z))
            init += [_raw(fx.Int32(v)) for v in (it0, q0, 0, 1)]
            vals = _while(init, lambda v: fx.Int32(v[-1]) != 0, lambda v: item(fx.Int32(v[-2]), v))
            last = fx.Int32(vals[-2]) - 1
            old = unpack_old(vals[7 + P + 4 * NA + NW * NR + NH : len(vals) - NDYN],
                             lds + A_LDS + (last & 1) * E_SET)
            for p in range(P):
                xb = q_phase1(old, p)
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                q_phase2(old, p, xb)
            rocdl.s_waitcnt(vmcnt=0)
            _stage_end()
            count(old[2])

        _when(tid == 0, lambda: resolve(xcd, tk_add(xcd)))
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        q0, it0 = ticket_read()
        _when(it0 >= 0, lambda: run(q0, it0))
        finish()

    return body, FEW_AT + 2 * 2048


def compile_gateup_lm(spec):
    body, lds_bytes = _gateup_lm(spec)

    @flyc.kernel(known_block_size=[512, 1, 1], name=GATEUP_NAME)
    def a8w4_gateup_lm_xr(p_x: fx.Pointer, p_w: fx.Pointer, p_d: fx.Pointer, p_land: fx.Pointer, p_cnt: fx.Pointer,
                          p_sorted_ids: fx.Pointer, p_sorted_experts: fx.Pointer, p_num_valid: fx.Pointer,
                          p_w_scale: fx.Pointer, p_x_scale: fx.Pointer, p_tick: fx.Pointer, p_xrow: fx.Pointer,
                          p_xneed: fx.Pointer, p_flags: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer, M: fx.Int32,
                          rank: fx.Int32, limit: fx.Int32):
        ptrs = _own_all(p_x, p_w, p_d, p_land, p_cnt, p_sorted_ids, p_sorted_experts, p_num_valid, p_w_scale, p_x_scale,
                        p_tick)
        xr = _own_all(p_xrow, p_xneed, p_flags, p_epoch, p_err)
        body(*_tid_lane_wave(), fx.Int32(gpu.block_id("x")), _lds_base(lds_bytes), ptrs, M, (*xr, rank, limit))

    return launcher(a8w4_gateup_lm_xr, lambda a: (spec.CUS, 1, 1), (512, 1, 1), packed_fp32=False)


def _rta2(lo, hi):
    return _perm(hi.bitcast(fx.Uint32) + fx.Uint32(0x8000), lo.bitcast(fx.Uint32) + fx.Uint32(0x8000), 0x07060302)


WHOLES = ("", "extra", "trim")


def down_name(P, CB, CB0, NCB):
    return f"a8w4_down_lm{64 * P}_rs_bn{CB}_c{CB0}{NCB}"


def _down_lm(spec, *, P, CB, CB0, NCB, WHOLE="", SHORT=False, MERGED=False):
    """-> (body, bytes of LDS). MERGED: after Gate/Up in one kernel. The workgroups get here one after another, so
    they take their items one by one, and a tile also waits for this rank's own Gate/Up (counts of its finished items).
    PACKS 2 (P 4, 128 columns): a stage takes two 64-row packs, so it has the MFMAs of a 256-column item's stage
    (two stages a K block). SHORT (P 4, 256 columns; tiles from compile_lm_tiles SPLIT): the tiles of at most two
    64-row blocks come last in the tile list and run in a second item loop with two stages a K block (the P 2
    schedule: weights loaded at pack 0, decoded at pack 1); both loops keep the item-to-item carry (next item's first
    two A loads, first scales, its K block 0 weights in LDS)."""
    N, K, WORLD, XCDS, CUS = spec.HN, spec.W * spec.I, spec.W, spec.XCDS, spec.CUS
    PF, EPI_NEXT = (2, 1) if P == 2 else (1, 0)
    assert CB in CB_CHOICES and WHOLE in WHOLES, (CB, WHOLE)
    PACKS = 2 if (P, CB) == (4, 128) else 1
    assert not SHORT or (P == 4 and PACKS == 1), (P, CB)
    PS = P // PACKS
    EXTRA, TRIM = (CB0 + NCB if WHOLE == "extra" else -1), WHOLE == "trim"
    NS = CB // 64
    NQ = CB // 128
    B_LDS = CB * 128
    RB = 32 * NS
    assert P in (2, 4) and K % WORLD == 0 and N % 128 == 0 and CUS % XCDS == 0, (P, K, N)
    assert NCB > 0 and (not TRIM or NCB == 1) and (CB0 + NCB + (EXTRA >= 0)) * CB <= N, (TRIM, NCB, CB0, N)
    assert K % 128 == 0, K
    NBLK = K // 128
    KQ = delta_dwords_w16(K)
    W_BYTES, D_BYTES = weight_bytes(N, K), delta_bytes_w16(N, K)
    WT_BYTES = CB // 16 * NBLK * W16_BLOCK_BYTES
    DT_BYTES = CB // 16 * KQ * W16_D_BLOCK_BYTES
    NT = NCB
    S = NBLK * PS
    O_PITCH = N * 2
    STG_LDS = 8 * 16 * RB if EPI_NEXT else 0
    A_RING = PACKS * A_LDS
    TK_AT = B_LDS + A_RING  # MERGED: two words, with EPI_NEXT in the staging area, used only in an item's first stages
    LDS_BYTES = B_LDS + A_RING + STG_LDS + 16 * (MERGED and not EPI_NEXT)
    assert not (MERGED and SHORT)
    CPX = CUS // XCDS
    XCD_CH = CPX
    AW = 4 * PACKS
    IQ = K // WORLD
    assert 2 * (WORLD - 1) <= 64 and WORLD & (WORLD - 1) == 0, WORLD
    GA = 1
    NF, TAILK = spec.NF, spec.T
    NFULL = WORLD * NF
    assert IQ == spec.I and NBLK == spec.KBLK, (IQ, NBLK)
    CH_ROWS = 64
    CHUNK_BYTES = CH_ROWS * spec.ROWB
    B_LD, B_WR = ([q for q in range(NQ)], [2 + q for q in range(NQ)]) if PS == 4 else ([0] * NQ, [1] * NQ)
    NQ = len(B_LD)
    NA = PF + 1
    assert PF in (1, 2) and S % 2 == 0 and S - PF - 3 > 2, S

    def body(tid, lane, wave, L, lds, ptrs, hs, own=None):
        p_x, p_w, p_d, p_out, p_se, p_ws, p_tiles, p_nt, p_fl, p_ep, p_err = ptrs
        rank, rows_cap, limit = hs
        n_tiles = _uniform(fx.Int32(_load(_rsrc(p_nt, 4), 0, 0, 1)[0]))
        grp, wv = wave >> 2, wave & 3
        g4, r16 = lane >> 4, lane & 15
        x_at = p_x
        se_rsrc = _rsrc(p_se, fx.Int32(0x7FFFFFF0))
        tl_rsrc = _rsrc(p_tiles, n_tiles * 4)
        zero = Vec.filled(4, 0.0, fx.Float32)
        odd = wave & 1
        b_w = [[lds + (NQ * odd + q) * PB + (16 * (wave >> 1) + r16) * 128 + ((r16 ^ (2 * g4 + j)) & 7) * 16
                for j in range(2)] for q in range(NQ)]
        b_r = [lds + (16 * wv + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        a_row = tid >> 3
        a_w = lds + B_LDS + a_row * 128 + ((a_row ^ (tid & 7)) & 7) * 16
        a_r = [lds + B_LDS + (16 * grp + r16) * 128 + ((r16 ^ (g4 + 4 * h)) & 7) * 16 for h in range(2)]
        LPR = RB // 16
        RPR = 64 // LPR
        stg = lds + (B_LDS + A_RING if EPI_NEXT else B_LDS) + wave * (16 * RB)
        stg_w = [stg + r16 * RB + (((2 * n + (g4 >> 1)) ^ (r16 & (LPR - 1))) * 16) + (g4 & 1) * 8 for n in range(NS)]
        srow = lane // LPR
        stg_r = stg + srow * RB + (((lane & (LPR - 1)) ^ (srow & (LPR - 1))) * 16)
        o_voff = srow * O_PITCH + (lane & (LPR - 1)) * 16
        w_voff, d_voff = lane * 16, lane * 4
        a_col = (tid & 7) * 16
        want = _uniform(fx.Int32(_load(_rsrc(p_ep, 4), 0, 0, 1, aux=SYS)[0]))
        fl_rsrc = _rsrc(p_fl, (WORLD * CH_MAX + 2 * WORLD) * 4)
        slot = ((rows_cap + CH_ROWS - 1) // CH_ROWS) * CHUNK_BYTES

        def x_rsrc(q):
            return _rsrc(x_at + fx.Int64(slot) * q, fx.Int32(_DROP - 0x100))
        a_vo = a_row * IQ + a_col
        a_hi = (tid & 7) >> 2
        acc_row = 16 * grp + r16
        a_vt = a_vo + a_hi * (slot - 64) if TAILK else None

        xcd, j0 = L % XCDS, L // XCDS
        n_items = n_tiles * NT
        if TRIM:
            n_items = n_items - (n_tiles - (n_tiles // CUS) * CUS)
        if EXTRA >= 0:
            n_extra = n_tiles - (n_tiles // CUS) * CUS
            n_items = n_items + n_extra
        full = n_items // (XCDS * XCD_CH)

        def q_len(x):
            rest = n_items - full * (XCDS * XCD_CH) - x * XCD_CH
            return full * XCD_CH + (rest < 0).select(fx.Int32(0), (rest > XCD_CH).select(fx.Int32(XCD_CH), rest))

        def q_item(x, i):
            return ((i // XCD_CH) * XCDS + x) * XCD_CH + i % XCD_CH

        if MERGED:
            tk, p_cnt, blocks = own
            tk_add, resolve, ticket_read, finish = _tickets(tk, lds + TK_AT, q_len, q_item, XCDS, CUS, tid)
        n_x = q_len(xcd)
        n_k = (n_x - j0 + (CPX - 1)) // CPX
        n_k = (n_x > j0).select(n_k, fx.Int32(0))
        if SHORT:
            n_long = _uniform(fx.Int32(_load(_rsrc(p_nt, 8), 0, 4, 1)[0]))
            first_item = xcd * XCD_CH + j0
            k_long = (n_long * NT - first_item + (CUS - 1)) // CUS
            k_long = (n_long * NT > first_item).select(k_long, fx.Int32(0))
            k_long = (k_long < n_k).select(k_long, n_k)
            if EXTRA >= 0:
                k_long = (n_extra > n_tiles - n_long).select(n_k, k_long)

        def item_of(k):
            return q_item(xcd, j0 + k * CPX)

        def tile_word(item):
            tile = item // NT
            if EXTRA >= 0:
                tile = (item < n_tiles * NT).select(tile, item - n_tiles * (NT - 1) - n_extra)
            return _load(tl_rsrc, fx.Int32(0), tile * 4, 1)[0]

        def split(item, word):
            w = _uniform(fx.Int32(word))
            nt = item - (item // NT) * NT + CB0
            if EXTRA >= 0:
                nt = (item < n_tiles * NT).select(nt, fx.Int32(EXTRA))
            return nt, w & 0xFFFFFF, w >> 24

        def context(nt, b0, nb, e):
            return dict(
                nt=nt,
                nb=nb,
                w=_rsrc(p_w + fx.Int64(e) * W_BYTES + fx.Int64(nt) * WT_BYTES, WT_BYTES),
                d=_rsrc(p_d + fx.Int64(e) * D_BYTES + fx.Int64(nt) * DT_BYTES, DT_BYTES),
                ws=_rsrc(p_ws + fx.Int64(e) * (N * 4) + fx.Int64(nt) * (CB * 4), CB * 4),
                out=_rsrc(
                    p_out + fx.Int64(b0) * (64 * O_PITCH) + fx.Int64(nt) * (CB * 2),
                    (nb > 0).select(nb * (64 * O_PITCH) - (O_PITCH - CB * 2), fx.Int32(0)),
                ),
            )

        def load_a(kb, p, bn):
            b0_, nb_ = bn
            row0 = (fx.Int32(p) < nb_).select(b0_ * 64 + 64 * p, b0_ * 64)
            base = (row0 // CH_ROWS) * CHUNK_BYTES + (row0 % CH_ROWS) * IQ
            if kb < NFULL:
                q, j = divmod(kb, NF)
                return _load(x_rsrc(q), a_vo, base + 128 * j, 4)
            return _load(x_rsrc(2 * (kb - NFULL)), a_vt, base + 128 * NF, 4)

        def put_a(dst, words):
            if PACKS == 1:
                _lds_store(dst, list(words))
                return
            for i in range(PACKS):
                _lds_store(dst + i * PB, list(words[4 * i : 4 * i + 4]))

        def load_s(kb, ps, bn):
            if PACKS == 1:
                return load_a(kb, ps, bn)
            return [w for i in range(PACKS) for w in load_a(kb, PACKS * ps + i, bn)]

        def scales_s(kb, ps, b0, nb):
            if PACKS == 1:
                return g_scales(kb, ps, b0, nb)
            return [g_scales(kb, PACKS * ps + i, b0, nb) for i in range(PACKS)]

        def awaited(b0, nb):
            """What the blocks' one or two chunks wait for, [(buffer, lanes in use, their offsets, value -> not there
            yet)]: the other ranks' flags and, MERGED, this rank's counts of finished Gate/Up items."""
            c0, c1 = b0 // CHB, (b0 + nb - 1) // CHB
            k, c = lane % (WORLD - 1), c0 + lane // (WORLD - 1)
            out = [(fl_rsrc, (lane < 2 * (WORLD - 1)) & (c <= c1), (((rank + 1 + k) & (WORLD - 1)) * CH_MAX + c) * 4,
                    lambda v: ((v - want) & _EPOCH_BITS) > (_EPOCH_BITS >> 1))]
            if MERGED:
                c = c0 + lane
                left = blocks - c * CHB
                items = (left < CHB).select(left, fx.Int32(CHB)) * spec.NG
                out.append((_rsrc(p_cnt, CH_MAX * 4), (lane < 2) & (c <= c1), c * 4, lambda v: v != items))
            return out

        def flag_vals(b0, nb):
            return [_load_if(rsrc, live, at, 1, aux=SYS)[0] for rsrc, live, at, _ in awaited(b0, nb)]

        def flags_wait(b0, nb, seen):
            tests = [(live, missing) for _, live, _, missing in awaited(b0, nb)]

            def behind(vals):
                return _ballot_any(functools.reduce(operator.or_, [live & missing(fx.Int32(v))
                                                                   for (live, missing), v in zip(tests, vals)]))

            def slow():
                failed = fx.Int32(_load(_rsrc(p_err, 4), 0, 0, 1, aux=SYS)[0]) != 0
                late = _spin(lambda: behind(flag_vals(b0, nb)), failed.select(fx.Int32(0), limit))
                _when(late & (lane == 0), lambda: atomic_or_global_at(p_err, ERR_ENTRY))

            _when(behind(seen), slow)

        def load_b(cx, kb, q):
            rg = NQ * wave + q
            w = _load(cx["w"], w_voff, (rg * NBLK + kb) * W16_BLOCK_BYTES, 4)
            return w + [_load(cx["d"], d_voff, (rg * KQ + kb // 4) * W16_D_BLOCK_BYTES, 1)[0]]

        def write_b(kb, q, piece):
            lut = fp8_lut(piece[4], fx.Uint32((kb % 4) * 0x01010101))
            for j in range(2):
                _lds_store(b_w[q][j], _decode_words(piece[2 * j : 2 * j + 2], lut))

        def read_held():
            return {(n, h): _lds_vec(b_r[h] + n * PB, 4) for n in range(NS) for h in range(2)}

        def read_a(s, i=0):
            return {(r, h): _lds_vec(a_r[h] + ((s % 2) * PACKS + i) * PB + r * 4096, 4) for r in range(2)
                    for h in range(2)}

        def op(v, w):
            return _pack64(v[2 * w], v[2 * w + 1])

        def g_groups(kb):
            if kb < NFULL:
                return [divmod(kb, NF)]
            t = kb - NFULL
            return [(2 * t, NF), (2 * t + 1, NF)]

        def g_scales(kb, p, b0, nb):
            row0 = (fx.Int32(p) < nb).select(b0 * 64 + 64 * p, b0 * 64)
            base = (row0 // CH_ROWS) * CHUNK_BYTES + CH_ROWS * IQ + (row0 % CH_ROWS) * 4
            return [[fx.Uint32(v).bitcast(fx.Float32) for v in
                     _load(x_rsrc(q), acc_row * 8, base + j * (CH_ROWS * 4), 2)] for q, j in g_groups(kb)]

        def g_units(kb):
            halves = [(0, 1)] if kb < NFULL else [(0,), (1,)]
            return [(r, n2, hs) for hs in halves for n2 in range(NS // 2) for r in range(2)]

        def g_keys(r, n2, p):
            return [(2 * p + r, 2 * n2 + i) for i in range(2)]

        def set_elem(v, e, x):
            vals = [v[i] for i in range(4)]
            vals[e] = x
            return Vec.from_elements(vals, fx.Float32)

        def g_retire(old, part, s, mul):
            return part * s if mul else fx.Float32(fx.fma(part, s, old))

        def g_stage(acc, gst, kb, p, nb, held, aops, scs):
            units = g_units(kb)
            pkeys, pmul = gst["keys"], gst["mul"]
            touched = list(pkeys or []) + [k for r, n2, _ in units[:-1] for k in g_keys(r, n2, p)]
            last = units[-1]

            def run(mfmas):
                a = {k: acc.get(k, zero) for k in touched}
                if not mfmas:
                    return [_raw(a[k]) for k in touched] + [_raw(t) for t in gst["pb"]] + [_raw(gst["sb"])]
                prev = (gst["pb"], gst["sb"], pkeys, pmul) if pkeys else None
                for r, n2, halves in units:
                    s_u = scs[halves[0] if kb >= NFULL else 0][r]
                    part = [None, None]
                    steps = [(h, w, i) for h in halves for w in range(2) for i in range(2)]
                    for mi, (h, w, i) in enumerate(steps):
                        src = zero if (h == halves[0] and w == 0) else part[i]
                        part[i] = _mfma(op(held[(2 * n2 + i, h)], w), op(aops[(r, h)], w), src)
                        if prev is not None:
                            rocdl.sched_barrier(0)
                            for x in range(8):
                                if x * len(steps) // 8 == mi:
                                    pi, e = divmod(x, 4)
                                    key = prev[2][pi]
                                    v = g_retire(a[key][e], prev[0][pi][e], prev[1], prev[3])
                                    a[key] = set_elem(a[key], e, _pin(v))
                            rocdl.sched_barrier(0)
                    prev = (part, s_u, g_keys(r, n2, p), kb == 0)
                return [_raw(a[k]) for k in touched] + [_raw(t) for t in prev[0]] + [_raw(prev[1])]

            types = [T.f32x4] * (len(touched) + 2) + [T.f32]
            if p == 0:
                vals = run(True)
            else:
                vals = _if_vals(fx.Int32(p) < nb, lambda: run(True), lambda: run(False), types)
            for k, v in zip(touched, vals):
                acc[k] = Vec(v)
            gst.update(pb=[Vec(vals[-3]), Vec(vals[-2])], sb=fx.Float32(vals[-1]), keys=g_keys(last[0], last[1], p),
                       mul=kb == 0)
        def g_tail(acc, gst, kb, nb, pm=P):
            cands = [g_keys(1, NS // 2 - 1, c) for c in range(pm - 1)]
            keys = [k for ks in cands for k in ks]

            def fix():
                a = {k: acc.get(k, zero) for k in keys}
                for c, ks in enumerate(cands):
                    on = nb == c + 1
                    for pi, key in enumerate(ks):
                        vals = []
                        for e in range(4):
                            old = a[key][e]
                            vals.append(on.select(g_retire(old, gst["pb"][pi][e], gst["sb"], kb == 0), old))
                        a[key] = Vec.from_elements(vals, fx.Float32)
                return [_raw(a[k]) for k in keys] + [_raw(zero), _raw(zero)]

            def keep():
                return [_raw(acc.get(k, zero)) for k in keys] + [_raw(t) for t in gst["pb"]]

            vals = _if_vals(nb < pm, fix, keep, [T.f32x4] * (len(keys) + 2))
            for k, v in zip(keys, vals):
                acc[k] = Vec(v)
            gst["pb"] = [Vec(vals[-2]), Vec(vals[-1])]

        def g_finish(acc, gst, nb, pm=P):
            g_tail(acc, gst, NBLK - 1, nb, pm)
            for pi, key in enumerate(gst["keys"]):
                acc[key] = Vec.from_elements(
                    [g_retire(acc[key][e], gst["pb"][pi][e], gst["sb"], False) for e in range(4)], fx.Float32)

        def epilogue(acc, cs, out, js=None, pm=P):
            js = list(range(2 * pm)) if js is None else js
            for j in js:
                words = []
                for n in range(NS):
                    v = acc[(j, n)]
                    vals = [v[e] * cs[n][e] for e in range(4)]
                    words += [_rta2(vals[0], vals[1]), _rta2(vals[2], vals[3])]
                for n in range(NS):
                    _lds_store(stg_w[n], words[2 * n : 2 * n + 2])
                row0 = 64 * (j // 2) + 32 * (j % 2) + 16 * grp
                for h in range(16 // RPR):
                    x = _lds_vec(stg_r + RPR * h * RB, 4)
                    _store(out, [x[0], x[1], x[2], x[3]], o_voff, soffset=(row0 + RPR * h) * O_PITCH + wv * RB)

        def item_ps(k, vals, ps):
            if MERGED:
                vals, home = vals[:-2], _uniform(fx.Int32(vals[-2]))
            S_, (B_LD_, B_WR_) = NBLK * ps, ((B_LD, B_WR) if ps == PS else ([0] * NQ, [1] * NQ))
            nt, b0, nb, e = [_uniform(fx.Int32(v)) for v in vals[:4]]
            a_q = [[fx.Uint32(v) for v in vals[4 + AW * i : 4 + AW * (i + 1)]] for i in range(NA)]
            cx = context(nt, b0, nb, e)
            o = 4 + AW * NA
            gst = {"pb": None, "sb": None, "keys": None, "mul": False}
            if PACKS == 1:
                sc_q = [[[fx.Float32(v) for v in vals[o + 2 * i : o + 2 * i + 2]]] for i in range(GA)]
            else:
                sc_q = [[[[fx.Float32(v) for v in vals[o + 2 * (PACKS * i + j) : o + 2 * (PACKS * i + j) + 2]]]
                         for j in range(PACKS)] for i in range(GA)]
            o += 2 * GA * PACKS
            acc, cs_o, out_o = unpack_old(vals[o:]) if EPI_NEXT else ({}, None, None)
            put_a(a_w, a_q.pop(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            _when(grp == 1, _stage_end)
            item_n = None if MERGED else item_of((k + 1 < n_k).select(k + 1, k))
            look = S_ - 8 if MERGED else 0  # the stage that looks up the next item: MERGED: late, a ticket is a promise
            nxt, b_ld, held, cs = {}, {}, None, None

            def g_load(s):
                u = s + GA
                if u < S_:
                    sc_q.append(scales_s(*divmod(u, ps), b0, nb))
                else:
                    sc_q.append(scales_s(*divmod(u - S_, ps), nxt["b0"], nxt["nb"]))

            for s in range(S_):
                kb, p = divmod(s, ps)
                first, last = kb == 0, kb == NBLK - 1
                scs = sc_q.pop(0)
                _prio(0)
                if s + 1 < S_:
                    put_a(a_w + ((s + 1) % 2) * (PACKS * PB), a_q.pop(0))
                if p == 0:
                    held = read_held()
                for q in range(NQ):
                    if B_WR_[q] == p:
                        write_b(0 if last else kb + 1, q, b_ld.pop(q))
                aops = read_a(s) if PACKS == 1 else [read_a(s, i) for i in range(PACKS)]
                if MERGED and s == look - 4:
                    ticket = _if_vals(tid == 0, lambda: [_raw(tk_add(home))], lambda: [_raw(fx.Int32(0))], [T.i32])[0]
                elif MERGED and s == look - 1:
                    _when(tid == 0, lambda t=ticket: resolve(home, fx.Int32(t)))
                elif MERGED and s == look:
                    nxt["q"], it = ticket_read()
                    nxt["valid"], item_n = [(it >= 0).select(v, fx.Int32(0)) for v in (fx.Int32(1), it)]
                if s == look:
                    nxt["word"] = tile_word(item_n)
                elif s == look + 1:
                    nxt["nt"], nxt["b0"], nxt["nb"] = split(item_n, nxt["word"])
                    nxt["e"] = _load(se_rsrc, fx.Int32(0), nxt["b0"] * 4, 1)[0]
                elif s == look + 2:
                    nxt["e"] = _uniform(fx.Int32(nxt["e"]))
                    nxt["cx"] = context(nxt["nt"], nxt["b0"], nxt["nb"], nxt["e"])
                    nxt["fl"] = flag_vals(nxt["b0"], nxt["nb"])
                if s == S_ - PF - 3:
                    flags_wait(nxt["b0"], nxt["nb"], nxt["fl"])
                g_load(s)
                t = s + PF + 1
                tkb, tp = divmod(t - S_ if t >= S_ else t, ps)
                a_q.append(load_s(tkb, tp, (nxt["b0"], nxt["nb"]) if t >= S_ else (b0, nb)))
                for q in range(NQ):
                    if B_LD_[q] == p:
                        b_ld[q] = load_b(nxt["cx"], 0, q) if last else load_b(cx, kb + 1, q)
                if s == S_ - 1:
                    cs = [_load(cx["ws"], g4 * 16, (16 * NS * wv + 16 * n) * 4, 4) for n in range(NS)]
                if first and EPI_NEXT:
                    epilogue(acc, cs_o, out_o, [2 * p, 2 * p + 1])
                rocdl.s_waitcnt(lgkmcnt=0)
                _stage_end()
                _prio(0)
                if p == 0 and kb > 0:
                    g_tail(acc, gst, kb - 1, nb, ps * PACKS)
                if PACKS == 1:
                    g_stage(acc, gst, kb, p, nb, held, aops, scs)
                else:
                    for i in range(PACKS):
                        g_stage(acc, gst, kb, PACKS * p + i, nb, held, aops[i], scs[i])
                _prio(0)
                _stage_end()
            _when(grp == 0, _stage_end)
            assert not b_ld and len(a_q) == NA and len(sc_q) == GA
            g_finish(acc, gst, nb, ps * PACKS)
            if not EPI_NEXT:
                epilogue(acc, f32s(cs), cx["out"], pm=ps * PACKS)
            rocdl.s_waitcnt(lgkmcnt=0)
            _stage_end()
            out = [_raw(fx.Int32(nxt[kk])) for kk in ("nt", "b0", "nb", "e")]
            out += _u32s([w for a in a_q for w in a])
            if PACKS == 1:
                out += [_raw(v) for sc in sc_q for g in sc for v in g]
            else:
                out += [_raw(v) for sc in sc_q for pk in sc for g in pk for v in g]
            if EPI_NEXT:
                out += pack_old(acc, cs, (nt, b0, nb))
            if MERGED:
                out += [_raw(nxt["q"]), _raw(nxt["valid"])]
            return out

        def item(k, vals):
            return item_ps(k, vals, PS)

        def item_short(k, vals):
            return item_ps(k, vals, 2)

        def f32s(cs):
            return [[fx.Uint32(c).bitcast(fx.Float32) for c in cw] for cw in cs]

        KEYS = [(j, n) for j in range(2 * P) for n in range(NS)]

        def pack_old(acc, cs, ctx3):
            if cs is None:
                cs = [[fx.Uint32(0)] * 4] * NS
            return [_raw(acc.get(k, zero)) for k in KEYS] + _u32s([c for cw in cs for c in cw]) + [
                _raw(fx.Int32(v)) for v in ctx3]

        def unpack_old(vals):
            acc = {k: Vec(v) for k, v in zip(KEYS, vals[: len(KEYS)])}
            cw = [fx.Uint32(v) for v in vals[len(KEYS) : len(KEYS) + 4 * NS]]
            nt_o, b0_o, nb_o = [_uniform(fx.Int32(v)) for v in vals[len(KEYS) + 4 * NS :]]
            out = context(nt_o, b0_o, nb_o, fx.Int32(0))["out"]
            return acc, f32s([cw[4 * n : 4 * n + 4] for n in range(NS)]), out

        def run(item0, q0=None):
            nt0, b00, nb0 = split(item0, tile_word(item0))
            e0 = _uniform(fx.Int32(_load(se_rsrc, fx.Int32(0), b00 * 4, 1)[0]))
            cx0 = context(nt0, b00, nb0, e0)
            for q in range(NQ):
                write_b(0, q, load_b(cx0, 0, q))
            init = [_raw(fx.Int32(v)) for v in (nt0, b00, nb0, e0)]
            flags_wait(b00, nb0, flag_vals(b00, nb0))
            for t in range(NA):
                tkb, tp = divmod(t, PS)
                init += _u32s(load_s(tkb, tp, (b00, nb0)))
            if PACKS == 1:
                init += [_raw(v) for t in range(GA) for g in g_scales(*divmod(t, P), b00, nb0) for v in g]
            else:
                init += [_raw(v) for t in range(GA) for pk in scales_s(*divmod(t, PS), b00, nb0) for g in pk
                         for v in g]
            if EPI_NEXT:
                init += pack_old({}, None, (fx.Int32(0), fx.Int32(0), fx.Int32(0)))
            if MERGED:
                vals = _while(init + [_raw(q0), _raw(fx.Int32(1))], lambda v: fx.Int32(v[-1]) != 0,
                              lambda v: item(None, v))[:-2]
            elif SHORT:
                vals = _carry(0, k_long, init, item)
                vals = _carry(k_long, n_k, vals, item_short)
            else:
                vals = _carry(0, n_k, init, item)
            if EPI_NEXT:
                acc_l, cs_l, out_l = unpack_old(vals[4 + AW * NA + 2 * GA * PACKS :])
                epilogue(acc_l, cs_l, out_l)

        if MERGED:
            _when(tid == 0, lambda: resolve(xcd, tk_add(xcd)))
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            q0, it0 = ticket_read()
            _when(it0 >= 0, lambda: run(it0, q0))
            finish()
        else:
            _when(n_k > 0, lambda: run(item_of(fx.Int32(0))))

    return body, LDS_BYTES


def compile_down_lm(spec, *, P, CB, CB0, NCB, **kw):
    body, lds_bytes = _down_lm(spec, P=P, CB=CB, CB0=CB0, NCB=NCB, **kw)

    @flyc.kernel(known_block_size=[512, 1, 1], name=down_name(P, CB, CB0, NCB))
    def a8w4_down_lm_h(p_x: fx.Pointer, p_w: fx.Pointer, p_d: fx.Pointer, p_out: fx.Pointer, p_sorted_ids: fx.Pointer,
                       p_sorted_experts: fx.Pointer, p_w_scale: fx.Pointer, p_tiles: fx.Pointer, p_ntiles: fx.Pointer,
                       p_flags: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer, p_rscale: fx.Pointer, M: fx.Int32,
                       rank: fx.Int32, rows: fx.Int32, limit: fx.Int32):
        P_ = [_address(p) for p in (p_x, p_w, p_d, p_out, p_sorted_experts, p_w_scale, p_tiles, p_ntiles, p_flags,
                                    p_epoch, p_err)]
        body(*_tid_lane_wave(), fx.Int32(gpu.block_id("x")), _lds_base(lds_bytes), P_, (rank, rows, limit))

    return launcher(a8w4_down_lm_h, lambda a: (spec.CUS, 1, 1), (512, 1, 1),
                    derived={"p_rscale": lambda a: a["p_w_scale"]}, packed_fp32=False)


def merged_name(P, CB, CB0, NCB):
    return f"a8w4_gateup_down_lm{64 * P}_rs_bn{CB}_c{CB0}{NCB}"


def compile_merged_lm(spec, *, P, CB, CB0, NCB, WHOLE=""):
    """Gate/Up and the first column group's Down in one kernel: a workgroup that finds no Gate/Up item left goes on with
    Down's instead of idling until the last one is done. p_tick: the counters of both."""
    gateup, gu_lds = _gateup_lm(spec)
    down, dn_lds = _down_lm(spec, P=P, CB=CB, CB0=CB0, NCB=NCB, WHOLE=WHOLE, MERGED=True)

    @flyc.kernel(known_block_size=[512, 1, 1], name=merged_name(P, CB, CB0, NCB))
    def a8w4_gateup_down_lm(p_x: fx.Pointer, p_w: fx.Pointer, p_d: fx.Pointer, p_land: fx.Pointer, p_cnt: fx.Pointer,
                            p_sorted_ids: fx.Pointer, p_sorted_experts: fx.Pointer, p_num_valid: fx.Pointer,
                            p_w_scale: fx.Pointer, p_x_scale: fx.Pointer, p_tick: fx.Pointer, p_xrow: fx.Pointer,
                            p_xneed: fx.Pointer, p_flags: fx.Pointer, p_epoch: fx.Pointer, p_err: fx.Pointer,
                            M: fx.Int32, rank: fx.Int32, limit: fx.Int32, p_gland: fx.Pointer, p_w2: fx.Pointer,
                            p_d2: fx.Pointer, p_out: fx.Pointer, p_w2_scale: fx.Pointer, p_tiles: fx.Pointer,
                            p_ntiles: fx.Pointer, rows: fx.Int32):
        tid, lane, wave = _tid_lane_wave()
        L, lds = fx.Int32(gpu.block_id("x")), _lds_base(max(gu_lds, dn_lds))
        ptrs = _own_all(p_x, p_w, p_d, p_land, p_cnt, p_sorted_ids, p_sorted_experts, p_num_valid, p_w_scale, p_x_scale,
                        p_tick)
        xr = _own_all(p_xrow, p_xneed, p_flags, p_epoch, p_err)
        blocks = (_uniform(fx.Int32(_load(_rsrc(ptrs[7], 4), 0, 0, 1)[0])) + 63) // 64
        gateup(tid, lane, wave, L, lds, ptrs, M, (*xr, rank, limit))
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        gpu.barrier()
        tid = _pin(tid)  # what both parts compute from it would else be kept through both of their loops
        lane, wave = tid & 63, _uniform(tid >> 6)
        x, w, d, out, ws, tiles, nt = _own_all(p_gland, p_w2, p_d2, p_out, p_w2_scale, p_tiles, p_ntiles)
        P_ = (x, w, d, out, ptrs[6], ws, tiles, nt, *xr[2:])
        own = ptrs[10] + fx.Int64(TICK_WORDS * 4), ptrs[4], blocks
        down(tid, lane, wave, L, lds, P_, (rank, rows, limit), own)

    return launcher(a8w4_gateup_down_lm, lambda a: (spec.CUS, 1, 1), (512, 1, 1), packed_fp32=False)


LM_TILES_NAME = "a8w4_lm_tiles"


@functools.cache
def compile_lm_tiles(*, E, P=4, SPLIT=False):
    """SPLIT: the tiles of at most two blocks after all the others (each part in expert order), and p_nt[1] = the
    count of the others (compile_down_lm SHORT)."""
    EPT = -(-E // 256)
    ES = 256 * EPT
    FIRST, LAST, BEFORE, WTOT, DUMMY = 0, ES, 2 * ES, 3 * ES, 3 * ES + 4

    def body(p_se, p_nv, p_tiles, p_nt):
        tid, lane, wave = _tid_lane_wave()
        lds = _lds_base((3 * ES + 8) * 4)
        nv = _uniform(fx.Int32(_load(_rsrc(_address(p_nv), 4), 0, 0, 1)[0]))
        nb = (nv + (ROWS - 1)) // ROWS
        se = _rsrc(_address(p_se), (nb + 1) * 4)
        for k in range(EPT):
            _lds_put(lds + (FIRST + tid * EPT + k) * 4, 0)
            _lds_put(lds + (LAST + tid * EPT + k) * 4, -1)
        gpu.barrier()

        def bounds(b):
            e = fx.Int32(_load(se, b * 4, 0, 1)[0])
            prev = fx.Int32(_load_if(se, b > 0, (b - 1) * 4, 1)[0])
            nxt = fx.Int32(_load_if(se, b + 1 < nb, (b + 1) * 4, 1)[0])
            head = (b == 0) | (prev != e)
            tail = (b + 1 == nb) | (nxt != e)
            _lds_put(lds + head.select(FIRST + e, DUMMY) * 4, b)
            _lds_put(lds + tail.select(LAST + e, DUMMY) * 4, b)

        _loop(tid, nb, 256, bounds)
        gpu.barrier()
        tiles = []
        for k in range(EPT):
            e = tid * EPT + k
            n = _lds_word(lds + (LAST + e) * 4) - _lds_word(lds + (FIRST + e) * 4) + 1
            if SPLIT:
                r = n - (n // P) * P
                tiles.append(n // P + (r > 2).select(fx.Int32(1), fx.Int32(0))
                             + (r > 0).select((r <= 2).select(fx.Int32(1 << 16), fx.Int32(0)), fx.Int32(0)))
            else:
                tiles.append((n + (P - 1)) // P)
        local = tiles[0]
        for t in tiles[1:]:
            local = local + t
        incl = local
        for d in (1, 2, 4, 8, 16, 32):
            other = _bpermute(((lane - d) & 63) * 4, incl)
            incl = incl + (lane >= d).select(other, fx.Int32(0))
        _lds_put(lds + (lane == 63).select(WTOT + wave, DUMMY) * 4, incl)
        gpu.barrier()
        totals = [_lds_word(lds + (WTOT + w) * 4) for w in range(4)]
        before = incl - local
        for w in range(3):
            before = before + (wave > w).select(totals[w], fx.Int32(0))
        for k in range(EPT):
            _lds_put(lds + (BEFORE + tid * EPT + k) * 4, before)
            before = before + tiles[k]
        gpu.barrier()
        out = _rsrc(_address(p_tiles), nb * 4)

        if SPLIT:
            total = totals[0] + totals[1] + totals[2] + totals[3]
            n_long = total & 0xFFFF

        def place(b):
            e = fx.Int32(_load(se, b * 4, 0, 1)[0])
            pos = b - _lds_word(lds + (FIRST + e) * 4)
            n = _lds_word(lds + (LAST + e) * 4) - _lds_word(lds + (FIRST + e) * 4) + 1
            left = n - pos
            word = b | ((left < P).select(left, fx.Int32(P)) << 24)
            at = _lds_word(lds + (BEFORE + e) * 4)
            if SPLIT:
                at = (left <= 2).select(n_long + (at >> 16), (at & 0xFFFF) + pos // P)
            else:
                at = at + pos // P
            _store_if(out, [fx.Uint32(word)], pos % P == 0, at * 4)

        _loop(tid, nb, 256, place)
        if SPLIT:
            _store_if(_rsrc(_address(p_nt), 8), [fx.Uint32(n_long + (total >> 16)), fx.Uint32(n_long)], tid == 0,
                      fx.Int32(0))
        else:
            total = totals[0] + totals[1] + totals[2] + totals[3]
            _store_if(_rsrc(_address(p_nt), 4), [fx.Uint32(total)], tid == 0, fx.Int32(0))

    @flyc.kernel(name=LM_TILES_NAME, known_block_size=[256, 1, 1])
    def kernel(p_se: fx.Pointer, p_nv: fx.Pointer, p_tiles: fx.Pointer, p_nt: fx.Pointer):
        body(p_se, p_nv, p_tiles, p_nt)

    return launcher(kernel, lambda a: (1, 1, 1), (256, 1, 1))
