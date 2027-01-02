# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: I001
# fmt: off

import dataclasses
import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_dialect
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..communication_ops_utils import atomic_or_global_at, memrealtime
from ..moe_gemm_2stage.gfx9_fp8 import common as fxh


W16_BLOCK_BYTES = 1024
W16_D_BLOCK_BYTES = 256
W_BLOCK_BYTES = 512
W_AUX = 2
MAX_DELTA = 11


def delta_dwords_w16(k):
    return (k // 128 + 3) // 4


def weight_bytes(n, k):
    return n * k // 2


def delta_bytes_w16(n, k):
    return n // 16 * delta_dwords_w16(k) * W16_D_BLOCK_BYTES


def _perm(hi, lo, sel):
    return fx.Uint32(fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(sel)))


def fp8_lut(deltas, selector):
    d = _perm(deltas, deltas, selector)
    lo = (fx.Uint32(0x6C686080) - d) & fx.Uint32(0xFFFFFF00)
    hi = fx.Uint32(0x7C787470) - d
    return lo, hi


XCDS = 4
LDS_BYTES = 64 * 1024


def expert_bytes(p, expert, nbytes, masked=False):
    base = fx.recast_iter(fx.Uint8, fxh._as_ptr(p))
    if not masked:
        return fx.rocdl.make_buffer_tensor(
            fx.make_view(base + fx.Int64(expert) * nbytes, fx.make_layout(nbytes, 1)),
            max_size=False,
            num_records_bytes=nbytes,
        )
    offset = fx.Int64(fx.Uint32(expert)) * nbytes
    records = (fx.Int32(expert) >= 0).select(fx.Int64(nbytes), fx.Int64(0))
    return fx.rocdl.make_buffer_tensor(
        fx.make_view(base + offset, fx.make_layout(nbytes, 1)),
        max_size=False,
        num_records_bytes=records,
    )


def load_dwords(buffer, dwords, voffset_bytes, soffset_bytes, aux):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    value = rocdl_dialect.RawPtrBufferLoadOp(
        ir.VectorType.get([dwords], fx.Uint32.ir_type),
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    ).result
    return Vec(value).bitcast(fx.Uint32)


def load_dword(buffer, voffset_bytes, soffset_bytes, aux=0):
    resource = fx.rocdl.get_buffer_rsrc(fx.get_iter(buffer))
    value = rocdl_dialect.RawPtrBufferLoadOp(
        fx.Int32.ir_type,
        resource,
        voffset_bytes.ir_value(),
        soffset_bytes.ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    ).result
    return Vec.from_elements([fx.Uint32(value)], fx.Uint32)


def swiglu_clamp(gate, up, limit):
    if limit <= 0:
        return gate, up
    top = fx.Float32(limit)
    return fx.minnumf(gate, top), fx.minnumf(fx.maxnumf(up, fx.Float32(-limit)), top)


_DROP = 0x7FFFFF00


def _address(p):
    return fx.Int64(fx.ptrtoint(p))


def _rsrc(address, nbytes):
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr"), fx.Int64(address).ir_value())
    return rocdl.make_buffer_rsrc(
        ir.Type.parse("!llvm.ptr<8>"),
        pointer,
        fx.Int16(0).ir_value(),
        fx.Int64(nbytes).ir_value(),
        fx.Int32(0x27000).ir_value(),
    )


def _load(rsrc, voffset, soffset, dwords, aux=0):
    if dwords == 1:
        value = rocdl.raw_ptr_buffer_load(
            fx.Int32.ir_type,
            rsrc,
            fx.Int32(voffset).ir_value(),
            fx.Int32(soffset).ir_value(),
            aux=aux,
        )
        return [fx.Uint32(value)]
    value = rocdl.raw_ptr_buffer_load(
        ir.VectorType.get([dwords], fx.Int32.ir_type),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=aux,
    )
    vec = Vec(value).bitcast(fx.Uint32)
    return [vec[i] for i in range(dwords)]


def _store(rsrc, words, voffset, aux=0, soffset=0):
    words = list(words)
    value = (fx.Int32(words[0]) if len(words) == 1 else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32))
    rocdl.raw_ptr_buffer_store(
        value.ir_value(),
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _load_if(rsrc, ok, voffset, dwords, aux=0):
    return _load(rsrc, ok.select(voffset, fx.Int32(_DROP)), 0, dwords, aux=aux)


def _store_if(rsrc, words, ok, voffset, aux=0):
    _store(rsrc, words, ok.select(voffset, fx.Int32(_DROP)), aux)


def _uniform(value):
    return fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, fx.Int32(value).ir_value()))


def _tid_lane_wave():
    tid = fx.Int32(gpu.thread_id("x"))
    return tid, tid & 63, _uniform(tid >> 6)


def _bpermute(address, value):
    return fx.Int32(rocdl.ds_bpermute(T.i32, _raw(address), _raw(value)))


def _pack64(lo, hi):
    return Vec.from_elements([lo, hi], fx.Uint32).bitcast(fx.Int64)[0]


def _decode_pair(raw, lut):
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    ops = []
    for c in range(2):
        r = fx.Uint32(raw[c])
        even = (fx.Uint32(left[c]) & sign) | _perm(hi, lo, r & mag)
        odd = (r & sign) | _perm(hi, lo, fx.Uint32(right[c]) & mag)
        ops.append(_pack64(even, odd))
    return ops


def _nibbles(raw):
    wide = Vec.from_elements(list(raw), fx.Uint32).bitcast(fx.Uint64)[0]
    right = Vec.from_elements([wide >> 4], fx.Uint64).bitcast(fx.Uint32)
    left = Vec.from_elements([wide << 4], fx.Uint64).bitcast(fx.Uint32)
    return [(fx.Uint32(raw[c]), fx.Uint32(left[c]), fx.Uint32(right[c])) for c in range(2)]


def _decode_word(nib, lut):
    r, left, right = nib
    lo, hi = lut
    sign = fx.Uint32(0x80808080)
    mag = fx.Uint32(0x07070707)
    return [(left & sign) | _perm(hi, lo, r & mag), (r & sign) | _perm(hi, lo, right & mag)]


def _decode_words(raw, lut):
    return [w for nib in _nibbles(raw) for w in _decode_word(nib, lut)]


def _mfma(a, b, acc):
    return Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [a, b, acc, 0, 0, 0]))


def _fp8_raw(q):
    q = q.maximumf(fx.Float32(-240.0)).minimumf(fx.Float32(240.0))
    return fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q, fx.Float32(0.0), fx.Int32(0), False)) & fx.Uint32(0xFF)


def _fp8_byte(q):
    byte = _fp8_raw(q)
    return (byte == fx.Uint32(0x80)).select(fx.Uint32(0), byte)


def _uniform_if(cond, then_fn, else_words):
    return _if_words(cond, then_fn, lambda: else_words, len(else_words))


def _if_words(cond, then_fn, else_fn, n):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [T.i32] * n, has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in then_fn()], loc=loc)
    if len(if_op.regions[1].blocks) == 0:
        if_op.regions[1].blocks.append(*[])
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Uint32(w).ir_value() for w in else_fn()], loc=loc)
    return [fx.Uint32(r) for r in if_op.results]


def _atomic_umax(address, value):
    pointer = llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), fx.Int64(address).ir_value())
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.umax,
        pointer,
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="agent",
        alignment=4,
    )


def _pack_bytes(bytes4):
    word = bytes4[0]
    for v in range(1, 4):
        word = word | (bytes4[v] << (8 * v))
    return word


def _umax(a, b):
    return (a > b).select(a, b)


def _abs_bits_max(values):
    peak = values[0].bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF)
    for v in values[1:]:
        peak = _umax(peak, v.bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF))
    return peak


def _maxnum_word(values):
    peak = abs(values[0])
    for v in values[1:]:
        peak = fx.maxnumf(peak, abs(v))
    bits = peak.bitcast(fx.Uint32) & fx.Uint32(0x7FFFFFFF)
    return (bits > fx.Uint32(0x7F800000)).select(fx.Uint32(0), bits + fx.Uint32(1))


def _maxnum_of_word(word):
    return (word == fx.Uint32(0)).select(fx.Uint32(0x7FC00000), word - fx.Uint32(1)).bitcast(fx.Float32)


def _lanes_max(peak, steps):
    for step in steps:
        other = (fx.Float32(peak.bitcast(fx.Float32)) .shuffle_xor(step, 64) .bitcast(fx.Uint32))
        peak = _umax(peak, other)
    return peak


def _bf16_pair(lo, hi):
    words = []
    for value in (lo, hi):
        bits = value.bitcast(fx.Uint32)
        words.append(bits + fx.Uint32(0x7FFF) + ((bits >> 16) & fx.Uint32(1)))
    return _perm(words[1], words[0], fx.Uint32(0x07060302))


FP8_MAX = 240.0
_LOG2E = 1.4426950408889634


def _silu_mul(gate, up):
    tmp = rocdl.exp2(T.f32, _raw(gate * (-_LOG2E)))
    return (gate * rocdl.rcp(T.f32, 1.0 + tmp)) * up


@dataclasses.dataclass(frozen=True)
class Act:
    clamp: object
    act: object
    suffix: str

    def kernel_name(self, base, limit):
        return base + self.suffix if limit > 0 else None


ACTS = {"swiglu": Act(swiglu_clamp, _silu_mul, "_swiglu")}


def _div_fixup(q, den, num):
    return fx.Float32(llvm.call_intrinsic(T.f32, "llvm.amdgcn.div.fixup.f32", [_raw(q), _raw(den), _raw(num)], [], []))


def _div_240(a):
    r = fx.Float32(1.0 / 240.0)
    q0 = a * r
    q1 = fx.math.fma(fx.math.fma(-q0, fx.Float32(240.0), a), r, q0)
    return _div_fixup(q1, fx.Float32(240.0), a)


def _recip(s):
    y0 = fx.Float32(rocdl.rcp(T.f32, _raw(s)))
    y1 = fx.math.fma(fx.math.fma(-s, y0, fx.Float32(1.0)), y0, y0)
    return _div_fixup(y1, s, fx.Float32(1.0))


def _global_ptr(p, elem, align):
    return fx.recast_iter(fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, align), fxh._as_ptr(p))


def _wave_max(value):
    for ctrl in (0xB1, 0x4E, 0x124, 0x128):
        bits = value.bitcast(fx.Int32)
        moved = fx.rocdl.update_dpp(fx.Int32.ir_type, _raw(bits), _raw(bits), ctrl, 0xF, 0xF, False)
        value = fx.maxnumf(value, fx.Int32(moved).bitcast(fx.Float32))
    bits = value.bitcast(fx.Int32)
    rows = [fx.Int32(rocdl.readlane(T.i32, _raw(bits), 16 * r)).bitcast(fx.Float32) for r in range_constexpr(4)]
    return fx.maxnumf(fx.maxnumf(rows[0], rows[1]), fx.maxnumf(rows[2], rows[3]))


def _abs_max(values):
    amax = abs(values[0])
    for v in range_constexpr(1, len(values)):
        amax = fx.maxnumf(amax, abs(values[v]))
    return amax


def _row_scale(amax):
    scale = amax / FP8_MAX
    return (scale == 0.0).select(fx.Float32(1.0), scale)


def _quant(value, scale):
    return fx.minnumf(fx.maxnumf(value / scale, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX))


def _fp8_pair_q(q0, q1):
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False))
    mag = packed & fx.Uint32(0x7F7F)
    keep = (mag + fx.Uint32(0x7F7F)) & fx.Uint32(0x8080)
    return mag | (packed & keep)


def _fp8_pair(v0, v1, scale):
    return _fp8_pair_q(_quant(v0, scale), _quant(v1, scale))


def _fp8_words(values, scale):
    return Vec.from_elements(
        [
            _fp8_pair(values[4 * w], values[4 * w + 1], scale)
            | (_fp8_pair(values[4 * w + 2], values[4 * w + 3], scale) << 16)
            for w in range_constexpr(len(values) // 4)
        ],
        fx.Uint32,
    )


_FAST_DIV_MIN = 2.0**-60
_FAST_DIV_MAX = 2.0**127


def _fast_div_ok(amax):
    return (amax < _FAST_DIV_MAX) & ((amax >= _FAST_DIV_MIN) | (amax == 0.0))


def _quant_fast(value, scale, inv, steps):
    q = value * inv
    for _ in range(steps):
        q = fx.math.fma(fx.math.fma(-q, scale, value), inv, q)
    return fx.minnumf(fx.maxnumf(q, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX))


def _quantizer(scale, steps=None):
    if steps is None:
        return lambda v: _quant(v, scale)
    inv = fx.Float32(1.0) / scale
    return lambda v: _quant_fast(v, scale, inv, steps)


def _fp8_word_q(q0, q1, q2, q3):
    lo = rocdl.cvt_pk_fp8_f32(T.i32, q0, q1, fx.Int32(0), False)
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q2, q3, lo, True))
    mag = packed & fx.Uint32(0x7F7F7F7F)
    keep = (mag + fx.Uint32(0x7F7F7F7F)) & fx.Uint32(0x80808080)
    return mag | (packed & keep)


SYS = 17
ERR_DECODE, ERR_SUM, ERR_ENTRY = 2, 4, 8
_EPOCH_BITS = (1 << 30) - 1
_LIMIT_SHIFT = 10
LIMIT_TICKS = 1 << _LIMIT_SHIFT
WORLDS = (2, 4, 8)


def _when(cond, fn, else_fn=None):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [], has_else=else_fn is not None, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        fn()
        scf.YieldOp([], loc=loc)
    if else_fn is not None:
        with ir.InsertionPoint(if_op.regions[1].blocks[0]):
            else_fn()
            scf.YieldOp([], loc=loc)


def _when_int(cond, fn):
    loc = ir.Location.unknown()
    if_op = scf.IfOp(_raw(cond), [fx.Int32.ir_type], has_else=True, loc=loc)
    with ir.InsertionPoint(if_op.regions[0].blocks[0]):
        scf.YieldOp([fx.Int32(fn()).ir_value()], loc=loc)
    with ir.InsertionPoint(if_op.regions[1].blocks[0]):
        scf.YieldOp([fx.Int32(0).ir_value()], loc=loc)
    return fx.Int32(if_op.results[0])


def _loop(lb, ub, step, fn):
    loc = ir.Location.unknown()
    for_op = scf.ForOp(fx.Int32(lb).ir_value(), fx.Int32(ub).ir_value(), fx.Int32(step).ir_value(), loc=loc)
    with ir.InsertionPoint(for_op.body):
        fn(fx.Int32(for_op.induction_variable))
        scf.YieldOp([], loc=loc)


def _loop_carry(lb, ub, step, init, fn):
    loc = ir.Location.unknown()
    for_op = scf.ForOp(
        fx.Int32(lb).ir_value(),
        fx.Int32(ub).ir_value(),
        fx.Int32(step).ir_value(),
        [fx.Int32(v).ir_value() for v in init],
        loc=loc,
    )
    with ir.InsertionPoint(for_op.body):
        state = [fx.Int32(v) for v in for_op.inner_iter_args]
        out = fn(fx.Int32(for_op.induction_variable), state)
        scf.YieldOp([fx.Int32(v).ir_value() for v in out], loc=loc)
    return [fx.Int32(v) for v in for_op.results]


def _ballot_any(cond):
    return fx.Int64(rocdl.ballot(T.i64, _raw(cond))) != fx.Int64(0)


def _spin(poll, limit, carry=0, cast=fx.Int32):
    loc = ir.Location.unknown()
    i32 = fx.Int32.ir_type
    n = carry + 1
    start = memrealtime()
    zero = fx.Int32(0).ir_value()
    loop = scf.WhileOp([i32] * n, [zero] * n, loc=loc)
    loop.regions[0].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    loop.regions[1].blocks.append(*([i32] * n), arg_locs=[loc] * n)
    after = loop.regions[1].blocks[0]
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        pending, values = poll() if carry else (poll(), [])
        elapsed = (memrealtime() - start) >> _LIMIT_SHIFT
        go = pending & (elapsed < fx.Int64(limit))
        scf.ConditionOp(
            _raw(go),
            [pending.select(fx.Int32(1), fx.Int32(0)).ir_value()]
            + [fx.Int32(v).ir_value() for v in values],
            loc=loc,
        )
    with ir.InsertionPoint(after):
        rocdl.s_sleep(2)
        scf.YieldOp(list(after.arguments), loc=loc)
    late = fx.Int32(loop.results[0]) != 0
    if not carry:
        return late
    return late, [cast(loop.results[i]) for i in range(1, n)]


def _report_timeout(cond, p_err, bit):
    _when(cond, lambda: atomic_or_global_at(_address(p_err), bit))


def _wave0_wait(poll, limit, err_rsrc, p_err, lane, wave, bit):
    def wave0():
        failed = fx.Int32(_load(err_rsrc, 0, 0, 1, aux=SYS)[0]) != 0
        late = _spin(poll, failed.select(fx.Int32(0), limit))
        _report_timeout(late & (lane == 0), p_err, bit)
        return fx.Int32(0)

    result = _when_int(wave == 0, wave0)
    gpu.barrier()
    return result


def _flag_peers(flags, words, at):
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    words = words()
    for p, f in enumerate(flags):
        _store(f, words, at(p), SYS)


def _peers_pending(own_flags, slot, want, lane, rank, WORLD):
    peer = (lane < WORLD) & (lane != rank)

    def pending():
        seen = fx.Int32(_load_if(own_flags, peer, (slot * WORLD + lane) * 4, 1, aux=SYS)[0])
        return _ballot_any(peer & (seen != want))

    return pending


def _ld64(rsrc, offset, aux=0):
    w = _load(rsrc, offset, 0, 2, aux=aux)
    return _pack64(fx.Uint32(_uniform(w[0])), fx.Uint32(_uniform(w[1])))


def _entry(tab, world, row, p):
    return _ld64(tab, (row * world + p) * 8)


def _f32_pairs(words):
    values = []
    for word in words:
        values.append((word << 16).bitcast(fx.Float32))
        values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
    return values


def _s_load(p, offset, count=1):
    ptr = rocdl.make_buffer_ptr(fxh._as_ptr(p, fx.Int32))
    return rocdl.s_buffer_load(ptr, offset, count=count)


def _keep(values, reg="s"):
    operands = [v.ir_value() for v in values]
    llvm.inline_asm(None, operands, "", ",".join([reg] * len(operands)), has_side_effects=True)


def _pick(values, idx):
    v = values[0]
    for s in range(1, len(values)):
        v = (idx == fx.Int32(s)).select(values[s], v)
    return v


def _home(token, M, WORLD):
    local = M >> (WORLD.bit_length() - 1)
    home = fx.Int32(0)
    for s in range(1, WORLD):
        home = home + (token >= local * s).select(fx.Int32(1), fx.Int32(0))
    return home


_SMALL_SCALE = 2.0**-64


def _lanes_per_row(chunks):
    lanes = 64
    while lanes > 4 and (chunks % lanes or chunks // lanes < 4):
        lanes //= 2
    return lanes


def _buffer_rsrc(ptr, nbytes):
    view = fx.make_view(fx.recast_iter(fx.Uint8, fxh._as_ptr(ptr)), fx.make_layout(1, 1))
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(fx.rocdl.make_buffer_tensor(view, max_size=False, num_records_bytes=nbytes)))


def _markstein(scale):
    y = 1.0 / scale

    def quotient(x):
        q = x * y
        q = fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))
        return fx.Float32(fx.fma(fx.fma(-q, scale, x), y, q))

    return quotient


def _vstore(rsrc, value, offset, aux=0):
    rocdl_dialect.RawPtrBufferStoreOp(
        _raw(value),
        rsrc,
        offset.ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(fx.Int32.ir_type, aux),
    )


def _pack_fp8x4(q):
    packed = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0), False)
    packed = fx.Uint32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], packed, True))
    low = packed & fx.Uint32(0x7F7F7F7F)
    return ((low + fx.Uint32(0x7F7F7F7F)) & packed) | low


def launcher(kernel, grid, block, extra=(), derived=None, attrs=None, packed_fp32=True):
    P, sig, derived = inspect.Parameter, kernel._sig.parameters, derived or {}
    names = [n for n, p in sig.items() if p.annotation is not fx.Constexpr]
    assert set(derived) <= set(names), (derived, names)
    params = [sig[n].replace(default=P.empty) for n in names if n not in derived]
    params += [P(n, P.POSITIONAL_OR_KEYWORD, annotation=fx.Int32) for n in extra]
    params.append(P("stream", P.POSITIONAL_OR_KEYWORD, annotation=fx.Stream))

    def value_attrs():
        va = dict(attrs or {})
        if not packed_fp32:
            va["llvm.target_features"] = ir.Attribute.parse('#llvm.target_features<["-packed-fp32-ops"]>')
        return va or None

    def launch(**a):
        for name, f in derived.items():
            a[name] = f(a)
        kernel(**{n: a[n] for n in names}, value_attrs=value_attrs()).launch(
            grid=grid(a), block=block, stream=a["stream"]
        )

    launch.__signature__ = inspect.Signature(params)
    launch = flyc.jit(launch)
    if not packed_fp32:
        launch.compile_hints["target_features"] = "-packed-fp32-ops"
    return launch


@flyc.jit
def sorted_blocks(M, task_num, TOPK, E):
    if M * TOPK <= E:
        task_num = M * TOPK
    return task_num


def compile_row_quant_fp8(cols, in_dtype="bf16"):
    assert cols % 64 == 0 and in_dtype == "bf16", (cols, in_dtype)
    esize, per_chunk = 2, 8
    chunks = cols // per_chunk
    lanes = _lanes_per_row(chunks)
    steps = chunks // lanes
    rows_per_block = 256 // lanes
    shuffles = [lanes >> (i + 1) for i in range(lanes.bit_length() - 1)]

    @flyc.kernel
    def row_quant_fp8(p_in: fx.Pointer, p_out: fx.Pointer, p_scale: fx.Pointer, rows: fx.Int32):
        tid = fx.Int32(gpu.thread_idx.x)
        sub = tid % lanes
        row = fx.Int32(gpu.block_idx.x) * rows_per_block + tid // lanes
        in_rsrc = _buffer_rsrc(p_in, fx.Int64(rows) * (cols * esize))
        out_rsrc = _buffer_rsrc(p_out, fx.Int64(rows) * cols)
        scale_rsrc = _buffer_rsrc(p_scale, fx.Int64(rows) * 4)
        in_base = row * (cols * esize) + sub * 16
        values = []
        for c in range_constexpr(steps):
            raw = Vec(
                rocdl_dialect.RawPtrBufferLoadOp(
                    ir.VectorType.get([4], fx.Int32.ir_type),
                    in_rsrc,
                    (in_base + c * (lanes * 16)).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=ir.IntegerAttr.get(fx.Int32.ir_type, 0),
                ).result
            ).bitcast(fx.Uint32)
            for j in range_constexpr(4):
                word = raw[j]
                values.append((word << 16).bitcast(fx.Float32))
                values.append((word & fx.Uint32(0xFFFF0000)).bitcast(fx.Float32))
        amax = abs(values[0])
        for j in range_constexpr(1, steps * per_chunk):
            amax = fx.maxnumf(amax, abs(values[j]))
        for i in range_constexpr(len(shuffles)):
            amax = fx.maxnumf(amax, amax.shuffle_xor(shuffles[i], 64))
        scale = amax / 240.0
        scale = (scale == 0.0).select(fx.Float32(1.0), scale)
        out_base = row * cols + sub * per_chunk
        _vstore(scale_rsrc, scale, (sub == 0).select(row * 4, fx.Int32(0x7FFFFFFF)))

        def emit(quotient):
            for c in range_constexpr(steps):
                dwords = []
                for w in range_constexpr(per_chunk // 4):
                    first = c * per_chunk + 4 * w
                    q = [quotient(values[first + i]) for i in range_constexpr(4)]
                    dwords.append(_pack_fp8x4(q))
                offset = out_base + c * (lanes * per_chunk)
                _vstore(out_rsrc, Vec.from_elements(dwords, fx.Uint32), offset)

        if scale >= fx.Float32(_SMALL_SCALE):
            emit(_markstein(scale))
        else:
            emit(lambda x: x / scale)

    return launcher(row_quant_fp8, lambda a: ((a["rows"] + rows_per_block - 1) // rows_per_block, 1, 1), (256, 1, 1))


def compile_shared_mid(*, I, KP, COLS, E, SWIGLU_LIMIT=0.0, ACT="swiglu", LANES=64):
    assert I % 8 == 0 and KP % 8 == 0 and KP >= I, f"unsupported I={I} KP={KP}"
    assert COLS >= 2 and LANES == 64, (COLS, LANES)
    PIECES = I // 8
    G = 64
    PER_LANE = (PIECES + G - 1) // G
    PAD = (KP - I) // 8
    PAD_PER_LANE = (PAD + G - 1) // G
    WAVES = 4
    ROWS = WAVES * (64 // G)
    HALF = I // 2
    act_clamp, act_fn = ACTS[ACT].clamp, ACTS[ACT].act

    @flyc.kernel(name=ACTS[ACT].kernel_name("a8w4_shared_mid", SWIGLU_LIMIT))
    def a8w4_shared_mid(p_in: fx.Pointer, p_ids: fx.Pointer, p_weight: fx.Pointer, p_q: fx.Pointer, p_scale: fx.Pointer,
                        p_loc: fx.Pointer, rows: fx.Int32, base: fx.Int32):
        tid = gpu.thread_idx.x
        lane_r = tid % G
        row = gpu.block_idx.x * ROWS + tid // G
        if row < rows:
            ids = fx.recast_iter(fx.Int32, fxh._as_ptr(p_ids))
            tws = fx.recast_iter(fx.Float32, fxh._as_ptr(p_weight))
            live = (ids[row * COLS] >= 0) & (ids[row * COLS + (COLS - 1)] == E)
            weight = live.select(tws[row * COLS + (COLS - 1)], fx.Float32(0.0))
            src = _global_ptr(p_in, fx.Uint32, 16) + fx.Int64(row) * I
            pieces, values = [], []
            for k in range_constexpr(PER_LANE):
                piece = lane_r + G * k
                if const_expr(G * (k + 1) > PIECES):
                    piece = (piece < PIECES).select(piece, fx.Int32(PIECES - 1))
                pieces.append(piece)
                gate_words = fx.ptr_load(src + piece * 4, result_type=Vec.make_type(4, fx.Uint32))
                up_words = fx.ptr_load(src + (HALF + piece * 4), result_type=Vec.make_type(4, fx.Uint32))
                for w in range_constexpr(4):
                    gw, uw = fx.Uint32(gate_words[w]), fx.Uint32(up_words[w])
                    halves = (((gw << 16), (uw << 16)), (gw & fx.Uint32(0xFFFF0000), uw & fx.Uint32(0xFFFF0000)))
                    for g_bits, u_bits in halves:
                        gate, up = act_clamp(g_bits.bitcast(fx.Float32), u_bits.bitcast(fx.Float32), SWIGLU_LIMIT)
                        h = act_fn(gate, up)
                        values.append(live.select(h, fx.Float32(0.0)))
            scale = _row_scale(_wave_max(_abs_max(values)))
            words = _fp8_words(values, scale)
            dst = _global_ptr(p_q, fx.Uint32, 8) + fx.Int64(row) * (KP // 4)
            for k in range_constexpr(PER_LANE):
                stored = Vec.from_elements([words[2 * k], words[2 * k + 1]], fx.Uint32)
                if const_expr(G * (k + 1) <= PIECES):
                    fx.ptr_store(stored, dst + pieces[k] * 2)
                else:
                    if lane_r + G * k < PIECES:
                        fx.ptr_store(stored, dst + pieces[k] * 2)
            for k in range_constexpr(PAD_PER_LANE):
                if lane_r + G * k < PAD:
                    fx.ptr_store(
                        Vec.from_elements([fx.Uint32(0), fx.Uint32(0)], fx.Uint32),
                        dst + (PIECES + lane_r + G * k) * 2,
                    )
            if lane_r == 0:
                scale_out = fx.make_view(fxh._as_ptr(p_scale, fx.Float32) + fx.Int64(row), fx.make_layout(1, 1))
                scale_out[0] = scale * weight
                loc_out = fx.make_view(
                    fxh._as_ptr(p_loc, fx.Int32) + fx.Int64(row * COLS + (COLS - 1)),
                    fx.make_layout(1, 1),
                )
                loc_out[0] = live.select(base + row, fx.Int32(-1))

    return launcher(a8w4_shared_mid, lambda a: ((a["rows"] + ROWS - 1) // ROWS, 1, 1), (64 * WAVES, 1, 1))
SDMA_CHUNK_SHIFT = 22
SDMA_CHUNK = 1 << SDMA_CHUNK_SHIFT


def _lds(address):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.Int32(address).ir_value())


def _lds_base(nbytes):
    storage = fx.SharedAllocator().allocate(fx.Array[fx.Int8, nbytes, 16]).peek()
    return fx.Int32(fx.ptrtoint(fx.get_iter(storage.view(fx.make_layout(nbytes, 1)))))


def _lds_store(address, words):
    words = list(words)
    value = (fx.Int32(words[0]) if len(words) == 1 else Vec.from_elements(words, fx.Uint32).bitcast(fx.Int32))
    llvm.store(value.ir_value(), _lds(address), alignment=4 * len(words))


def _lds_vec(address, n, elem=fx.Uint32):
    raw = fx.Float32 if elem is fx.Float32 else fx.Int32
    vec = Vec(llvm.load(ir.VectorType.get([n], raw.ir_type), _lds(address), alignment=4 * n))
    return vec if elem is raw else vec.bitcast(elem)


def _lds_word(address):
    return fx.Int32(llvm.load(fx.Int32.ir_type, _lds(address), alignment=4))


def _lds_put(address, value):
    llvm.store(fx.Int32(value).ir_value(), _lds(address), alignment=4)


def _lds_inc(address):
    return fx.Int32(
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp.add,
            _lds(address),
            fx.Int32(1).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        ).result
    )


SDMA_WORLDS = (4, 8)
CB_CHOICES = (128, 256)
CHB = 64
CHB_S = 32
XROWS_MAX = 768
AR_SENTINEL = 0x80808080


def ar_ptab_words(WORLD):
    return 4 * -(-2 * (WORLD - 1) // 4)


@dataclasses.dataclass(frozen=True)
class Spec:
    W: int
    H: int
    I: int
    E: int
    TOPK: int
    ACT: str = "swiglu"
    LIMIT: float = 0.0
    CUS: int = 304
    XCDS: int = 8

    @property
    def COLS(self):
        return self.TOPK + 1

    @property
    def HN(self):
        return self.H // self.W

    @property
    def NF(self):
        return self.I // 128

    @property
    def T(self):
        return self.I % 128

    @property
    def NG(self):
        return self.NF + (self.T > 0)

    @property
    def KBLK(self):
        return self.W * self.NF + (self.W // 2 if self.T else 0)

    @property
    def ROWB(self):
        return self.I + 4 * self.NG

    @property
    def SROWB(self):
        pieces = -(-self.ROWB // 16)
        return 16 * (pieces + 1 - pieces % 2)

    @property
    def AROWB(self):
        return self.I + 16

    @property
    def XROWS(self):
        return min(XROWS_MAX, SDMA_CHUNK // self.H // 64 * 64)

    @property
    def THREADS(self):
        return 64 * self.W


def premises(W, H, I, E, prefill):
    from .xfer import E_MAX

    return (
        (W in SDMA_WORLDS, f"world one of {SDMA_WORLDS}"),
        (I % 64 == 0 and (I % 128 == 0 or W % 2 == 0), "I a multiple of 64"),
        (H // W % 128 == 0, "H / world in 128-column blocks"),
        (not prefill or H % 512 == 0, "prefill: H a multiple of 512"),
        (not prefill or E <= E_MAX, f"prefill: at most xfer.E_MAX ({E_MAX}) experts"),
        (not prefill or 64 * H <= SDMA_CHUNK, "prefill: 64 rows of H bytes within SDMA_CHUNK"),
    )


def stream_premises(W, H, I):
    return ((I <= 1024, "stream: I at most 1024 (at most 8 workgroups of a 1 x 128 group a block)"),)


def device_premises(cus, xcds):
    return ((xcds in (1, 2, 4, 8) and cus % xcds == 0, "XCDs a power of two <= 8 dividing the CUs"),)
