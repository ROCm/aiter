# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete nopost HIP-large mHC body/tail in stock FlyDSL 0.5.5.

The GPU entry exposes all 30 native fields in their original order and types.
The native bool enters as i1 and is selected to U8 inside the device record.
A device-local record reuses the unchanged r10 body. A workgroup owns a native
16-row tile; primary and distributed tail tiles share one launch.
Projection, BF16 collapse, both RMS paths, gates, Sinkhorn and MXFP8 outputs
are computed in this kernel. No native code object is loaded by this module.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, rocdl, scf
from flydsl.compiler.protocol import extract_to_ir_values
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

HIDDEN = 5120
BM = 16
WAVES = 8
THREADS = WAVES * 32
FIELDS = 32
MAX_ROWS = 16384
MAIN_FIELDS = (
    'residual', 'sublayer', 'post_mix', 'comb_mix', 'pre_mix', 'fn_packed',
    'tokens', 'split_arg', 'residual_out', 'post_out', 'comb_out',
    'layer_input', 'next_pre', 'hc_scale', 'hc_base', 'norm_weight',
    'partials', 'counters', 'hidden_arg', 'rms_eps', 'pre_eps',
    'sinkhorn_eps', 'post_mult', 'norm_eps', 'sinkhorn_repeat', 'tail_token0',
    'quant_out', 'quant_scale', 'scale_row_major', 'map_xcds',
)
MAIN_FIELD_KINDS = (
    'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer',
    'int32_t', 'int32_t', 'pointer', 'pointer', 'pointer', 'pointer',
    'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer',
    'int32_t', 'float', 'float', 'float', 'float', 'float', 'int32_t',
    'int32_t', 'pointer', 'pointer', 'uint8_t', 'int32_t',
)


def _field_types():
    types = {'pointer': ir.Type.parse('!llvm.ptr<1>'),
             'int32_t': T.i32, 'float': T.f32, 'uint8_t': T.i8}
    return [types[kind] for kind in MAIN_FIELD_KINDS]


class PackedMainMhc:
    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        assert len(values) == 1
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError('Device-only record; construct in the traced launcher')

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        position = MAIN_FIELDS.index(name)
        return llvm.ExtractValueOp(_field_types()[position], self.value, [position]).res


def _pack(values):
    assert len(values) == 30
    types = _field_types()
    record = ir.Type.parse('!llvm.struct<(' + ', '.join(map(str, types)) + ')>')
    value = llvm.UndefOp(record).res
    for position, (kind, field) in enumerate(zip(MAIN_FIELD_KINDS, values)):
        if kind == 'pointer':
            address = extract_to_ir_values(fx.Int64(fx.ptrtoint(field)))[0]
            raw = llvm.IntToPtrOp(types[position], address).res
        else:
            raw = extract_to_ir_values(field)[0]
        value = llvm.InsertValueOp(value, raw, [position]).res
    return PackedMainMhc(value)


def _address(record, name):
    return fx.Int64(llvm.PtrToIntOp(T.i64, record.field(name)).res)


def _view(address, element, shape, stride, alignment=16):
    pointer_type = fx.PointerType.get(element.ir_type,
        address_space=fx.AddressSpace.Global, alignment=alignment)
    return fx.Tensor(fx.make_view(fx.inttoptr(pointer_type, address),
                                 fx.make_layout(shape, stride)))


def _memory_join():
    llvm.inline_asm(None, [], '', '~{memory}', has_side_effects=True)


def _wait_lds():
    llvm.inline_asm(None, [], 's_wait_dscnt 0', '~{memory}', has_side_effects=True)


def _sleep():
    llvm.inline_asm(None, [], 's_sleep 1', '~{memory}', has_side_effects=True)


def _rcp(value):
    return fx.Float32(llvm.call_intrinsic(T.f32, 'llvm.amdgcn.rcp.f32',
                                        [value.ir_value()], [], []))


def _exp(value):
    return fx.exp2(value * fx.Float32(1.4426950408889634))


def _dpp(value, control):
    bits = value.bitcast(fx.Int32)
    result = rocdl.update_dpp(T.i32, llvm.mlir_undef(T.i32), bits.ir_value(),
                             control, 15, 15, False)
    return fx.Int32(result).bitcast(value.dtype)


def _xor(value, mask):
    return value.shuffle_xor(mask, 32)


def _fragment(pointer, address, spacing):
    first = fx.add_offset(pointer, address).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, address + spacing).load(T.vec(8, T.bf16))
    return first.shuffle(second, list(range(16)))


def _wmma(a, b, c):
    return fx.Vector(rocdl.wmma_f32_16x16x32_bf16_(
        T.vec(8, T.f32), a.ir_value(), b.ir_value(), c.ir_value()))


def _codes(values, exponent):
    result = llvm.call_intrinsic(T.vec(2, T.i32),
        'llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16',
        [values.ir_value(), (exponent << 23).bitcast(fx.Float32).ir_value()], [], [])
    return fx.Vector(result)


def _atomic_add(pointer, value):
    return fx.Int32(llvm.atomicrmw(llvm.AtomicBinOp.add, pointer.llvm_ptr,
        value.ir_value(), llvm.AtomicOrdering.monotonic, syncscope='agent', alignment=4))


def _atomic_load(pointer, element):
    return element(llvm.LoadOp(element.ir_type, pointer.llvm_ptr,
        ordering=llvm.AtomicOrdering.monotonic, syncscope='agent',
        alignment=element.width // 8, volatile_=True).result)


def _atomic_exchange64(pointer, value):
    return fx.Uint64(llvm.atomicrmw(llvm.AtomicBinOp.xchg, pointer.llvm_ptr,
        value.ir_value(), llvm.AtomicOrdering.monotonic, syncscope='agent', alignment=8))


def _atomic_cas64(pointer, expected, desired):
    result = llvm.cmpxchg(pointer.llvm_ptr, expected.ir_value(), desired.ir_value(),
        llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic,
        syncscope='agent', alignment=8)
    return fx.Uint64(llvm.ExtractValueOp(T.i64, result, [0]).res)


def _wait_arrival(pointer, old, splits):
    """Bounded native wait, expressed directly as stock055 scf.while."""
    loop = scf.WhileOp([T.i32, T.i32], [fx.Int32(0).ir_value(), fx.Int32(0).ir_value()])
    loop.regions[0].blocks.append(T.i32, T.i32)
    loop.regions[1].blocks.append(T.i32, T.i32)
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        spin = fx.Int32(loop.regions[0].blocks[0].arguments[0])
        value = _atomic_load(pointer, fx.Uint32)
        ready = ((value >> 8) != (fx.Uint32(old) >> 8)) | ((value & 255) == splits)
        again = (spin < 4096) & (~ready)
        scf.ConditionOp(again.ir_value(), [spin.ir_value(), ready.to(fx.Int32).ir_value()])
    with ir.InsertionPoint(loop.regions[1].blocks[0]):
        spin = fx.Int32(loop.regions[1].blocks[0].arguments[0])
        ready = fx.Int32(loop.regions[1].blocks[0].arguments[1])
        _sleep()
        scf.YieldOp([(spin + 1).ir_value(), ready.ir_value()])
    return fx.Int32(loop.results[1])


def _try_handoff(pointer, old, split):
    initial = _atomic_load(pointer, fx.Uint64)
    loop = scf.WhileOp([T.i64, T.i32], [initial.ir_value(), fx.Int32(0).ir_value()])
    loop.regions[0].blocks.append(T.i64, T.i32)
    loop.regions[1].blocks.append(T.i64, T.i32)
    with ir.InsertionPoint(loop.regions[0].blocks[0]):
        value = fx.Uint64(loop.regions[0].blocks[0].arguments[0])
        success = fx.Int32(loop.regions[0].blocks[0].arguments[1])
        again = (success == 0) & ((value >> 32) == fx.Uint64(fx.Uint32(old) >> 8))
        scf.ConditionOp(again.ir_value(), [value.ir_value(), success.ir_value()])
    with ir.InsertionPoint(loop.regions[1].blocks[0]):
        value = fx.Uint64(loop.regions[1].blocks[0].arguments[0])
        desired = value | (fx.Uint64(1) << fx.Uint64(split))
        found = _atomic_cas64(pointer, value, desired)
        success = (found == value).to(fx.Int32)
        scf.YieldOp([found.ir_value(), success.ir_value()])
    return fx.Int32(loop.results[1])


def _issue_residual(residual, arena, wave, stage, token0, col0, kc, stages):
    """Native [KC,16,4] descriptor, ISA10.11 Tables62--64."""
    slot_elems = 4 * BM * (kc + 8)
    address = fx.ptrtoint(fx.get_iter(residual)) + (
        fx.Int64(token0) * (4 * HIDDEN) + fx.Int64(col0)) * 2
    lds = fx.Int32(fx.ptrtoint(fx.get_iter(arena))) + (
        wave * stages + stage % stages) * slot_elems * 2
    interval, amount = tdm.compute_padding_encoding(kc, 8, 16)
    config = (1 << 16) | (1 << 20) | (interval << 22) | (amount << 25)
    g0 = fx.Vector.from_elements([fx.Int32(1), lds, fx.Int32(address),
        fx.Int32((address >> 32) & 0x1FFFFFF) | fx.Int32(-2147483648)], fx.Int32)
    g1 = fx.Vector.from_elements([fx.Int32(config), (HIDDEN - col0) << 16,
        fx.Int32(BM << 16), fx.Int32(kc << 16), fx.Int32(BM | (4 << 16)),
        fx.Int32(4 * HIDDEN), fx.Int32(HIDDEN << 16), fx.Int32(0)], fx.Int32)
    g2 = fx.Vector.from_elements([4, 0, 0, 0], fx.Int32)
    g3 = fx.Vector.filled(4, 0, fx.Int32)
    g4 = fx.Vector.filled(8, 0, fx.Int32)
    rocdl.tensor_load_to_lds(g0.ir_value(), g1.ir_value(), g2.ir_value(),
        g3.ir_value(), g4.ir_value(), cache_policy=ir.IntegerAttr.get(T.i32, 1))


@flyc.jit
def _lane_gates(total: fx.Tensor, scale: fx.Tensor, base: fx.Tensor,
                post: fx.Tensor, combination: fx.Tensor, next_pre: fx.Tensor,
                row: fx.Int32, token: fx.Int32, pre_eps: fx.Float32,
                sink_eps: fx.Float32, post_mult: fx.Float32):
    """Native one-lane-per-row gates, with balanced pair sums."""
    inverse = total[row, 24]
    before = []
    after = []
    matrix = []
    for j in range_constexpr(4):
        p = (total[row, j] * inverse) * scale[0] + base[j]
        q = (total[row, 4 + j] * inverse) * scale[1] + base[4 + j]
        before.append(_rcp(fx.Float32(1.0) + _exp(-p)) + pre_eps)
        after.append(post_mult * _rcp(fx.Float32(1.0) + _exp(-q)))
    fx.add_offset(fx.get_iter(next_pre), token * 4).store(
        fx.Vector.from_elements(before, fx.Float32))
    fx.add_offset(fx.get_iter(post), token * 4).store(
        fx.Vector.from_elements(after, fx.Float32))
    for h in range_constexpr(4):
        values = [(total[row, 8 + h * 4 + j] * inverse) * scale[2] + base[8 + h * 4 + j]
                  for j in range_constexpr(4)]
        peak = fx.max(fx.max(values[0], values[1]), fx.max(values[2], values[3]))
        values = [_exp(value - peak) for value in values]
        reciprocal = _rcp((values[0] + values[1]) + (values[2] + values[3]))
        matrix.extend([value * reciprocal + sink_eps for value in values])
    denominators = [_rcp((matrix[j] + matrix[4 + j]) +
                         (matrix[8 + j] + matrix[12 + j]) + sink_eps)
                    for j in range_constexpr(4)]
    matrix = [matrix[h * 4 + j] * denominators[j]
              for h in range_constexpr(4) for j in range_constexpr(4)]
    output_state = [value.ir_value() for value in matrix]
    for iteration, state in range(fx.Int32(1), fx.Int32(20), fx.Int32(1),
                                   init=output_state, unroll=1):
        matrix = [fx.Float32(value) for value in state]
        updated = []
        for h in range_constexpr(4):
            reciprocal = _rcp((matrix[h * 4] + matrix[h * 4 + 1]) +
                               (matrix[h * 4 + 2] + matrix[h * 4 + 3]) + sink_eps)
            updated.extend([matrix[h * 4 + j] * reciprocal for j in range_constexpr(4)])
        denominators = [_rcp((updated[j] + updated[4 + j]) +
                             (updated[8 + j] + updated[12 + j]) + sink_eps)
                        for j in range_constexpr(4)]
        matrix = [updated[h * 4 + j] * denominators[j]
                  for h in range_constexpr(4) for j in range_constexpr(4)]
        output_state = yield [value.ir_value() for value in matrix]
    for h in range_constexpr(4):
        fx.add_offset(fx.get_iter(combination), token * 16 + h * 4).store(
            fx.Vector.from_elements([fx.Float32(output_state[h * 4 + j])
                                     for j in range_constexpr(4)], fx.Float32))


@cache
def _build_tile(splits, kc, stages):
    assert splits in (1, 2, 4, 8, 16, 32)
    assert kc in (32, 64) and stages in (1, 2)
    hp = HIDDEN // splits
    assert hp % kc == 0
    xp = hp + 8
    slot_elems = 4 * BM * (kc + 8)
    ring_bytes = WAVES * stages * slot_elems * 2
    red_bytes = WAVES * BM * FIELDS * 4
    pool_bytes = max(ring_bytes, red_bytes + hp * 2)
    total_bytes = pool_bytes + BM * xp * 2
    rl = kc // 8
    rpi = 32 // rl
    passes = BM // rpi
    nstage = hp // kc
    weight_vecs = (hp + THREADS * 8 - 1) // (THREADS * 8)

    @flyc.jit
    def tile(record: PackedMainMhc, arena: fx.Tensor, token_block: fx.Int32,
             split: fx.Int32, token0: fx.Int32, local_rows: fx.Int32,
             row_origin: fx.Int32, counter_origin: fx.Int32):
        thread = fx.thread_idx.x
        lane = thread % 32
        wave = fx.Int32(fx.rocdl.wave_id())
        begin = split * hp
        token = token0 + row_origin
        residual = _view(_address(record, 'residual'), fx.BFloat16,
                         (MAX_ROWS, 4, HIDDEN), (4 * HIDDEN, HIDDEN, 1))
        packed = _view(_address(record, 'fn_packed'), fx.BFloat16,
                       (24 * 4 * HIDDEN * 2,), (1,))
        previous = _view(_address(record, 'pre_mix'), fx.Float32,
                         (MAX_ROWS, 4), (4, 1))
        weight = _view(_address(record, 'norm_weight'), fx.BFloat16, (HIDDEN,), (1,))
        output = _view(_address(record, 'layer_input'), fx.BFloat16,
                       (MAX_ROWS, HIDDEN), (HIDDEN, 1))
        quant = _view(_address(record, 'quant_out'), fx.Uint8,
                      (MAX_ROWS * HIDDEN,), (1,))
        scales = _view(_address(record, 'quant_scale'), fx.Uint8,
                       (MAX_ROWS * (HIDDEN // 32),), (1,))
        global_parts = _view(_address(record, 'partials'), fx.Float32,
                             (splits * MAX_ROWS * FIELDS,), (1,))
        counters = _view(_address(record, 'counters'), fx.Uint32,
                         (MAX_ROWS * 2,), (1,))
        post = _view(_address(record, 'post_out'), fx.Float32, (MAX_ROWS, 4), (4, 1))
        combination = _view(_address(record, 'comb_out'), fx.Float32,
                            (MAX_ROWS, 4, 4), (16, 4, 1))
        next_pre = _view(_address(record, 'next_pre'), fx.Float32,
                         (MAX_ROWS, 4), (4, 1))
        scale = _view(_address(record, 'hc_scale'), fx.Float32, (3,), (1,))
        base = _view(_address(record, 'hc_base'), fx.Float32, (24,), (1,))
        bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        i32 = fx.recast_iter(fx.Int32, fx.get_iter(arena))
        red = f32.view(fx.make_layout((WAVES, BM, FIELDS), (BM * FIELDS, FIELDS, 1)))
        staged = fx.add_offset(bf16, pool_bytes // 2).view(
            fx.make_layout((BM, xp), (xp, 1)))
        staged_weight = fx.add_offset(bf16, red_bytes // 2)
        total = fx.add_offset(f32, total_bytes // 4).view(
            fx.make_layout((BM, FIELDS), (FIELDS, 1)))
        flags = fx.add_offset(i32, (total_bytes + BM * FIELDS * 4) // 4)
        arow = lane // rl
        acol = (lane % rl) * 8
        pre = [fx.add_offset(fx.get_iter(previous), (token + arow + p * rpi) * 4)
                .load(T.vec(4, T.f32)) for p in range_constexpr(passes)]
        my_stages = fx.max(fx.Int32(0), (fx.Int32(nstage) - wave + WAVES - 1) // WAVES)
        for s in range_constexpr(stages):
            if s < my_stages:
                _issue_residual(residual, arena, wave, fx.Int32(s), token,
                                begin + (wave + s * WAVES) * kc, kc, stages)
        weight_registers = []
        for u in range_constexpr(weight_vecs):
            offset = thread * 8 + u * THREADS * 8
            value = fx.Vector.filled(8, 0.0, fx.BFloat16)
            if offset < hp:
                value = fx.add_offset(fx.get_iter(weight), begin + offset).load(T.vec(8, T.bf16))
            weight_registers.append(value)
        state_out = [fx.Vector.filled(8, 0.0, fx.Float32).ir_value(),
                     fx.Vector.filled(8, 0.0, fx.Float32).ir_value()] + [
                     fx.Float32(0.0).ir_value() for _ in range_constexpr(2 * passes)]
        for i, state in range(fx.Int32(0), my_stages, fx.Int32(1),
                               init=state_out, unroll=1):
            own_col = (wave + fx.Int32(i) * WAVES) * kc
            col0 = begin + own_col
            acc0, acc1 = fx.Vector(state[0]), fx.Vector(state[1])
            sq_r = [fx.Float32(state[2 + p]) for p in range_constexpr(passes)]
            sq_x = [fx.Float32(state[2 + passes + p]) for p in range_constexpr(passes)]
            fn = []
            for c in range_constexpr(kc // 32):
                per_stream = []
                for j in range_constexpr(4):
                    operands = []
                    for op in range_constexpr(3):
                        address = ((((col0 // 32 + c) * 4 + j) * 3 + op) * 64 + lane) * 8
                        operands.append(_fragment(fx.get_iter(packed), address, 256))
                    per_stream.append(operands)
                fn.append(per_stream)
            if fx.Int32(i) + stages <= my_stages:
                tdm.tensor_wait(stages - 1)
            else:
                tdm.tensor_wait(0)
            _memory_join()
            slot = fx.add_offset(bf16, (wave * stages + fx.Int32(i) % stages) * slot_elems)
            for p in range_constexpr(passes):
                row = arow + p * rpi
                r = [fx.add_offset(slot, (j * BM + row) * (kc + 8) + acol)
                     .load(T.vec(8, T.bf16)).to(fx.Float32) for j in range_constexpr(4)]
                folded = []
                for e in range_constexpr(8):
                    value = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        sq_r[p] = fx.fma(r[j][e], r[j][e], sq_r[p])
                        value = fx.fma(r[j][e], pre[p][j], value)
                    value = value.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                    rounded = value.to(fx.Float32)
                    sq_x[p] = fx.fma(rounded, rounded, sq_x[p])
                    folded.append(value)
                fx.add_offset(fx.get_iter(staged), row * xp + own_col + acol).store(
                    fx.Vector.from_elements(folded, fx.BFloat16))
            _memory_join()
            for c in range_constexpr(kc // 32):
                for j in range_constexpr(4):
                    address = (j * BM + lane % 16) * (kc + 8) + c * 32 + (lane // 16) * 8
                    b = _fragment(slot, address, 16)
                    acc0 = _wmma(fn[c][j][0], b, acc0)
                    acc0 = _wmma(fn[c][j][1], b, acc0)
                    acc1 = _wmma(fn[c][j][2], b, acc1)
            _wait_lds()
            _memory_join()
            if fx.Int32(i) + stages < my_stages:
                _issue_residual(residual, arena, wave, fx.Int32(i) + stages, token,
                    begin + (wave + (fx.Int32(i) + stages) * WAVES) * kc, kc, stages)
            state_out = yield [acc0.ir_value(), acc1.ir_value()] + [
                value.ir_value() for value in sq_r + sq_x]
        acc0, acc1 = fx.Vector(state_out[0]), fx.Vector(state_out[1])
        sq_r = [fx.Float32(state_out[2 + p]) for p in range_constexpr(passes)]
        sq_x = [fx.Float32(state_out[2 + passes + p]) for p in range_constexpr(passes)]
        tdm.tensor_wait(0)
        fx.gpu.barrier()
        for u in range_constexpr(weight_vecs):
            offset = thread * 8 + u * THREADS * 8
            if offset < hp:
                fx.add_offset(staged_weight, offset).store(weight_registers[u])
        for v in range_constexpr(8):
            red[wave, lane % 16, (lane // 16) * 8 + v] = acc0[v]
            value = acc1[v] + _xor(acc1[v], 16)
            if lane < 16:
                red[wave, lane % 16, 16 + v] = value
        for p in range_constexpr(passes):
            for off in range_constexpr(rl.bit_length() - 1):
                sq_r[p] = sq_r[p] + _xor(sq_r[p], 1 << off)
                sq_x[p] = sq_x[p] + _xor(sq_x[p], 1 << off)
            if lane % rl == 0:
                red[wave, arow + p * rpi, 24] = sq_r[p]
                red[wave, arow + p * rpi, 25] = sq_x[p]
        fx.gpu.barrier()
        for segment in range_constexpr(BM * FIELDS // THREADS):
            linear = thread + segment * THREADS
            row, field = linear // FIELDS, linear % FIELDS
            value = fx.Float32(0.0)
            if field < 26:
                for w in range_constexpr(WAVES):
                    value = value + red[w, row, field]
            total[row, field] = value
            if const_expr(splits > 1):
                pointer = fx.add_offset(fx.get_iter(global_parts),
                    (split * local_rows + token0 + row) * FIELDS + field)
                llvm.StoreOp(value.ir_value(), pointer.llvm_ptr,
                    ordering=llvm.AtomicOrdering.monotonic, syncscope='agent', alignment=4)
        retired = fx.Int32(0)
        if const_expr(splits > 1):
            counter = fx.add_offset(fx.get_iter(counters), counter_origin + token_block * 32)
            handoff = _view(_address(record, 'counters') +
                fx.Int64(counter_origin + token_block * 32 + 2) * 4, fx.Uint64, (1,), (1,), 8)
            handoff_ptr = fx.get_iter(handoff)
            fx.memory_fence(syncscope='workgroup', ordering=fx.AtomicOrdering.Release)
            fx.gpu.barrier()
            if thread == 0:
                old = _atomic_add(counter, fx.Int32(1))
                flags.store(old)
                fx.add_offset(flags, 2).store(fx.Int32(0))
                fx.add_offset(flags, 3).store(fx.Int32(0))
                if (old & 255) == splits - 1:
                    _atomic_add(counter, fx.Int32(256 - splits))
                    next_generation = (fx.Uint64(fx.Uint32(old) >> 8) + 1) & 0xFFFFFF
                    handed = _atomic_exchange64(handoff_ptr, next_generation << 32)
                    fx.add_offset(flags, 2).store(fx.Int32(handed))
            fx.gpu.barrier()
            old = flags.load(T.i32)
            if (old & 255) != splits - 1:
                if thread == 0:
                    ready = _wait_arrival(counter, old, splits)
                    fx.add_offset(flags, 1).store(ready)
                fx.gpu.barrier()
                if fx.add_offset(flags, 1).load(T.i32) == 0:
                    for handoff_index in range(thread * 8, fx.Int32(BM * hp), fx.Int32(THREADS * 8), unroll=1):
                        handoff_row = fx.Int32(handoff_index) // hp
                        handoff_col = fx.Int32(handoff_index) % hp
                        handoff_value = fx.add_offset(fx.get_iter(staged), handoff_row * xp + handoff_col).load(T.vec(8, T.bf16))
                        fx.add_offset(fx.get_iter(output), (token + handoff_row) * HIDDEN + begin + handoff_col).store(handoff_value)
                    fx.memory_fence(syncscope='agent', ordering=fx.AtomicOrdering.Release)
                    fx.gpu.barrier()
                    if thread == 0:
                        status = _try_handoff(handoff_ptr, old, split)
                        fx.add_offset(flags, 3).store(status)
                        if status != 0:
                            _atomic_add(fx.add_offset(counter, 1), fx.Int32(1))
                    fx.gpu.barrier()
            retired = fx.add_offset(flags, 3).load(T.i32)
        if retired == 0:
            if const_expr(splits > 1):
                fx.memory_fence(syncscope='workgroup', ordering=fx.AtomicOrdering.Acquire)
                if const_expr(splits >= 8):
                    # Keep norm rows on the first wave and gate rows on later waves.
                    # Each field retains the original split summation order.
                    if thread < BM:
                        own_rms_parts = []
                        for own_rms_split in range_constexpr(splits):
                            own_rms_pointer = fx.add_offset(fx.get_iter(global_parts),
                                (own_rms_split * local_rows + token0 + thread) * FIELDS + 25)
                            own_rms_parts.append(_atomic_load(own_rms_pointer, fx.Float32))
                        own_rms_value = fx.Float32(0.0)
                        for own_rms_split in range_constexpr(splits):
                            own_rms_value = own_rms_value + own_rms_parts[own_rms_split]
                        total[thread, 25] = own_rms_value
                    own_gate_rows = (fx.Int32(BM) - split + splits - 1) // splits
                    own_gate_index = fx.Int32(thread) - 32
                    if (own_gate_index >= 0) & (own_gate_index < own_gate_rows * 25):
                        own_gate_row = split + (own_gate_index // 25) * splits
                        own_gate_field = own_gate_index % 25
                        own_gate_parts = []
                        for own_gate_split in range_constexpr(splits):
                            own_gate_pointer = fx.add_offset(fx.get_iter(global_parts),
                                (own_gate_split * local_rows + token0 + own_gate_row) * FIELDS + own_gate_field)
                            own_gate_parts.append(_atomic_load(own_gate_pointer, fx.Float32))
                        own_gate_value = fx.Float32(0.0)
                        for own_gate_split in range_constexpr(splits):
                            own_gate_value = own_gate_value + own_gate_parts[own_gate_split]
                        total[own_gate_row, own_gate_field] = own_gate_value
                else:
                    # Preserve the accepted tail2/tail4 reductions byte for byte.
                    for segment in range_constexpr(BM * FIELDS // THREADS):
                        linear = thread + segment * THREADS
                        row, field = linear // FIELDS, linear % FIELDS
                        value = fx.Float32(0.0)
                        for s in range_constexpr(splits):
                            pointer = fx.add_offset(fx.get_iter(global_parts),
                                (s * local_rows + token0 + row) * FIELDS + field)
                            value = value + _atomic_load(pointer, fx.Float32)
                        total[row, field] = value

            fx.gpu.barrier()
            if thread < BM:
                total[thread, 24] = fx.rsqrt(total[thread, 24] * fx.Float32(1.0 / (4 * HIDDEN)) +
                                            fx.Float32(record.field('rms_eps')))
                total[thread, 25] = fx.rsqrt(total[thread, 25] * fx.Float32(1.0 / HIDDEN) +
                                            fx.Float32(record.field('norm_eps')))
            fx.gpu.barrier()
            gate_rows = (fx.Int32(BM) - split + splits - 1) // splits
            gate_threads = (gate_rows > 0).select(fx.Int32(32), fx.Int32(0))
            if thread < 32:
                gate_row = split + thread * splits
                if gate_row < BM:
                    _lane_gates(total, scale, base, post, combination, next_pre,
                        gate_row, token + gate_row, fx.Float32(record.field('pre_eps')),
                        fx.Float32(record.field('sinkhorn_eps')), fx.Float32(record.field('post_mult')))
            if thread >= gate_threads:
                # Native FROM_LDS U4 scheduling; four adjacent lanes form an MXFP8 group.
                nthr = THREADS - gate_threads
                for norm_index in range(thread - gate_threads, fx.Int32((hp // 8) * 4), nthr, unroll=1):
                    col_vec = fx.Int32(norm_index) % (hp // 8)
                    row4 = (fx.Int32(norm_index) // (hp // 8)) * 4
                    col = col_vec * 8
                    w = fx.add_offset(staged_weight, col).load(T.vec(8, T.bf16)).to(fx.Float32)
                    rounded, codes, exponents = [], [], []
                    for u in range_constexpr(4):
                        x = fx.add_offset(fx.get_iter(staged), (row4 + u) * xp + col)
                        x = x.load(T.vec(8, T.bf16)).to(fx.Float32)
                        inverse = total[row4 + u, 25]
                        values = (x * fx.Vector.filled(8, inverse, fx.Float32)) * w
                        out = values.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                        amax = fx.Float32(0.0)
                        for e in range_constexpr(8):
                            amax = fx.max(amax, fx.absf(values[e]))
                        amax = fx.max(amax.to(fx.BFloat16).to(fx.Float32), fx.Float32(1e-10))
                        amax = fx.max(amax, _dpp(amax, 0xB1))
                        amax = fx.max(amax, _dpp(amax, 0x4E))
                        bits = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                        exponent = fx.min(fx.max((bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254))
                        rounded.append(out)
                        codes.append(_codes(out, exponent))
                        exponents.append(exponent)
                    for u in range_constexpr(4):
                        fx.add_offset(fx.get_iter(output), (token + row4 + u) * HIDDEN + begin + col).store(rounded[u])
                    odd = col_vec & 1
                    for u in range_constexpr(0, 4, 2):
                        pair = []
                        for d in range_constexpr(2):
                            send = (odd != 0).select(codes[u][d], codes[u + 1][d])
                            receive = _dpp(send, 0xB1)
                            first = (odd != 0).select(receive, codes[u][d])
                            second = (odd != 0).select(codes[u + 1][d], receive)
                            pair.append((first, second))
                        word = fx.Vector.from_elements([pair[0][0], pair[1][0], pair[0][1], pair[1][1]], fx.Int32)
                        address = (token + row4 + u + odd) * HIDDEN + begin + col - odd * 8
                        fx.add_offset(fx.get_iter(quant), address).store(word.bitcast(fx.Uint8))
                    if const_expr((hp // 8) % 16 == 0 and hp % 128 == 0):
                        for u in range_constexpr(4):
                            exponent = exponents[u]
                            word = exponent | (_dpp(exponent, 0x104) << 8) | (
                                _dpp(exponent, 0x108) << 16) | (_dpp(exponent, 0x10C) << 24)
                            if col_vec % 16 == 0:
                                fx.add_offset(fx.get_iter(scales), (token + row4 + u) * (HIDDEN // 32) +
                                    (begin + col) // 32).store(fx.Vector.from_elements([word], fx.Int32).bitcast(fx.Uint8))
                    else:
                        if col_vec % 4 == 0:
                            for u in range_constexpr(4):
                                fx.add_offset(fx.get_iter(scales), (token + row4 + u) * (HIDDEN // 32) +
                                    (begin + col) // 32).store(exponents[u].to(fx.Uint8))
            fx.gpu.barrier()
            if const_expr(splits > 1):
                # Complete rare native handoff: last split normalizes retired columns.
                mask = fx.add_offset(flags, 2).load(T.i32)
                if mask != 0:
                    fx.memory_fence(syncscope='agent', ordering=fx.AtomicOrdering.Acquire)
                    if const_expr(splits >= 8):
                        # Native handoff needs the gates of all retired splits.
                        # Refresh the complete reduction before consuming their columns.
                        for refresh_segment in range_constexpr(BM * FIELDS // THREADS):
                            refresh_linear = thread + refresh_segment * THREADS
                            refresh_row = refresh_linear // FIELDS
                            refresh_field = refresh_linear % FIELDS
                            refresh_value = fx.Float32(0.0)
                            for refresh_split in range_constexpr(splits):
                                refresh_pointer = fx.add_offset(fx.get_iter(global_parts),
                                    (refresh_split * local_rows + token0 + refresh_row) * FIELDS + refresh_field)
                                refresh_value = refresh_value + _atomic_load(refresh_pointer, fx.Float32)
                            total[refresh_row, refresh_field] = refresh_value
                        fx.gpu.barrier()
                        if thread < BM:
                            total[thread, 24] = fx.rsqrt(total[thread, 24] * fx.Float32(1.0 / (4 * HIDDEN)) +
                                                        fx.Float32(record.field('rms_eps')))
                            total[thread, 25] = fx.rsqrt(total[thread, 25] * fx.Float32(1.0 / HIDDEN) +
                                                        fx.Float32(record.field('norm_eps')))
                        fx.gpu.barrier()
                    for s in range_constexpr(splits):
                        if (mask & (fx.Int32(1) << s)) != 0:
                            if thread < 32:
                                gate_row = fx.Int32(s) + thread * splits
                                if gate_row < BM:
                                    _lane_gates(total, scale, base, post, combination, next_pre,
                                        gate_row, token + gate_row, fx.Float32(record.field('pre_eps')),
                                        fx.Float32(record.field('sinkhorn_eps')), fx.Float32(record.field('post_mult')))
                            for retired_index in range(thread, fx.Int32(BM * hp // 32), fx.Int32(THREADS), unroll=1):
                                retired_row = fx.Int32(retired_index) // (hp // 32)
                                retired_col = (fx.Int32(retired_index) % (hp // 32)) * 32 + s * hp
                                retired_x = fx.add_offset(fx.get_iter(output), (token + retired_row) * HIDDEN + retired_col)
                                retired_x = retired_x.load(T.vec(32, T.bf16)).to(fx.Float32)
                                retired_weight = fx.add_offset(fx.get_iter(weight), retired_col).load(T.vec(32, T.bf16)).to(fx.Float32)
                                retired_values = (retired_x * fx.Vector.filled(32, total[retired_row, 25], fx.Float32)) * retired_weight
                                retired_out = retired_values.to(fx.BFloat16, rounding_mode=fx.arith.RoundingMode.to_nearest_even)
                                retired_amax = fx.Float32(1e-10)
                                for e in range_constexpr(32):
                                    retired_amax = fx.max(retired_amax, fx.absf(retired_out[e].to(fx.Float32)))
                                retired_bits = (retired_amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
                                retired_exponent = fx.min(fx.max((retired_bits + 0x7FFFFF) >> 23, fx.Int32(1)), fx.Int32(254))
                                fx.add_offset(fx.get_iter(output), (token + retired_row) * HIDDEN + retired_col).store(retired_out)
                                for part in range_constexpr(4):
                                    retired_fragment = retired_out.shuffle(retired_out, list(range(part * 8, part * 8 + 8)))
                                    retired_code = _codes(retired_fragment, retired_exponent).bitcast(fx.Uint8)
                                    fx.add_offset(fx.get_iter(quant), (token + retired_row) * HIDDEN + retired_col + part * 8).store(retired_code)
                                fx.add_offset(fx.get_iter(scales), (token + retired_row) * (HIDDEN // 32) + retired_col // 32).store(retired_exponent.to(fx.Uint8))

    return tile


@cache
def build_hip_large(device=0, tail_split=0):
    assert tail_split in (0, 2, 4, 8, 16, 32)
    primary = _build_tile(1, 64, 1)
    tail = _build_tile(tail_split, 32 if tail_split == 32 else 64,
                       2 if tail_split == 2 else 1) if tail_split else None
    lds_bytes = 239888

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(known_block_size=(THREADS, 1, 1))
    def mhc_hip_large_gpu30(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32, quant_out: fx.Pointer,
        quant_scale: fx.Pointer, scale_row_major: fx.Boolean, map_xcds: fx.Int32,
    ):
        record = _pack((residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out, post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base, norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out, quant_scale,
            scale_row_major.select(fx.Uint8(1), fx.Uint8(0)), map_xcds))
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(lds_bytes, 1))
        tokens = fx.Int32(record.field('tokens'))
        tail_token0 = fx.Int32(record.field('tail_token0'))
        block = fx.block_idx.x
        body_blocks = tail_token0 // BM
        if const_expr(tail_split == 0):
            primary(record, arena, block, fx.Int32(0), block * BM,
                     tokens, fx.Int32(0), fx.Int32(0))
        else:
            if block < body_blocks:
                primary(record, arena, block, fx.Int32(0), block * BM,
                         tail_token0, fx.Int32(0), fx.Int32(0))
            else:
                tail_block = block - body_blocks
                if const_expr(tail_split >= 8):
                    # Consecutive tail workgroups process token tiles of one K slice.
                    tail_token_blocks = (tokens - tail_token0) // BM
                    token_block = tail_block % tail_token_blocks
                    split = tail_block // tail_token_blocks
                else:
                    token_block, split = tail_block // tail_split, tail_block % tail_split
                tail(record, arena, token_block, split, token_block * BM,
                      tokens - tail_token0, tail_token0, body_blocks * 32)

    @flyc.jit
    def launch(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32, quant_out: fx.Pointer,
        quant_scale: fx.Pointer, scale_row_major: fx.Uint8, map_xcds: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(tail_split == 0):
            blocks = tokens // BM
        else:
            blocks = tail_token0 // BM + (tokens - tail_token0) // BM * tail_split
        mhc_hip_large_gpu30(residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed, tokens, split_arg, residual_out, post_out, comb_out, layer_input, next_pre, hc_scale, hc_base, norm_weight, partials, counters, hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps, sinkhorn_repeat, tail_token0, quant_out, quant_scale, scale_row_major != fx.Uint8(0), map_xcds).launch(
            grid=(blocks, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.main_logical_fields = 30
    launch.expected_main_physical_arg_count = 30
    launch.native_gpu_abi = 'explicit-HIP30/bool-i1'
    launch.expected_main_bool_parameter_type = 'i1'
    launch.expected_main_kernarg_bytes = 192
    launch.native_lds_bytes = lds_bytes
    launch.native_geometry = 'HIP_large/tile16/block256/fused-tail%d' % tail_split
    launch.tail_split = tail_split
    launch.complete_math = True
    return launch


@cache
def build_main_full_packed192(device, width=HIDDEN, repeats=20,
                              quantize=True, has_post=False, identity_pre=False,
                              native_hip=True, tail_split=0):
    """Legacy adapter name; the GPU entry always receives 30 explicit fields."""
    assert width == HIDDEN and repeats == 20
    assert quantize and not has_post and not identity_pre and native_hip
    return build_hip_large(device, tail_split)


# Explicit-GPU30 validation uses this name; the legacy factory remains compatible.
build_main_full_gpu30 = build_main_full_packed192
