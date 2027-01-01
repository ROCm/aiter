# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Building blocks of the gfx1250 sparse MLA kernels for the fp8_k3_mla_640 cache:
register variables, flow control, shared memory, the data mover and the matrix products.

These kernels fix the place of every instruction and hold nearly all vector registers,
so they work on raw addresses and on the ROCDL operations themselves.
"""

from __future__ import annotations

import math

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl.expr import as_ir_value, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..gfx1250_ops import tensor_load, tensor_store

RECORD = 640  # bytes: 512 of V and K, 64 of K, 64 for the scales
PITCH = 720  # of a record in shared memory: 16 bytes of padding behind every 128
SLOT = 32 * PITCH  # the records of a tile of 32 keys, or of 32 heads of Q


def vec_type(lanes, dtype):
    return ir.VectorType.get([lanes], dtype.ir_type)


class Reg:
    """A value that loops and branches may change, as a local variable in C.

    LLVM turns the stack slot into registers. The loops here change some hundred
    registers, most of them only in parts, and a slot that was never written stays
    undefined, which a value carried by scf cannot.
    """

    def __init__(self, ptr, wrap, ty):
        self._ptr, self._wrap, self._ty = ptr, wrap, ty

    @property
    def v(self):
        return self._wrap(llvm.LoadOp(self._ty, self._ptr).result)

    @v.setter
    def v(self, value):
        if isinstance(value, (int, float)):
            value = self._wrap(value)
        llvm.StoreOp(as_ir_value(value), self._ptr)

    def forget(self):
        """The old value is not used any more, so no register has to keep it."""
        llvm.StoreOp(llvm.UndefOp(self._ty).result, self._ptr)

    def put(self, i, value):
        """Change one element of a vector."""
        self.v = insert(self.v, i, value)


class Frame:
    """Makes the register variables of a kernel. Create it at the kernel's start: LLVM
    keeps only slots of the entry block in registers."""

    def __init__(self):
        self._entry = ir.InsertionPoint.current.block

    def reg(self, dtype, lanes=None, init=None):
        ty = dtype.ir_type if lanes is None else vec_type(lanes, dtype)
        with ir.InsertionPoint.at_block_begin(self._entry):
            one = as_ir_value(fx.Int32(1))
            ptr = llvm.AllocaOp(llvm.PointerType.get(address_space=5), one, ty).result
        reg = Reg(ptr, dtype if lanes is None else fx.Vector, ty)
        if init is not None:
            reg.v = init
        return reg

    def regs(self, *shape, dtype, lanes=None):
        """Nested lists of registers."""
        if not shape:
            return self.reg(dtype, lanes)
        return [
            self.regs(*shape[1:], dtype=dtype, lanes=lanes) for _ in range(shape[0])
        ]


def insert(vec, i, value):
    """*vec* with element *i* replaced."""
    return fx.Vector(
        vector.InsertOp(as_ir_value(value), as_ir_value(vec), [], [i]).result
    )


def when(cond, then, otherwise=None):
    """Run *then* or *otherwise*, two functions, at run time."""
    op = scf.IfOp(as_ir_value(cond), has_else=otherwise is not None)
    with ir.InsertionPoint(op.then_block):
        then()
        scf.YieldOp([])
    if otherwise is not None:
        with ir.InsertionPoint(op.else_block):
            otherwise()
            scf.YieldOp([])


def repeat_while(before, after=lambda: None):
    """Run *before*, leave the loop if it returns false, run *after*, and again."""
    op = scf.WhileOp([], [])
    first, second = (region.blocks.append() for region in op.regions)
    with ir.InsertionPoint(first):
        scf.ConditionOp(as_ir_value(before()), [])
    with ir.InsertionPoint(second):
        after()
        scf.YieldOp([])


def _asm(value, constraint):
    return llvm.inline_asm(
        as_ir_value(value).type,
        [as_ir_value(value)],
        "",
        f"={constraint},0",  # tied: an empty asm does not copy
        has_side_effects=True,
    )


def pin(value):
    """The value is computed here and not later, in vector registers."""
    return type(value)(_asm(value, "v"))


def pin_scalar(value):
    """The same in scalar registers. The compiler also forgets how it was computed."""
    return type(value)(_asm(value, "s"))


def settle(value):
    """``pin`` for a floating point value in any vector register. LLVM switches the
    register bank for an inline asm, also for an empty one, but not for these two."""
    raw = as_ir_value(value)
    raw = llvm.call_intrinsic(raw.type, "llvm.arithmetic.fence", [raw], [], [])
    llvm.call_intrinsic(None, "llvm.fake.use", [raw], [], [])
    return type(value)(raw)


def fence():
    """No instruction is scheduled across this place."""
    rocdl.sched_barrier(0)


def signal():
    """First half of a barrier: this wave's accesses to shared memory are done."""
    fence()
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    fence()


def wait():
    """Second half of a barrier: those of all waves are."""
    fence()
    rocdl.s_barrier_wait(-1)
    fence()


def wait_records(count):
    """At most *count* loads of the data mover of this wave are open."""
    rocdl.s_wait_tensorcnt(max(count, 0))


def uniform(value):
    return type(value)(rocdl.readfirstlane(as_ir_value(value).type, as_ir_value(value)))


def lane_of(value, i):
    """The value of lane *i*, for all lanes."""
    return type(value)(
        rocdl.readlane(as_ir_value(value).type, as_ir_value(value), as_ir_value(i))
    )


def ballot(cond):
    return fx.Uint32(rocdl.ballot(T.i32, as_ir_value(cond)))


def popcount(value):
    return fx.Int32(
        llvm.call_intrinsic(T.i32, "llvm.ctpop.i32", [as_ir_value(value)], [], [])
    )


def fresh_lane():
    """The lane number, computed again so that no register keeps it in between. All
    lanes are active everywhere in these kernels."""
    every = as_ir_value(pin_scalar(fx.Int32(-1)))
    return pin(fx.Int32(rocdl.mbcnt_lo(T.i32, every, as_ir_value(fx.Int32(0)))))


def _pointer(addr, space):
    ptr = llvm.PointerType.get(address_space=space)
    return llvm.IntToPtrOp(ptr, as_ir_value(addr)).result


def _load(addr, space, dtype, lanes, align):
    ty = dtype.ir_type if lanes is None else vec_type(lanes, dtype)
    value = llvm.LoadOp(ty, _pointer(addr, space), alignment=align).result
    return dtype(value) if lanes is None else fx.Vector(value)


def lds_load(addr, dtype, lanes=None):
    return _load(addr, 3, dtype, lanes, dtype.width // 8 * (lanes or 1))


def lds_store(addr, value):
    raw = as_ir_value(value)
    size = value.numel * value.dtype.width if isinstance(value, fx.Vector) else None
    align = (size or value.width) // 8
    llvm.StoreOp(raw, _pointer(addr, 3), alignment=align)


def lds_load_transposed(addr):
    """Eight bytes a lane, transposed over the lanes {b..b+3, b+8..b+11}."""
    ty = vec_type(2, fx.Int32)
    return fx.Vector(rocdl.ds_load_tr8_b64(ty, _pointer(addr, 3)))


def mem_load(base, index, dtype, lanes=None):
    """*lanes* consecutive words of an array of words, from element *index* on."""
    size = dtype.width // 8
    return _load(base + fx.Int64(index) * fx.Int64(size), 1, dtype, lanes, size)


def global_load(base, offset, dtype, lanes=None, imm=0, align=None, space=1):
    """*offset*: bytes of the lane, unsigned. *imm*: a constant. *base*: a scalar, so
    that the three are the address of one instruction."""
    size = dtype.width // 8 * (lanes or 1)
    addr = base + fx.Int64(fx.Uint32(offset)) + fx.Int64(imm)
    return _load(addr, space, dtype, lanes, align or size)


def global_store(base, offset, value, imm=0):
    """The address as in ``global_load``. *value*: a scalar, or a vector of words."""
    size = value.shape[0] * 4 if isinstance(value, fx.Vector) else value.width // 8
    addr = base + fx.Int64(fx.Uint32(offset)) + fx.Int64(imm)
    llvm.StoreOp(as_ir_value(value), _pointer(addr, 1), alignment=size)


def global_pointer(addr):
    """The bases are integers: a pointer for each tensor takes too many registers."""
    return _pointer(addr, 1)


def element(pointer, offset, imm):
    """*offset* and *imm* bytes behind a pointer. LLVM puts the accesses through one
    pointer in a clause, those to addresses that it cannot compare it does not."""
    base, offset = pointer, as_ir_value(fx.Int64(fx.Uint32(offset)))
    dynamic = -(1 << 31)  # marks an index that is a value
    p = llvm.GEPOp(base.type, base, [offset], [dynamic], T.i8, None).result
    return llvm.GEPOp(base.type, p, [], [imm], T.i8, None).result


def mem_store(base, index, value):
    size = value.width // 8
    addr = base + fx.Int64(index) * fx.Int64(size)
    llvm.StoreOp(as_ir_value(value), _pointer(addr, 1), alignment=size)


def output_buffer(ptr, num_bytes):
    """Descriptor of the output, for stores with an offset per lane."""
    return rocdl.make_buffer_rsrc(
        llvm.PointerType.get(address_space=8),
        _pointer(ptr, 1),
        as_ir_value(fx.Int16(0)),
        as_ir_value(fx.Int64(num_bytes)),
        as_ir_value(fx.Int32(0)),
    )


def buffer_store(rsrc, value, offset, row_offset):
    """16 bytes. *offset*: of the lane. *row_offset*: a scalar."""
    rocdl.raw_ptr_buffer_store(
        as_ir_value(value),
        rsrc,
        as_ir_value(offset),
        as_ir_value(row_offset),
        aux=ir.IntegerAttr.get(T.i32, 0),
    )


# ---- data mover ----

_PAD_16_BEHIND_128 = 1 << 20 | 4 << 22 | 3 << 25
_ONE_TENSOR = 1
_GATHER_32 = 0xC0000001 - (1 << 32)  # the rows come from a list of 32-bit numbers


def _words(values):
    return as_ir_value(fx.Vector.from_elements([fx.Int32(v) for v in values], fx.Int32))


def record_source(addr, num_rows):
    """Words of a descriptor for the address and the number of records behind it."""
    low, high = fx.Uint32(addr), fx.Uint32(addr >> fx.Uint64(32))
    high = (high & fx.Uint32(0x01FFFFFF)) | fx.Uint32(2 << 30)
    rows = fx.Uint32(num_rows)
    rows_high = (rows >> fx.Uint32(16)) | fx.Uint32(RECORD << 16)
    return low, high, rows << fx.Uint32(16), rows_high


def _load_records(kind, dst, source, stride, first, second):
    low, high, rows_low, rows_high = source
    size = RECORD << 16
    group1 = (_PAD_16_BEHIND_128, size, rows_low, rows_high, 8, stride, 1 << 16, 0)
    groups = [_words((kind, dst, low, high)), _words(group1)]
    if kind != _ONE_TENSOR:
        groups += [_words(first), _words(second)]
    tensor_load(*groups)


def gather_records(dst, source, first, second):
    """Load the eight records with the numbers *first* and *second* (4 words each)."""
    _load_records(_GATHER_32, dst, source, RECORD, first, second)


def load_records(dst, addr, stride=RECORD):
    """Load eight records, *stride* bytes apart."""
    source = record_source(addr, 8)
    _load_records(_ONE_TENSOR, dst, source, stride, (0,) * 4, (0,) * 4)


PAD_256, PAD_512 = (1 << 20 | p << 22 | 3 << 25 for p in (5, 6))


def load_rows(dst, addr, row_bytes, rows, stride, pad=0):
    """Load *rows* rows of *row_bytes*, *stride* bytes apart. *pad*: with ``PAD_256`` or
    ``PAD_512`` there are 16 bytes behind every 256 or 512 in shared memory."""
    low, high, rows_low, _ = record_source(addr, rows)
    rows_high = (fx.Uint32(rows) >> fx.Uint32(16)) | fx.Uint32(row_bytes << 16)
    group1 = (pad, row_bytes << 16, rows_low, rows_high, rows, stride, 1 << 16, 0)
    tensor_load(
        _words(uniform(fx.Int32(v)) for v in (_ONE_TENSOR, dst, low, high)),
        _words(uniform(fx.Int32(v)) for v in group1),
    )


def store_rows(src, addr, row_bytes, pitch, rows, stride):
    """Store *rows* rows, *pitch* bytes apart in shared memory, *stride* in memory."""
    low, high, _, _ = record_source(addr, rows)
    group1 = (0, row_bytes << 16, rows << 16, pitch << 16, rows, stride, 1 << 16, 0)
    tensor_store(_words((_ONE_TENSOR, src, low, high)), _words(group1))


# ---- matrix products ----


def product_qk(k, q, acc, k_scale, q_scale, upper):
    """16 heads x 16 keys, 64 dimensions at each side of the scales' byte *upper*."""
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            vec_type(8, fx.Float32),
            as_ir_value(k),
            as_ir_value(q),
            as_ir_value(acc),
            as_ir_value(k_scale),
            as_ir_value(q_scale),
            fmtA=0,
            fmtB=0,
            scaleAType=int(upper),
            scaleBType=int(upper),
        )
    )


def product_pv(v, p, acc):
    """16 columns of V x 16 heads, 32 keys, bf16."""
    ty = vec_type(8, fx.Float32)
    v, p, acc = (as_ir_value(x) for x in (v, p, acc))
    return fx.Vector(rocdl.wmma_f32_16x16x32_bf16(ty, v, p, acc).result)


# ---- a tile of 32 keys ----

P_PITCH = 80  # bytes of a head in the buffer of the probabilities


def greatest(a, b):
    return fx.Float32(fx.maxnumf(a, b))


def greatest4(x):
    return greatest(greatest(x[0], x[1]), greatest(x[2], x[3]))


def sum4(x):
    return (x[0] + x[1]) + (x[2] + x[3])


def pair_of(a, b, dtype=fx.Float32):
    return fx.Vector.from_elements([a, b], dtype)


class Tile:
    """The registers of a wave for a tile, and the steps between the matrix products.

    A wave has the scores of ``blocks`` x 16 heads for 16 of the 32 keys, and a quarter
    of the columns of the output for all keys and twice as many heads. It converts V in
    ``v_blocks`` buffers of 16 columns.
    """

    def __init__(
        self, frame, lds, wave, lane, blocks, v_blocks, at_p, at_sums, at_scales
    ):
        self.lds, self.blocks, self.v_blocks = lds, blocks, v_blocks
        f32, i32, bf16 = fx.Float32, fx.Int32, fx.BFloat16
        regs = frame.regs
        self.acc = regs(2 * blocks, 8, dtype=f32, lanes=8)
        self.q = regs(blocks, 5, dtype=i32, lanes=16)
        self.q_scale = regs(blocks, 3, dtype=i32)
        self.k, self.k_scale = regs(5, dtype=i32, lanes=16), regs(3, dtype=i32)
        self.s = regs(blocks, dtype=f32, lanes=8)
        self.prob = regs(blocks, 4, dtype=bf16, lanes=2)
        self.p = regs(2 * blocks, dtype=bf16, lanes=16)
        self.v8 = regs(8, 2, dtype=i32, lanes=2)
        self.v = regs(v_blocks, 8, dtype=bf16, lanes=2)
        self.v_scale = regs(2, 8, dtype=bf16, lanes=2)
        self.base = regs(blocks, dtype=f32)
        self.sums, self.last = (regs(blocks, dtype=f32, lanes=2) for _ in range(2))
        self.rounded, self.exact = (
            regs(blocks, 2, dtype=f32, lanes=2) for _ in range(2)
        )
        for e in range(8, 16):  # dimensions 576 to 639 do not exist
            for x in (self.k[4], *(q[4] for q in self.q)):
                x.put(e, i32(0))

        self.place(wave, lane, at_p, at_sums, at_scales)

    def place(self, wave, lane, at_p, at_sums, at_scales):
        """The addresses of this lane."""
        u32, lds, blocks = fx.Uint32, self.lds, self.blocks
        half_keys, half_heads = wave >> 1, wave & 1
        low, high = lane & 15, lane >> 4
        self.half_heads = half_heads
        self.first_key = half_keys * 16 + high * 8
        of_key = lds + u32((half_keys * 16 + low) * PITCH)
        self.k_at = of_key + u32(high * 16)
        self.k_scale_at = of_key + u32(RECORD + high * 4)
        key = high * 16 + (lane >> 3 & 1) * 4 + (lane & 3)
        self.v_at = lds + u32(key * PITCH + wave * 144 + (lane >> 2 & 1) * 8)
        head = half_heads * (16 * blocks) + low
        self.p_from = lds + u32(at_p + low * P_PITCH + high * 32)
        self.p_to = lds + u32(at_p + head * P_PITCH + self.first_key * 2)
        self.scale_from = lds + u32(at_scales + wave * 128 + high * 32)
        self.scale_to = lds + u32(
            at_scales + (half_heads * 4 + high * 2) * 64 + (half_keys * 16 + low) * 2
        )
        self.sum_to = lds + u32(at_sums + head * 32 + (half_keys * 2 + high) * 4)
        self.sum_from = lds + u32(at_sums + lane * 32)

    # ---- shared memory ----

    def load_k(self, at, i):
        """Piece *i* of 18."""
        c, j = divmod(i, 4)
        x = lds_load(at + fx.Uint32(c * 144 + j * 32), fx.Int32, 4)
        for e in range(4):
            self.k[c].put(j * 4 + e, x[e])

    def load_k_scale(self, at, j):
        self.k_scale[j].v = lds_load(at + fx.Uint32(j * 8), fx.Int32)

    def load_q(self, at, b, i):
        """Piece *i* of 18 of a block of heads, then the 3 scales."""
        if i < 18:
            c, j = divmod(i, 4)
            x = lds_load(at + fx.Uint32(c * 144 + j * 32), fx.Int32, 4)
            for e in range(4):
                self.q[b][c].put(j * 4 + e, x[e])

    def load_q_scale(self, at, b, j):
        self.q_scale[b][j].v = lds_load(at + fx.Uint32(j * 8), fx.Int32)

    def load_v(self, at, i):
        """Piece *i* of 16."""
        j, h = divmod(i, 2)
        at = at + fx.Uint32(j * 16 + h * 8 * PITCH)
        self.v8[j][h].v = lds_load_transposed(at)

    def load_v_scale(self, at, i):
        """Piece *i* of 4."""
        j, h = divmod(i, 2)
        x = lds_load(at + fx.Uint32(j * 64 + h * 16), fx.Int32, 4).bitcast(fx.BFloat16)
        for e in range(4):
            self.v_scale[j][h * 4 + e].v = pair_of(x[2 * e], x[2 * e + 1], fx.BFloat16)

    def load_p(self, at, i):
        """Piece *i* of 4 a block."""
        b, h = divmod(i, 2)
        at = at + fx.Uint32(b * 16 * P_PITCH + h * 16)
        x = lds_load(at, fx.Int32, 4).bitcast(fx.BFloat16)
        for e in range(8):
            self.p[b].put(h * 8 + e, x[e])

    def store_p(self, at, b):
        words = [self.prob[b][e].v.bitcast(fx.Int32)[0] for e in range(4)]
        words = fx.Vector.from_elements(words, fx.Int32)
        lds_store(at + fx.Uint32(b * 16 * P_PITCH), words)

    def v_scale_of(self, scales):
        """2^(e - 127) as bf16 for two blocks of 64 columns."""
        return (fx.Uint32(scales) & fx.Uint32(0x00FF00FF)) << fx.Uint32(7)

    def store_v_scale(self, at, pair):
        lds_store(at, fx.Int16(pair))
        lds_store(at + fx.Uint32(64), fx.Int16(pair >> fx.Uint32(16)))

    def loaded_v_scale(self):
        """Of the tile whose scales of K are in the registers."""
        first = (self.half_heads != 0).select(self.k_scale[1].v, self.k_scale[0].v)
        return self.v_scale_of(first)

    def store_loaded_v_scale(self, at):
        self.store_v_scale(at, self.loaded_v_scale())

    # ---- scores ----

    def qk(self, i, start=None):
        """*start*: the scores to begin with, else zero."""
        c, b = divmod(i, self.blocks)
        s = self.s[b]
        if start is None:
            start = fx.Vector.filled(8, 0.0, fx.Float32)
        k_scale, q_scale = self.k_scale[c // 2].v, self.q_scale[b][c // 2].v
        start = start if c == 0 else s.v
        s.v = product_qk(self.k[c].v, self.q[b][c].v, start, k_scale, q_scale, c % 2)

    def mask(self, keys):
        """Keys behind the end of the row."""
        for i in range(8):
            behind = self.first_key + i >= keys
            for s in self.s:
                s.put(i, behind.select(fx.Float32(-math.inf), s.v[i]))

    def tile_max(self, b):
        top, s = fx.Float32(-math.inf), self.s[b].v
        for e in range(8):
            top = greatest(top, s[e])
        return top

    def scale_scores(self, b, x, scale2, hold=False):
        s, minus = self.s[b], -self.base[b].v
        y = pair_of(s.v[2 * x], s.v[2 * x + 1])
        y = fmath.fma(y, scale2, pair_of(minus, minus))
        y = settle(y) if hold else y
        s.put(2 * x, y[0])
        s.put(2 * x + 1, y[1])

    def exponent(self, b, e, hold=False):
        s = self.s[b]
        y = fx.Float32(rocdl.exp2(T.f32, s.v[e].ir_value()))
        s.put(e, settle(y) if hold else y)

    def round_p(self, b, x):
        y = [fx.BFloat16(self.s[b].v[2 * x + e]) for e in range(2)]
        self.prob[b][x].v = settle(pair_of(*y, fx.BFloat16))

    # The output is normalized by the sum of its own rounded probabilities. The logsumexp
    # and the check for an overflow use the sum in fp32.
    def exact_pairs(self, b, h, hold=False):
        x = [self.s[b].v[4 * h + e] for e in range(4)]
        y = pair_of(x[0], x[1]) + pair_of(x[2], x[3])
        self.exact[b][h].v = settle(y) if hold else y

    def rounded_pair(self, b, h, e):
        x = self.prob[b][h + 2 * e].v
        self.rounded[b][h].put(e, settle(fx.Float32(x[0]) + fx.Float32(x[1])))

    def halve_sums(self, b, which, hold=False):
        x = (self.rounded, self.exact)[which][b]
        y = x[0].v + x[1].v
        x[0].v = settle(y) if hold else y

    def join_sums(self, b):
        x, y = self.rounded[b][0].v, self.exact[b][0].v
        self.last[b].v = pair_of(settle(x[0] + x[1]), settle(y[0] + y[1]))

    def add_sums(self, b, hold=False):
        y = self.sums[b].v + self.last[b].v
        self.sums[b].v = settle(y) if hold else y

    # ---- output ----

    def convert_v(self, j, part, hold=False):
        """Block *j* of 16 columns to bf16, then times the scale of the key."""
        v = self.v[j % self.v_blocks]
        if part == 0:
            for h in range(2):
                x = fx.Vector(
                    rocdl.cvt_scale_pk8_bf16_fp8(
                        T.bf16x8,
                        self.v8[j][h].v.ir_value(),
                        fx.Int32(0x7F).ir_value(),
                        0,
                    )
                )
                if hold:
                    x = settle(x)
                for i in range(4):
                    v[h * 4 + i].v = pair_of(x[2 * i], x[2 * i + 1], fx.BFloat16)
        else:
            for x in range(4 * (part - 1), 4 * part):
                v[x].v = settle(v[x].v * self.v_scale[j // 4][x].v)

    def pv(self, m, fresh=False):
        """*fresh*: a new sum."""
        j, i = divmod(m, 2 * self.blocks)
        halves = [x.v for x in self.v[j % self.v_blocks]]
        block = fx.Vector.from_elements(
            [h[e] for h in halves for e in range(2)], fx.BFloat16
        )
        acc = self.acc[i][j]
        start = fx.Vector.filled(8, 0.0, fx.Float32) if fresh else acc.v
        acc.v = product_pv(block, self.p[i].v, start)
