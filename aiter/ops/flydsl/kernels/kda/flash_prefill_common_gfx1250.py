# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the launches of the one-pass KDA prefill share (gfx1250, wave32): the plan of a
call, and operations on registers, LDS and tensor loads.

A state is kept in tiles: [column tile 8][k tile 8][lane 32] x 8 values of k, where
lane & 15 is the column and k = 16 * tile + 8 * (lane >> 4) + element. These are the
registers of the matrix products, so no step has to transpose it. 16-bit values stay in
vectors of i32 until a product takes them.
"""

import ctypes

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import as_ir_value, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..comm.transport import _global_ptr
from ..gemm_common_gfx1250 import _lds_ptr
from ..gfx1250_ops import other_half, tensor_load
from ..mega_moe_gfx1250.tdm_prims import tdm_group0, tdm_wait

WAVE = 32
CHUNK = 32  # rows
DIM = 128  # K and V of a state
MAX_BINS, MAX_PROMPTS = 21, 32  # of a plan
MAX_TOKENS = 8192
LOG2E = 1.4426950408889634
PITCH = 272  # of rows of 256 bytes in LDS, so that they lie on different banks

# Bytes for a head. Raw outputs of a chunk: O_A, then o_b, each [column tile 8]
# [row tile 2][lane 32] x 8 rows, fp16.
RAW_BYTES = 16384
# Start state of a segment, fp16 in tiles.
START_BYTES = DIM * DIM * 2
# Record of a segment: its map A, fp16 in tiles with a zero diagonal, the diagonal in
# fp32, then b in fp32, [column tile 8][k tile 8][half 2][lane 32] x 4: a store then
# fills whole cache lines.
MAP_B = START_BYTES + 512
RECORD_BYTES = MAP_B + DIM * DIM * 4


class Plan(ctypes.Structure):
    """The plan of a call: a table on the host, and in a kernel its last argument.

    The chunks of 32 rows of all prompts form one line, and every prompt starts a new
    chunk. The line is cut into bins of about the same length. A bin of a head is one
    workgroup. The part of prompt q in bin b is segment b + q. All loops, waits and
    barriers of the kernels follow from this table, never from the contents of memory.
    """

    _fields_ = (
        ("bins", ctypes.c_uint32),
        ("seqs", ctypes.c_uint32),
        # First chunk of every prompt | its first token << 16, then the ends
        ("seq", ctypes.c_uint32 * (MAX_PROMPTS + 1)),
        # First chunk of every bin, then the number of chunks
        ("first", ctypes.c_uint32 * (MAX_BINS + 1)),
        # First bin of every prompt | number of its bins << 16
        ("span", ctypes.c_uint32 * MAX_PROMPTS),
        # The prompts that are cut, their number first
        ("picks", ctypes.c_uint32),
        ("pick", ctypes.c_uint32 * MAX_PROMPTS),
    )

    # Launch argument, passed by value

    def __get_ir_types__(self):
        return [llvm.ArrayType.get(T.i32, ctypes.sizeof(self) // 4)]

    def __cache_signature__(self):
        return (type(self),)

    def __c_abi_spec__(self):
        def fill(plan, slot):
            ctypes.memmove(ctypes.byref(slot), ctypes.byref(plan), ctypes.sizeof(plan))

        return [(type(self), fill)]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        plan = cls()
        plan.value = values[0]
        return plan

    def __extract_to_ir_values__(self):
        return [self.value]

    # In a kernel

    def _place(self):
        """Offset of the table in the kernel arguments."""
        this, at = ir.BlockArgument(self.value), 0
        for i in range(this.arg_number):
            size = 8 if this.owner.arguments[i].type == T.i64 else 4
            at = -(-at // size) * size + size
        return at

    def word(self, field, index):
        """Word *index*, a uniform value, of *field*."""
        # FlyDSL has no pointer to the kernel arguments.
        ptr = llvm.PointerType.get(address_space=4)
        base = llvm.call_intrinsic(ptr, "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        more = self._place() + getattr(type(self), field).offset
        at = fx.Int64(fx.Uint32(index * fx.Int32(4) + fx.Int32(more)))
        at = llvm.getelementptr(ptr, base, [as_ir_value(at)], [-(1 << 31)], T.i8, 0)
        return fx.Int32(llvm.load(T.i32, at, alignment=4, invariant=True))

    def first_chunk(self, prompt):
        return self.word("seq", prompt) & fx.Int32(0xFFFF)

    def bins_of(self, prompt):
        """First bin of *prompt* and the number of its bins."""
        word = self.word("span", prompt)
        return word & fx.Int32(0xFFFF), shift_down(word, 16)

    @ASTRewriter.transform
    def bounds(self, dims, prompt):
        """First chunk, first token and end of the tokens of *prompt*."""
        first, end = fx.Int32(0), dims.tokens << fx.Int32(16)
        if dims.seqs > fx.Int32(1):
            first = self.word("seq", prompt)
            end = self.word("seq", prompt + fx.Int32(1))
        return first & fx.Int32(0xFFFF), shift_down(first, 16), shift_down(end, 16)

    @ASTRewriter.transform
    def bin_start(self, dims, b):
        """First chunk of bin *b*."""
        first = dims.cut(b)
        if dims.seqs > fx.Int32(1):
            first = self.word("first", b)
        return first

    # The prompt of a chunk as [number, first chunk, first token, and the ends of both].
    # It stays in registers, because a look into the plan costs a load.

    @ASTRewriter.transform
    def prompt_at(self, dims, chunk):
        zero = fx.Int32(0)
        prompt = [zero, zero, zero, dims.chunks, dims.tokens]
        if dims.seqs > fx.Int32(1):
            end = self.word("seq", fx.Int32(1))
            prompt = [zero, zero, zero, end & fx.Int32(0xFFFF), shift_down(end, 16)]
            prompt = self.forward(prompt, chunk)
        return prompt

    @ASTRewriter.transform
    def forward(self, prompt, chunk):
        """The prompt of a later chunk."""
        number, first, token, last, tokens = prompt
        while chunk >= last:
            number, first, token = number + fx.Int32(1), last, tokens
            end = self.word("seq", number + fx.Int32(1))
            last, tokens = end & fx.Int32(0xFFFF), shift_down(end, 16)
        return [number, first, token, last, tokens]


class Dims:
    """What a group needs first, in two words that are preloaded into registers. The
    first look into the plan takes 0.8 us, and with one prompt no group needs it."""

    def __init__(self, sizes, inverse):
        self.tokens = sizes & fx.Int32(0x3FFF)
        self.bins = shift_down(sizes, 14) & fx.Int32(63)
        self.seqs = shift_down(sizes, 20)
        self.chunks = shift_down(inverse, 21)
        self.inverse = inverse & fx.Int32((1 << 21) - 1)

    @staticmethod
    def of(plan):
        """The two words for *plan*."""
        chunks, tokens = plan.seq[plan.seqs] & 0xFFFF, plan.seq[plan.seqs] >> 16
        sizes = tokens | plan.bins << 14 | plan.seqs << 20
        inverse = -(-(1 << 20) // plan.bins) | chunks << 21
        return sizes, inverse - (inverse >> 31 << 32)

    def cut(self, b):
        """First chunk of bin *b* of a single prompt, b * chunks / bins rounded up. The
        product with the inverse is exact: a numerator is less than 2**20 / 21."""
        above = b * self.chunks + self.bins - fx.Int32(1)
        return shift_down(above * self.inverse, 20)


def in_groups_of_8(n):
    """*n* rounded up. The groups of a grid go to the 8 dies in turns, and every die has
    its own L2. So groups that read the same data stand a multiple of 8 apart."""
    return (n + 7) & ~7


# Registers


def nothing(n, dtype=fx.Int32):
    """Registers whose contents nobody reads. They stand for values behind their last use,
    where a loop or a branch would keep the old ones."""
    return fx.Vector(llvm.mlir_poison(T.vec(n, dtype.ir_type)), (n,), dtype)


def lane_here():
    """The number of the lane, made at this point of the program. Known before a loop, what
    follows from it would take registers in all of the loop."""
    # ``rocdl.mbcnt_lo`` has no side effects, so LLVM moves it in front of a loop.
    op = llvm.InlineAsmOp(
        res=T.i32,
        operands_=[],
        asm_string="v_mbcnt_lo_u32_b32 $0, -1, 0",
        constraints="=v",
        has_side_effects=True,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def shift_down(word, n):
    return fx.Int32(fx.Uint32(word) >> fx.Uint32(n))


def select(cond, a, b):
    return cond.select(a, b)


def zeros(n=8):
    return fx.Vector.filled((n,), 0.0, fx.Float32)


def join(a, b):
    """The elements of *a*, then those of *b*."""
    values = [v[i] for v in (a, b) for i in range(v.shape[0])]
    return fx.Vector.from_elements(values, a.dtype)


def halves(v):
    n = v.shape[0] // 2
    parts = [[v[i] for i in range(k, k + n)] for k in (0, n)]
    return [fx.Vector.from_elements(part, v.dtype) for part in parts]


def pair(low, high):
    return fx.Vector.from_elements([low, high], fx.Float32)


def widen_bf16(word, high_half):
    """Two bf16 in an i32 to two fp32. *high_half*: 0xffff0000 in a scalar register; as a
    literal it would be loaded again for every conversion."""
    low = (word << fx.Int32(16)).bitcast(fx.Float32)
    return pair(low, (word & high_half).bitcast(fx.Float32))


def widen_bf16_8(words, high_half):
    """Eight bf16 in four i32 to fp32."""
    pairs = [widen_bf16(words[i], high_half) for i in range(4)]
    return fx.Vector.from_elements([p[i] for p in pairs for i in (0, 1)], fx.Float32)


def pack_bf16(two):
    """Two fp32 to bf16 in an i32."""
    return two.to(fx.BFloat16).bitcast(fx.Int32)[0]


def pack_fp16(two):
    """Two fp32 to fp16 in an i32."""
    return two.to(fx.Float16).bitcast(fx.Int32)[0]


def to_fp16(eight):
    """Eight fp32 to fp16 in four i32."""
    return eight.to(fx.Float16).bitcast(fx.Int32)


def from_fp16(words):
    """fp16 in i32 to fp32."""
    return words.bitcast(fx.Float16).to(fx.Float32)


def product(a, b, acc, bf16=False, minus=False):
    """a b + acc, or a b - acc: 16 columns x 16 rows, 32 values of each in 8 i32."""
    # ``fx.mma_atom_call`` takes tensors, these are values in registers.
    kind = fx.BFloat16 if bf16 else fx.Float16
    op = rocdl.wmma_f32_16x16x32_bf16 if bf16 else rocdl.wmma_f32_16x16x32_f16
    ty = T.vec(8, T.f32)
    a, b = (as_ir_value(v.bitcast(kind)) for v in (a, b))
    more = {}
    if minus:
        # From FlyDSL, because the text of the attribute depends on its version.
        more["modC"] = rocdl._wmma_modc(1)
    return fx.Vector(op(ty, a, b, as_ir_value(acc), **more).result)


# FlyDSL's forms of these add code for denormal inputs or are exact divisions.


def exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, as_ir_value(x)))


def rcp(x):
    return fx.Float32(rocdl.rcp(T.f32, as_ir_value(x)))


def rsqrt(x):
    return fx.Float32(rocdl.rsq(T.f32, as_ir_value(x)))


def _tanh(x):
    return fx.Float32(rocdl.tanh(T.f32, as_ir_value(x)))


def other_half_f32(x):
    """The value of the same lane in the other 16 lanes."""
    return other_half(x.bitcast(fx.Int32)).bitcast(fx.Float32)


def gated(o, gate, weight, r):
    """o * r * weight * sigmoid(gate) for two columns, as bf16 in an i32. *r*: 1 / RMS
    of the row. sigmoid(g) = 0.5 + 0.5 * tanh(g / 2)."""
    half = gate * pair(fx.Float32(0.5), fx.Float32(0.5))
    th = pair(_tanh(half[0]), _tanh(half[1]))
    scale = r * fx.Float32(0.5)
    u = o * (weight * pair(scale, scale))
    return pack_bf16(fmath.fma(u, th, u))


def row_scale(o, eps):
    """1 / RMS of a row, whose 128 values are in *o* of this lane and of the one in the
    other half."""
    total = o[0] * o[0]
    for v in o[1:]:
        total = fmath.fma(v, v, total)
    low, high = halves(total)
    low, high = halves(low + high)
    two = low + high
    one = two[0] + two[1]
    one = one + other_half_f32(one)
    return rsqrt(one * fx.Float32(1.0 / DIM) + eps)


def norm_and_gate(o, gate, weights, eps, high_half):
    """The output of a row, 8 columns of bf16 in four i32 after the other. *o*, *gate* and
    *weights* of the norm: the 8 x 8 columns of a lane, the gate in bf16."""
    r = row_scale(o, eps)
    for values, words, weight in zip(o, gate, weights):
        g = widen_bf16_8(words, high_half)
        two = [
            gated(
                pair(values[e], values[e + 1]),
                pair(g[e], g[e + 1]),
                pair(weight[e], weight[e + 1]),
                r,
            )
            for e in range(0, 8, 2)
        ]
        yield fx.Vector.from_elements(two, fx.Int32)


# Memory


def load_global(at, more=0, n=4, dtype=fx.Int32):
    """*n* values at *more* bytes behind a byte address."""
    ptr = _global_ptr(at + fx.Int64(more), dtype.ir_type, n * dtype.width // 8)
    return fx.ptr_load(ptr, result_type=fx.Vector.make_type(n, dtype))


def store_global(at, value, more=0):
    align = value.shape[0] * value.dtype.width // 8
    fx.ptr_store(value, _global_ptr(at + fx.Int64(more), value.dtype.ir_type, align))


@ASTRewriter.transform
def store_rows(at, lines, side, live, row_bytes):
    """Every second row of a tile of 16, from row *side* on, if it is before row *live*.
    One address for all of them: a new one for every store would wait for the translation
    of the last one."""
    if live >= fx.Int32(16):
        for m, line in enumerate(const_expr(lines)):
            store_global(at, line, 2 * m * row_bytes)
    else:
        for m, line in enumerate(const_expr(lines)):
            if fx.Int32(2 * m) + side < live:
                store_global(at, line, 2 * m * row_bytes)


def far(offset):
    """A byte offset of a lane, less than 4 GB, for an address."""
    return fx.Int64(fx.Uint32(offset))


def lds_load(at, more=0, dtype=fx.Int32):
    """16 bytes of LDS."""
    ptr = _lds_ptr(at, more, dtype.ir_type, 16)
    return fx.ptr_load(ptr, result_type=fx.Vector.make_type(4, dtype))


def lds_store(at, value, more=0):
    fx.ptr_store(value, _lds_ptr(at, more, value.dtype.ir_type, 16))


def _pointer(at, space):
    ptr = llvm.PointerType.get(address_space=space)
    return llvm.IntToPtrOp(ptr, as_ir_value(at)).result


def lds_turned(at, more=0):
    """8 fp16 of a column in four i32. 8 lanes read 8 rows of 8 values and turn them."""
    # FlyDSL has no typed form of the turning loads.
    ptr = _pointer(at + fx.Int32(more), 3)
    value = rocdl.ds_load_tr16_b128(T.vec(8, T.i16), ptr)
    return fx.Vector(value).bitcast(fx.Int32)


def lds_image(at, more=0):
    """16 fp16 of the operand of a product in 8 i32: 8 of each half of an image, which are
    512 bytes apart."""
    return join(lds_load(at, more), lds_load(at, more + 512))


def lds_load_word(at, more=0, dtype=fx.Int32):
    return fx.ptr_load(_lds_ptr(at, more, dtype.ir_type, 4))


def lds_store_word(at, value, more=0):
    fx.ptr_store(value, _lds_ptr(at, more, type(value).ir_type, 4))


def turned_place(lane):
    """Where a lane reads for ``lds_turned``: the image has 8 rows a lane, the lanes of a
    group of 8 their columns."""
    side, low, block = lane >> fx.Int32(4), lane & fx.Int32(7), lane >> fx.Int32(3)
    row = side * fx.Int32(8) + low + (block & fx.Int32(1)) * fx.Int32(16)
    return row * fx.Int32(16)


def global_turned(at, more=0):
    """As ``lds_turned``, from memory."""
    value = rocdl.global_load_tr_b128(T.vec(8, T.i16), _pointer(at + fx.Int64(more), 1))
    return fx.Vector(value).bitcast(fx.Int32)


def prefetch(at, more=0):
    """The cache line at *at* goes to the L2."""
    # FlyDSL has no prefetch for a pointer. Read, low locality, data.
    llvm.intr_prefetch(_pointer(at + fx.Int64(more), 1), 0, 2, 1)


def rows_2d(lds, addr, row_bytes, rows, stride, live=None, padded=False):
    """Descriptor for *rows* rows, *stride* bytes apart in memory. The rows from *live* on
    become zeros without a fetch. *padded*: 16 bytes more after every 256 in LDS."""
    pad = (1 << 20) | (5 << 22) | (3 << 25) if padded else 0
    rows = fx.Int32(rows)
    live = rows if live is None else live
    group1 = [
        fx.Int32(pad),
        fx.Int32(row_bytes << 16),
        live << fx.Int32(16),
        fx.Int32(row_bytes << 16),
        rows,
        fx.Int32(stride),
        # The distance of the second dimension, which has one entry. The data mover
        # stops for a load of one row where it is zero.
        fx.Int32(1 << 16),
        fx.Int32(0),
    ]
    group1 = fx.Vector.from_elements(group1, fx.Int32).ir_value()
    return tdm_group0(lds, addr), group1


def load_rows(*args, **kwargs):
    """A tensor load of ``rows_2d``."""
    tensor_load(*rows_2d(*args, **kwargs))


@ASTRewriter.transform
def wait_loads(most, limit, step=1):
    """Until at most *most* tensor loads of the wave are under way, a runtime number,
    multiple of *step*. From *limit* on there is nothing to wait for."""
    for n in range_constexpr(0, limit, step):
        if most == fx.Int32(n):
            tdm_wait(n)


__all__ = [
    "CHUNK",
    "DIM",
    "LOG2E",
    "MAP_B",
    "MAX_BINS",
    "MAX_PROMPTS",
    "MAX_TOKENS",
    "PITCH",
    "RAW_BYTES",
    "RECORD_BYTES",
    "START_BYTES",
    "WAVE",
    "Dims",
    "Plan",
    "exp2",
    "far",
    "from_fp16",
    "global_turned",
    "halves",
    "in_groups_of_8",
    "join",
    "lane_here",
    "lds_image",
    "lds_load",
    "lds_load_word",
    "lds_store",
    "lds_store_word",
    "lds_turned",
    "load_global",
    "load_rows",
    "norm_and_gate",
    "nothing",
    "other_half_f32",
    "pack_bf16",
    "pack_fp16",
    "pair",
    "prefetch",
    "product",
    "rcp",
    "rsqrt",
    "shift_down",
    "store_global",
    "store_rows",
    "to_fp16",
    "turned_place",
    "wait_loads",
    "widen_bf16",
    "widen_bf16_8",
    "zeros",
]
