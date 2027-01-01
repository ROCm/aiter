# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA decode step with external replay records for gfx1250 (wave32), 1 to 8 tokens a
request, 24 or 12 heads a rank: decays, causal convolution, replay of the accepted
tokens, the delta rule and the gated RMSNorm in one launch.

A block of 8 waves owns a head of a request, a wave 16 rows of its state S (128 x 128).
The critical path is short, because the block is serial code most of the time:

- the table of the request is loaded first, then what does not depend on it, then the
  inputs, and the state last;
- the accepted tokens are merged before they meet the state,
  S (a1 a2 .. a0) + sum e(j) (k(j) a(j+1) .. a0), so S is touched once for each of them;
- the later tokens do not touch the state,
  S(t-1) D k = S(0) (D k) + sum e(i) <k(i) D, k>, and only token 0 changes it;
- there is no branch for a token: all columns are computed, rows behind the last token
  repeat its input and are never stored.

Up to 5 columns the products of state and vectors are packed operations with sums over
the lanes, from 6 on matrix products of 16 vectors.

With many requests ``PLACES`` blocks work on several requests each. They keep what
belongs to the head, and load the inputs of the next request behind the current one.

The kernels fix the place of every load, store and wait and hold nearly all vector
registers, so they work on raw addresses and on the ROCDL operations themselves.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import as_ir_value, gpu, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..gemm_common_gfx1250 import prefetch_kernel_code
from ..gfx1250_ops import (
    fma_mix_f32_bf16_hi,
    fma_mix_f32_bf16_lo,
    row_xor,
    unlikely,
)
from ..kernels_common import LOG2E
from ..mla_gfx1250.sparse_mla_common import (
    PAD_256,
    PAD_512,
    Frame,
    element,
    fence,
    global_load,
    global_pointer,
    global_store,
    lane_of,
    lds_load,
    lds_store,
    load_rows,
    mem_load,
    pin,
    pin_scalar,
    repeat_while,
    signal,
    uniform,
    wait,
    when,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .flash_prefill_common_gfx1250 import (
    exp2,
    other_half_f32,
    pack_bf16,
    rcp,
    rsqrt,
)

K = 128
WAVES = 8
BLOCK = WAVES * 32
CLUSTER = 4  # blocks that start together
HEADS = (24, 12)
MAX_COLS = 8
PITCH = 272  # of rows of 256 bytes in shared memory: other banks for the next row
TILE_PITCH = 528  # of rows of 512 bytes
PLACES = 768  # blocks of a launch with many requests, three for each CU
ROUNDS = 4  # most requests of one of these blocks
MATRIX_COLS = 6  # from this number of columns on the matrix products are faster
LOWER_BOUND = -5.0  # of the logarithm of a decay
NORM_EPS = 1e-5

I32, U32, I64, F32 = fx.Int32, fx.Uint32, fx.Int64, fx.Float32
_ROW_SHARE, _QUAD = 0x150, 0x55  # controls of a lane permutation


# ---- values of a lane ----


def _f32s(*values):
    return fx.Vector.from_elements(list(values), F32)


def _half(v, i):
    """Elements 0 and 1 of a vector of four, or 2 and 3."""
    return _f32s(v[2 * i], v[2 * i + 1])


def _permute(x, control):
    """Lanes in another order, without a register for their numbers."""
    raw = as_ir_value(x.bitcast(I32))
    raw = rocdl.update_dpp(T.i32, raw, raw, control, 0xF, 0xF, True)
    return I32(raw).bitcast(F32)


def _of_token(x, t):
    """The value of lane *t* of each half of the lanes."""
    return _permute(x, _ROW_SHARE + t)


def _xor(x, n):
    return row_xor(x.bitcast(I32), n).bitcast(F32)


def _sum_lanes(x):
    x = x + other_half_f32(x)
    for n in (8, 4, 2, 1):
        x = x + _xor(x, n)
    return x


def _add_pairs(lane, n, a, b):
    """Two sums in one step: a + a(lane ^ n) where bit n of the lane is clear, else that
    of b."""
    odd = lane & n != 0
    return odd.select(b, a) + _xor(odd.select(a, b), n)


def _sigmoid(x):
    return rcp(F32(1.0) + exp2(x * F32(-LOG2E)))


def _round_bf16(x):
    """To bf16, ties to even, and back."""
    u = x.bitcast(U32)
    u = u + (U32(0x7FFF) + ((u >> U32(16)) & U32(1)))
    return (u & U32(0xFFFF0000)).bitcast(F32)


def _widen(words):
    """bf16 in i32, two in each, to f32."""
    out = []
    for i in range(words.shape[0]):
        word = U32(words[i])
        out += [(word << U32(16)).bitcast(F32), (word & U32(0xFFFF0000)).bitcast(F32)]
    return _f32s(*out)


def _mix(x, tap, y):
    """x tap + y for four bf16 in two i32: no register for the converted values."""
    ops = (fma_mix_f32_bf16_lo, fma_mix_f32_bf16_hi)
    return _f32s(*(ops[i & 1](x[i >> 1], tap[i], y[i]) for i in range(4)))


def _square_sum(v):
    """The squares of four values, in the order of the sum x + y + z + w."""
    total = fmath.fma(v[0], v[0], v[1] * v[1])
    for x in (v[2], v[3]):
        total = fmath.fma(x, x, total)
    return total


def _dot4(a, b):
    c = fmath.fma(_half(a, 1), _half(b, 1), _half(a, 0) * _half(b, 0))
    return c[0] + c[1]


def _splat(x, n=4):
    return _f32s(*[x] * n)


def _product_bf16(a, b, acc):
    """16 rows x 16 columns, 32 bf16 of each in two vectors of 4 i32."""
    a, b = (
        fx.Vector.from_elements([v[i] for v in x for i in range(4)], I32)
        .bitcast(fx.BFloat16)
        .ir_value()
        for x in (a, b)
    )
    ty = T.vec(8, T.f32)
    return fx.Vector(rocdl.wmma_f32_16x16x32_bf16(ty, a, b, as_ir_value(acc)).result)


def _product_f32(a, b, acc):
    """16 rows x 16 columns, 4 f32 of each: a lane has two."""
    ty = T.vec(8, T.f32)
    a, b = as_ir_value(a), as_ir_value(b)
    return fx.Vector(rocdl.wmma_f32_16x16x4_f32(ty, a, b, as_ir_value(acc)).result)


# ---- memory ----


def _plus(base, offset):
    """*offset*: unsigned bytes."""
    return base + I64(U32(offset))


def _use(*values):
    """The values exist here, and a load does not move behind the next branch."""
    for x in values:
        llvm.call_intrinsic(None, "llvm.fake.use", [as_ir_value(x)], [], [])


def _wait_translations():
    """Until the addresses of all accesses so far are translated."""
    # There is no ROCDL operation for it.
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="s_wait_xcnt 0",
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def _wait_tensor_loads(open_loads=0):
    rocdl.s_wait_tensorcnt(open_loads)


# ---- places in shared memory, in bytes ----


def _direct_places(cols, matrix):
    """Of a block with one head. Behind the first barrier the weights of the decays and
    their inputs give their place to later values."""
    n = SimpleNamespace(cols=cols, wfb=0, fa=128 * PITCH)
    n.fa_wave = cols * PITCH  # each wave loads its own copy of the inputs
    n.a = n.fa + WAVES * n.fa_wave
    n.q, n.k, n.v = (n.a + i * cols * 512 for i in (1, 2, 3))
    n.rec = n.v + cols * 512
    n.gate = n.rec + (cols - 1) * 1536
    n.norm = n.gate + cols * 256
    n.end = n.norm + 256
    n.kd_step = 512
    if matrix:
        n.state, n.state_pitch = 0, PITCH
        n.w = n.fa
        n.kd = n.w + 512
        n.dk, n.d_step = n.kd + (cols - 1) * 512, 528
        n.dq = n.dk + cols * n.d_step
        n.gram, n.gram_step = n.dk + 2 * cols * n.d_step, 32
        n.o, n.e = n.q, n.v
        n.end = max(n.end, n.dk + (cols + 8) * n.d_step)
    else:
        n.w, n.kd = 0, 512
        # Rows of the tokens from 1 on, so the first one lies in front.
        n.dk, n.d_step = n.kd + (cols - 1) * 512 - 512, 512
        n.dq = n.dk + (cols - 1) * 512
        n.gram, n.gram_step = n.dq + cols * 512, 64
        n.o = n.gram + cols * 64
        n.e = n.o + cols * 512
    n.tiles = (n.end + 255) & ~255  # of the state, where it goes through shared memory
    return n


class _Places(SimpleNamespace):
    """One behind the other."""

    end = 0

    def add(self, **sizes):
        for name, size in sizes.items():
            setattr(self, name, self.end)
            self.end += size


def _many_places(cols, through_lds):
    """Of a block that works on several requests. *x*: for each kind of vector the rows
    of the convolution, three of the history and the tokens."""
    n = _Places(cols=cols, x_step=(cols + 3) * 256)
    row = cols * 512
    inputs = {"x": 3 * n.x_step, "taps": 3 * 2048}
    if not through_lds:
        n.add(wfb=128 * PITCH, fa=cols * PITCH, **inputs)
        n.add(a=row, q=row, k=row, v=row, o=row, e=row, rec=(cols - 1) * 1536)
        n.add(gate=cols * 256, w=512, kd=(cols - 1) * 512)
        n.add(dk=(cols + 8) * TILE_PITCH, gram=(cols + 8) * 32, norm=256)
        n.add(table=ROUNDS * 48)
        n.state, n.state_pitch = n.wfb, PITCH  # the weights come again for each head
        n.kd_step, n.d_step = 512, TILE_PITCH
        n.dq = n.dk + cols * n.d_step
        return n
    n.add(state=128 * 512, **inputs, q=row, k=row, v=row, rec=(cols - 1) * 1536)
    n.add(errors=(cols - 1) * 512, gate=cols * 256, keys=(cols - 1) * 512)
    n.add(gram=cols * 64, norm=256, betas=ROUNDS * 32, table=ROUNDS * 48)
    n.add(a=ROUNDS * row)
    # The decays of all requests are made first. Until then the weights lie in the state
    # of the last waves, and their inputs where the results of the tokens go.
    n.wfb = n.x - 128 * PITCH
    if cols > 3:
        n.fa = n.errors
    else:
        n.add(fa=ROUNDS * cols * PITCH)
    # The products of the replay take the place of the records, those of the queries that
    # of the queries, and the outputs that of the decays.
    n.w, n.kd, n.kd_step = n.rec, n.rec + 512, 1536
    n.e, n.dk, n.d_step = n.errors - 512, n.keys - 512, 512  # no rows of token 0
    n.dq, n.gram_step = n.q, 64
    return n


def _tasks(cols):
    """The convolutions of the waves: 0 to 2 queries, 3 to 5 keys, 6 and 7 values. Four
    bits for each wave: kind, first token, number of tokens."""
    thirds = [(cols + 2 - i) // 3 for i in range(3)]
    halves = [(cols + 1) // 2, cols // 2]
    words = [0, 0, 0]
    for w in range(WAVES):
        kind, part, of = (w // 3, w % 3, thirds) if w < 6 else (2, w - 6, halves)
        for i, x in enumerate((kind, sum(of[:part]), of[part])):
            words[i] |= x << 4 * w
    return words


class _Sizes:
    """The two packed words with the sizes of a call, see ``pack_sizes``."""

    def __init__(self, counts, shape, heads, cols):
        counts, shape = U32(counts), U32(shape)
        width = heads * K
        field = lambda x, at, bits: I32(x >> U32(at) & U32((1 << bits) - 1))
        self.slots, self.record_rows = field(counts, 0, 16), field(counts, 16, 16)
        self.rec_tokens = field(shape, 3, 3) + 1
        self.tokens = field(shape, 6, 10) + 1
        pages = field(shape, 16, 16)
        dense = pages == 0
        self.width = width
        self.proj_step = (4 * width + K + heads + 15) // 16 * 16 * 2  # bytes
        self.state_step = pages * 2048 + dense.select(I32(width * K * 4), I32(0))
        history = (cols + 2) * 3 * width * 2
        self.history_step = pages * 2048 + dense.select(I32(history), I32(0))
        self.record_step = self.rec_tokens * (384 * 4)  # of a head


class _Request:
    """What ``_Block.plan`` says about a request, in registers."""

    numbers, flags = ("first", "tokens", "seed", "slot", "record"), ("ok", "keep")

    def __init__(self, frame):
        self._regs = {x: frame.reg(I32) for x in (*self.numbers, *self.flags)}
        self.clear()

    def clear(self):
        self._regs["ok"].v = I32(0)

    def set(self, r):
        for name in self.numbers:
            self._regs[name].v = getattr(r, name)
        for name in self.flags:
            self._regs[name].v = getattr(r, name).select(I32(1), I32(0))

    def get(self):
        r = {name: self._regs[name].v for name in self.numbers}
        return SimpleNamespace(
            **r, **{name: self._regs[name].v != 0 for name in self.flags}
        )


# ---- the steps of a head ----


class _Block:
    """Where a wave is, and the steps it does for a head of a request.

    Lane ``8 g + c`` of a wave has the rows ``4 g + q`` of its 16 rows of the state, and
    of them ``4`` columns from ``columns[b] / 4`` on: every load and store of the state
    then has four full lines.
    """

    def __init__(self, a, heads, cols, places, lds_bytes):
        self.a, self.heads, self.cols, self.at = a, heads, cols, places
        self.matrix = cols >= MATRIX_COLS
        self.by_half = self.matrix  # order of the columns of the state
        # With matrices wave 0 has products to do.
        self.merger = WAVES - 1 if self.matrix and cols < WAVES else 0
        self.sizes = _Sizes(a.counts, a.shape, heads, cols)
        self.width = heads * K
        self.frame = Frame()
        shared = fx.SharedAllocator(static=True).allocate(lds_bytes, alignment=256)
        self.lds = I32(fx.ptrtoint(shared._ptr))
        tid = I32(gpu.thread_id("x"))
        self.w, self.lane = uniform(tid >> 5), tid & 31
        block = U32(gpu.block_id("x"))
        self.block = I32(block)
        self.request, self.head = I32(block // U32(heads)), I32(block % U32(heads))
        self._lane, *self._scalars = (
            self.frame.reg(I32, init=x)
            for x in (self.lane, self.lds, self.w, self.head)
        )
        self.state = self.frame.regs(4, 4, dtype=F32, lanes=4)
        self.held = []  # addresses for ``release``
        self.clauses = False
        self._lane_parts()

    def _lane_parts(self):
        lane = self.lane
        self.low, self.half, self.g = lane & 15, lane >> 4, lane >> 3
        self.row16 = lane * 16  # 128 values in 32 lanes

    def again(self):
        """New values for the compiler. Without them it keeps about 100 addresses in
        registers over the loop."""
        self.lane = pin(self._lane.v)
        self.lds, self.w, self.head = (pin_scalar(x.v) for x in self._scalars)
        self._lane.v = self.lane
        for x, value in zip(self._scalars, (self.lds, self.w, self.head)):
            x.v = value
        self._lane_parts()

    def of_wave(self, word):
        return (U32(word) >> U32(self.w * 4)) & U32(15)

    def task(self):
        kinds, firsts, counts = (I32(self.of_wave(x)) for x in _tasks(self.cols))
        return kinds, firsts, counts

    def release(self, *values):
        """The addresses of the loads so far stay in their registers until here. They
        are read late: where a register gets another value before, the wave waits
        (s_wait_xcnt)."""
        _use(*self.held, *values)
        self.held = []

    # -- the table of a request

    def table(self, n):
        a, cols = self.a, self.cols

        def word(base):
            return global_load(base, n * 4, I32, space=4)

        slots = _plus(a.slots, n * (cols * 4))
        self.held.append(slots)
        slot = global_load(slots, fx.min(self.lane, I32(cols - 1)) * 4, I32)
        fence()
        at = pin_scalar(n * 4)
        self.held.append(at)
        span = global_load(a.starts, at, I32, 2, space=4, align=4)
        return SimpleNamespace(
            slot=slot,
            first=span[0],
            end=span[1],
            accepted=word(a.accepted),
            record=word(a.record_rows),
        )

    def tokens_of(self, first, end, hold=pin_scalar):
        """Rows of a request, 0 or less: none. *hold*: the compiler makes a vector
        instruction of two minima of scalars."""
        tokens = self.sizes.tokens
        count = fx.min(hold(fx.min(end - first, I32(self.cols))), tokens - first)
        return (U32(first) < U32(tokens)).select(count, I32(0))

    def plan(self, t):
        """What the table says, the same for all waves but ``keep``: this wave writes the
        record of its token."""
        z, cols, w, r = self.sizes, self.cols, self.w, SimpleNamespace()
        r.first, r.tokens = t.first, pin_scalar(self.tokens_of(t.first, t.end))
        r.seed = pin_scalar(fx.max(t.accepted, I32(1)) - 1)
        slot = ((t.slot > 0) & (t.slot < z.slots)).select(t.slot, I32(0))
        seed_slot = (r.seed < cols).select(lane_of(slot, r.seed & 7), I32(0))
        r.slot, own = lane_of(slot, I32(0)), lane_of(slot, w)
        r.ok = (r.slot > 0) & (seed_slot > 0) & (r.tokens > 0)
        r.keep = (w > 0) & (w < r.tokens) & (own > 0) & (w <= z.rec_tokens)
        r.record = pin_scalar(fx.min(fx.max(t.record, I32(0)), z.record_rows - 1))
        return r

    # -- addresses in memory

    def rows_of(self, r):
        """The projections of the first token."""
        return _plus(self.a.proj, r.first * self.sizes.proj_step)

    def history_of(self, r):
        step = I64(r.slot) * I64(self.sizes.history_step)
        return _plus(self.a.conv_state + step, self.head * (K * 2))

    def record_of(self, r):
        step = self.sizes.record_step
        rows = I64(r.record) * I64(step * self.heads)
        return _plus(self.a.records + rows, self.head * step)

    def state_of(self, r):
        step = I64(r.slot) * I64(self.sizes.state_step)
        return _plus(self.a.state + step, (self.head * K + self.w * 16) * (K * 4))

    # -- loads

    def load_weights(self):
        w = self.w
        addr = _plus(self.a.w_fb, (self.head * K + w * 16) * (K * 2))
        dst = self.lds + w * (16 * PITCH) + self.at.wfb
        load_rows(dst, addr, 256, 16, 256, PAD_256)

    def load_decay_inputs(self, r, dst):
        addr = self.rows_of(r) + I64(4 * self.width * 2)
        load_rows(dst, addr, 256, r.tokens, self.sizes.proj_step, PAD_256)

    def load_gates(self, r):
        addr = _plus(self.rows_of(r), self.head * (K * 2) + 3 * self.width * 2)
        dst = self.lds + self.at.gate
        load_rows(dst, addr, 256, r.tokens, self.sizes.proj_step)

    def load_norm(self):
        load_rows(self.lds + self.at.norm, self.a.norm, 256, 1, 256)

    def load_records(self, r):
        dst = self.lds + self.at.rec
        load_rows(dst, self.record_of(r), 1536, r.seed, 1536)

    def load_taps(self, kind):
        """The convolution weights of this wave, 128 for each of the four taps."""
        width = self.width * 4
        base = _plus(self.a.conv_w, kind * (4 * width) + self.head * (K * 4))
        self.held.append(base)
        return [global_load(base, self.row16, F32, 4, imm=i * width) for i in range(4)]

    def input_rows(self, r, first, count):
        """Numbers of the rows [three of history | tokens] of this wave, three more than
        its tokens. Behind the last one it is repeated."""
        last = pin_scalar(fx.min(first + count, r.tokens)) + 2
        rows = range((self.cols + 1) // 2 + 3)
        return [pin_scalar(fx.min(first + j, last)) for j in rows]

    def load_input_rows(self, r, kind, rows):
        width, step = self.width * 2, self.sizes.proj_step
        history = _plus(self.history_of(r), kind * width + r.seed * (3 * width))
        tokens = _plus(self.rows_of(r), kind * width + self.head * (K * 2))
        tokens = tokens - I64(3 * step)
        values = []
        for row in rows:
            old = row < 3
            at = row * old.select(I32(3 * width), I32(step))
            addr = _plus(old.select(history, tokens), at)
            self.held.append(addr)
            values.append(global_load(addr, self.lane * 8, I32, 2))
        return values

    def beta_address(self, r):
        """Of the gate of the update, lane t has that of token t."""
        base = _plus(self.rows_of(r), self.head * 2 + (4 * self.width + K) * 2)
        return base, fx.min(self.lane & 7, r.tokens - 1) * self.sizes.proj_step

    def beta(self, raw):
        return _sigmoid((U32(raw) << U32(16)).bitcast(F32))

    def bias(self):
        at = self.head * K + self.w * 16
        base = _plus(self.a.dt_bias, at * 4)
        self.held.append(base)
        return global_load(base, self.low * 4, F32)

    # -- before the first barrier

    def convolve(self, x, taps, kind, first, count):
        """Causal convolution, SiLU, and the norm of queries and keys. *x*: the rows of
        this wave with the three in front of them."""
        at = self.at
        to = (kind == 1).select(I32(at.k), I32(at.v))
        to = (kind == 0).select(I32(at.q), to) + self.lds + self.row16
        scale = (kind == 0).select(F32(0.08838834764831845), F32(1.0))  # 1 / sqrt(K)

        def token(j):
            y = _splat(F32(0.0))
            for i in range(4):
                y = _mix(x[j + i], taps[i], y)
            y = y * _f32s(*(_sigmoid(y[i]) for i in range(4)))
            out = self.frame.reg(F32, 4, init=y)

            def unit_length():
                total = _sum_lanes(_square_sum(y))
                out.v = y * _splat(rsqrt(total + F32(1e-6)) * scale)

            when(kind < 2, unit_length)
            lds_store(to + (first + j) * 512, out.v)

        for j in range((self.cols + 1) // 2):
            when(count > j, lambda j=j: token(j))

    def decay_operands(self, inputs, tokens):
        """Addresses of the operands: 16 rows, tokens 0 to 7 and from the middle on, and
        the weights of 16 columns."""
        low, half, middle = self.low, self.half * 16, (self.cols + 1) // 2
        row = fx.min((low & 7) + (low >> 3) * middle, tokens - 1)
        weights = self.lds + (self.w * 16 + low) * PITCH + self.at.wfb
        return inputs + row * PITCH + half, weights + half

    def load_operands(self, left, right, j):
        return [
            [lds_load(at + j * 64 + i, I32, 4) for i in (0, 32)] for at in (left, right)
        ]

    def decays(self, operands, a_log, bias, count, place):
        """exp(-5 sigmoid(..)) of 16 columns for the first *count* rows of a half of the
        product. *operands*, *place*: functions."""
        u = fx.Vector.filled((8,), 0.0, F32)
        for j in range(4):
            left, right = operands(j)
            u = _product_bf16(left, right, u)
        slope = exp2(a_log * F32(LOG2E)) * F32(-LOG2E)
        for t in range(count):
            x = exp2(slope * (_round_bf16(u[t]) + bias))
            x = exp2(F32(LOWER_BOUND * LOG2E) * rcp(F32(1.0) + x))
            lds_store(
                self.lds + place(t) * 512 + self.at.a + (self.w * 16 + self.low) * 4, x
            )

    def decays_of_head(self, inputs, tokens, a_log, bias, load=None):
        """One half of the lanes has the first tokens."""
        operands, middle = self.decay_operands(inputs, tokens), (self.cols + 1) // 2
        load = load or (lambda j: self.load_operands(*operands, j))
        # A row behind the last one repeats it, so both writers have the same value.
        place = lambda t: fx.min(self.half * middle + t, I32(self.cols - 1))
        self.decays(load, a_log, bias, middle, place)

    def decays_of_all(self, rounds, a_log, bias):
        """Two requests in a product."""
        low, cols, half = self.low, self.cols, self.half * 16
        weights = self.lds + (self.w * 16 + low) * PITCH + self.at.wfb + half

        def two(first):
            token = fx.min(low & 7, I32(cols - 1))
            row = token + ((low >> 3) + first) * cols
            inputs = self.lds + self.at.fa + row * PITCH + half
            load = lambda j: self.load_operands(inputs, weights, j)
            place = lambda t: (self.half + first) * cols + t
            self.decays(load, a_log, bias, cols, place)

        two(0)
        when(rounds > 2, lambda: two(2))

    def next_history(self, r, kind, first, count):
        """Places of the rows that this wave has for the next step: the two behind the
        history of now, then those of its tokens. And the number of its tokens."""
        width, tokens = self.width * 2, range((self.cols + 1) // 2)
        base, step = _plus(self.history_of(r), kind * width), 3 * width
        return (
            [pin_scalar(base), pin_scalar(base + I64(step))],
            [pin_scalar(_plus(base, (first + 2 + j) * step)) for j in tokens],
            pin_scalar(fx.min(count, r.tokens - first)),
        )

    def store_history(self, places, first, rows):
        """Each row once: where two waves store the same line, the second one waits for
        the end of the first store."""
        old, new, count = places
        offset = self.lane * 8

        def two():
            for place, x in zip(old, rows[1:3]):
                global_store(place, offset, x)

        def token(j):
            global_store(new[j], offset, rows[3 + j])
            if j + 1 < len(new):
                when(count > j + 1, lambda: token(j + 1))

        when(first == 0, two)
        when(count > 0, lambda: token(0))

    # -- between the barriers 1 and 2

    def merge_replay(self, r, decay_at):
        """One wave: the product of all decays, and the keys of the records times those
        behind them."""
        at, here = self.at, self.lds + self.row16
        d = self.frame.reg(F32, 4, init=lds_load(decay_at + self.row16, F32, 4))

        def merge(j):
            record = here + at.rec + j * 1536
            ra, rk = lds_load(record, F32, 4), lds_load(record + 512, F32, 4)
            lds_store(here + at.kd + j * at.kd_step, rk * d.v)
            d.v = d.v * ra

        for j in reversed(range(self.cols - 1)):
            when(r.seed > j, lambda j=j: merge(j))
        lds_store(here + at.w, d.v)

    def products(self, decay_at, beta):
        """Wave t: <k(i) a(i+1..t), k(t)> and the same with q(t) for the tokens i before
        it, and D k(t), D q(t) with D = a(1) .. a(t)."""
        at, cols, w, here = self.at, self.cols, self.w, self.lds + self.row16
        uq = lds_load(here + at.q + w * 512, F32, 4)
        uk = lds_load(here + at.k + w * 512, F32, 4)
        one, zero = _splat(F32(1.0)), F32(0.0)
        sums = [zero] * 16
        for i in reversed(range(0 if self.matrix else 1, cols)):
            key = lds_load(here + at.k + i * 512, F32, 4)
            if i > 0:
                a = lds_load(decay_at + self.row16 + i * 512, F32, 4)
                a = (w < i).select(one, a)
            sums[i], sums[8 + i] = _dot4(key, uk), _dot4(key, uq)
            if i > 0:
                uk, uq = uk * a, uq * a
        lds_store(here + at.dk + w * at.d_step, uk)
        lds_store(here + at.dq + w * at.d_step, uq)
        lane, out = self.lane, {}
        if self.matrix:
            factors = (-beta, -_xor(beta, 4))
        for i in range(4):  # lane & 3: the earlier token
            first = (i & 1) * 4
            if first >= cols:
                continue
            s = sums[4 * i : 4 * i + 4]
            pairs = [_add_pairs(lane, 1, *s[j : j + 2]) for j in (0, 2)]
            z = _add_pairs(lane, 2, *pairs)
            for n in (4, 8):
                z = z + _xor(z, n)
            z = z + other_half_f32(z)
            if self.matrix:  # exact zeros where the token is not earlier
                z = (lane + first < w + (i >> 1)).select(z * factors[i & 1], zero)
            out[i] = z

        def store():
            for i, z in out.items():
                if self.matrix:
                    to = (w + (i >> 1) * cols) * 32 + (i & 1) * 16
                else:
                    to = w * 64 + i * 16
                lds_store(self.lds + at.gram + to + lane * 4, z)

        when(lane < 4, store)

    # -- behind barrier 2

    def columns(self):
        """Place of the four pieces of a state row, in bytes."""
        lane = self.lane
        if not self.by_half:
            return [(lane ^ b << 3) * 16 for b in range(4)]
        return [((lane & 15 ^ (b & 1) << 3) + (b >> 1) * 16) * 16 for b in range(4)]

    def load_line(self, at, columns):
        """128 values in the order of the state."""
        return [lds_load(at + c, F32, 4) for c in columns]

    def state_offsets(self, columns):
        """The same in memory, for the first of the four rows of a lane."""
        return [self.g * 2048 + x for x in columns]

    def state_pieces(self, addr, columns):
        """The 16 registers of a lane and their places in memory."""
        offsets = self.state_offsets(columns)
        base = global_pointer(addr)
        for q in range(4):
            for b in range(4):
                if self.clauses:
                    place = element(base, offsets[b], q * 512)
                else:
                    place = global_pointer(addr + I64(U32(offsets[b])) + I64(q * 512))
                yield self.state[q][b], place

    def load_state(self, addr, columns):
        for s, place in self.state_pieces(addr, columns):
            raw = llvm.LoadOp(T.vec(4, T.f32), place, alignment=16).result
            s.v = fx.Vector(raw)

    def load_tile(self, tile, pitch, columns):
        for q in range(4):
            for b in range(4):
                place = tile + q * pitch + columns[b]
                self.state[q][b].v = lds_load(place, F32, 4)

    def store_state(self, addr, columns):
        for s, place in self.state_pieces(addr, columns):
            llvm.StoreOp(as_ir_value(s.v), place, alignment=16)

    def add_product(self, e, key):
        """S += e k^T for the four rows of a lane."""
        for q in range(4):
            for b in range(4):
                s = self.state[q][b]
                s.v = fmath.fma(_splat(e[q]), key[b], s.v)

    def replay(self, r, columns, behind_load=None):
        """S times the merged decays, then a product for each accepted token."""
        at, lds, cols = self.at, self.lds, self.cols
        rows = lds + (self.w * 16 + self.g * 4) * 4
        d = self.load_line(lds + at.w, columns)

        def load(j):
            key = self.load_line(lds + at.kd + j * at.kd_step, columns)
            e = lds_load(rows + at.rec + j * 1536 + 1024, F32, 4)
            _use(*key, e)
            return key, e

        coming = load(0) if cols > 1 else None
        for q in range(4):
            for b in range(4):
                s = self.state[q][b]
                s.v = s.v * d[b]
        if behind_load is not None:
            behind_load()

        def token(j, key, e):
            coming = load(j + 1) if j + 2 < cols else None
            self.add_product(e, key)
            if coming is not None:
                when(r.seed > j + 1, lambda: token(j + 1, *coming))

        if cols > 1:
            when(r.seed > 0, lambda: token(0, *coming))

    def dots(self, y):
        """S y: lane 8 g + c gets the value of row 4 g + (c & 3)."""
        s = [[x.v for x in row] for row in self.state]
        sums = [_half(s[q][0], 0) * _half(y[0], 0) for q in range(4)]
        for b in range(4):
            for i in range(2):
                if b + i > 0:
                    sums = [
                        fmath.fma(_half(s[q][b], i), _half(y[b], i), sums[q])
                        for q in range(4)
                    ]
        x = [v[0] + v[1] for v in sums]
        lane = self.lane
        pairs = [_add_pairs(lane, 1, *x[j : j + 2]) for j in (0, 2)]
        u = _add_pairs(lane, 2, *pairs)
        return u + _xor(u, 4)

    def update_with_sums(self, columns, beta, outputs, early=None, save=None):
        """Token 0, then the later ones with the state behind it. Lanes c and c + 4 have
        the same row, one of them writes."""
        at, lds, cols, lane = self.at, self.lds, self.cols, self.lane
        row = (self.w * 16 + self.g * 4 + (lane & 3)) * 4
        writes = (lane & 4) == 0
        key = self.load_line(lds + at.k, columns)
        e = lds_load(lds + at.v + row, F32) - self.dots(key)
        e = e * _of_token(beta, 0)
        self.add_product([_permute(e, _QUAD * q) for q in range(4)], key)
        o = _round_bf16(self.dots(self.load_line(lds + at.q, columns)))
        when(writes, lambda: lds_store(outputs + row, o))
        if early is not None:

            def save_now():
                fence()
                save()
                fence()

            when(early, save_now)
        if cols == 1:
            return
        sk, sq, v, gram = ({} for _ in range(4))
        for t in range(1, cols):
            sk[t] = self.dots(self.load_line(lds + at.dk + t * at.d_step, columns))
            sq[t] = self.dots(self.load_line(lds + at.dq + t * at.d_step, columns))
        for t in range(1, cols):
            v[t] = lds_load(lds + at.v + t * 512 + row, F32)
            gram[t] = lds_load(lds + at.gram + t * at.gram_step + self.low * 4, F32)
        errors, outs = {}, {}

        def add(total, factor, error, fused):
            # The HIP kernel rounds some products, here are the same bits.
            if fused:
                return fmath.fma(factor, error, total)
            return total + factor * error

        for t in range(1, cols):
            x, y = sk[t], sq[t]
            for i in range(1, t):
                x = add(x, _of_token(gram[t], i), errors[i], t < 4)
            errors[t] = (v[t] - x) * _of_token(beta, t)
            for i in range(1, t + 1):
                y = add(y, _of_token(gram[t], 8 + i), errors[i], cols == 2)
            outs[t] = _round_bf16(y)

        def store():
            for t in range(1, cols):
                lds_store(lds + at.e + t * 512 + row, errors[t])
                lds_store(outputs + t * 512 + row, outs[t])

        when(writes, store)

    def update_with_matrices(self, r, columns, beta):
        """All tokens at once: the state times keys and queries. Lane & 15 is the column,
        the key of token c or the query of token c - 8. Then the triangular system
        e(t) = b(t) (v(t) - Pk(t) - sum e(i) G(t, i)), o(t) = Pq(t) + sum e(i) H(t, i).
        """
        at, lds, cols = self.at, self.lds, self.cols
        c, token, w = self.low, self.lane & 7, self.w
        is_key = c < 8
        column = is_key.select(c, c + (cols - 8))
        side = self.half * 16
        rows = lds + at.state + (w * 16 + self.g * 4) * at.state_pitch
        left = lds + at.state + (w * 16 + c) * at.state_pitch + side
        right = lds + at.dk + column * at.d_step + side
        acc = [fx.Vector.filled((8,), 0.0, F32) for _ in range(2)]
        pieces = None

        def products():
            for a, b in pieces:
                for i in range(2):
                    acc[i] = _product_f32(_half(a, i), _half(b, i), acc[i])

        for u in range(2):  # 64 columns at a time
            for q in range(4):
                for i in range(2):
                    to = rows + q * at.state_pitch + (c ^ i << 3) * 16
                    lds_store(to, self.state[q][2 * u + i].v)
            for k in range(4):
                coming = []
                for m in (0, 1):
                    piece = (k * 2 + m) * 32
                    a = lds_load(left + piece, F32, 4)
                    b = lds_load(right + u * 256 + piece, F32, 4)
                    coming.append((a, b))
                fence()
                if pieces is not None:
                    products()
                pieces = coming
        products()
        values = lds + at.v + fx.min(token, I32(cols - 1)) * 512
        values = values + (w * 16 + self.half * 8) * 4
        v = [lds_load(values + i, F32, 4) for i in (0, 16)]
        grams = lds + at.gram + column * 32
        factors = [lds_load(grams + i, F32, 4) for i in (0, 16)]
        zero = F32(0.0)
        # The queries with the other sign, so that both have the same update.
        y = [
            is_key.select(v[i >> 2][i & 3], zero) - (acc[0][i] + acc[1][i])
            for i in range(8)
        ]
        y = self.frame.reg(F32, 8, init=_f32s(*y))

        def solve(t):
            f = factors[t >> 2][t & 3]
            x = y.v
            x = [fmath.fma(_of_token(x[i], t), f, x[i]) for i in range(8)]
            y.v = _f32s(*x)
            if t + 1 < cols:
                when(r.tokens > t + 1, lambda: solve(t + 1))

        solve(0)
        y = y.v * _splat(is_key.select(beta, F32(-1.0)), 8)

        def store():
            to = is_key.select(I32(at.e), I32(at.o)) + lds + token * 512
            to = to + (w * 16 + self.half * 8) * 4
            for i in (0, 4):
                lds_store(to + i * 4, _f32s(*(y[i + j] for j in range(4))))

        when(token < cols, store)
        key = self.load_line(lds + at.k, columns)
        odd = (self.g & 1) != 0
        e = [odd.select(_of_token(y[4 + q], 0), _of_token(y[q], 0)) for q in range(4)]
        self.add_product(e, key)

    # -- the end

    def emit(self, r, outputs, rounded, cond=None):
        """If *cond*: the outputs of the request."""
        a, w = self.a, self.w
        row = _plus(a.out, (r.first + w) * (self.width * 2) + self.head * (K * 2))
        record = self.token_record(r)
        data = self.frame.reg(I32, 2), self.frame.reg(F32, 4)
        for x in data:
            x.forget()
        has_token = w < r.tokens if cond is None else cond & (w < r.tokens)
        when(has_token, lambda: self.emit_token(r, row, record, outputs, rounded, data))
        self.held += [row, record, *(x.v for x in data)]

    def emit_token(self, r, row, record, outputs, rounded, data):
        """Wave t: norm and gate of token t, and its errors for the record."""
        at, lds, w = self.at, self.lds, self.w
        o = lds_load(outputs + w * 512 + self.row16, F32, 4)
        if not rounded:
            o = _f32s(*(_round_bf16(o[i]) for i in range(4)))
        weight = _widen(lds_load(lds + at.norm + self.lane * 8, I32, 2))
        gate = lds_load(lds + at.gate + w * 256 + self.lane * 8, I32, 2)
        gate = _widen(gate)
        total = _sum_lanes(_square_sum(o))
        scale = rsqrt(fmath.fma(total, F32(1.0 / K), F32(NORM_EPS)))
        x = [o[i] * scale * weight[i] * _sigmoid(gate[i]) for i in range(4)]
        packed = fx.Vector.from_elements(
            [pack_bf16(_half(x, 0)), pack_bf16(_half(x, 1))], I32
        )
        data[0].v = packed
        global_store(row, self.lane * 8, packed)

        def errors():
            e = lds_load(lds + at.e + w * 512 + self.row16, F32, 4)
            data[1].v = e
            global_store(record, self.row16, e, imm=1024)

        when(r.keep, errors)

    def token_record(self, r):
        """The record that this wave writes: that of token w goes to place w - 1."""
        return _plus(self.record_of(r), self.w * 1536) - I64(1536)

    def record(self, r, decay_at):
        """The decays and the key of this token for the replay of a later step."""
        to, offset = self.token_record(r), self.row16

        def store():
            here = self.lds + offset + self.w * 512
            decay, key = (lds_load(here + i, F32, 4) for i in (decay_at, self.at.k))
            global_store(to, offset, decay)
            global_store(to, offset, key, imm=512)

        when(r.keep, store)
        return to, offset

    def no_request(self, r):
        """No valid slot: zeros in the output, nothing else changes."""

        def zeros():
            row = _plus(self.a.out, self.head * (K * 2))
            lane = self.w * 32 + self.lane
            for t in range(self.cols):
                to = _plus(row, (r.first + t) * (self.width * 2))
                store = lambda to=to: global_store(to, lane * 2, fx.Int16(0))
                when(r.tokens > t, store)

        when(self.w < K // 32, zeros)

    # -- several requests in turn, always the same head

    def number_of(self, n):
        """Request *n* of this block. Behind the last one: the first."""
        request = self.request + n * (PLACES // self.heads)
        return (request < self.a.requests).select(request, self.request)

    def gather_tables(self):
        """The waves from 2 on: two words of the tables of all requests of this block."""
        a, cols, odd = self.a, self.cols, self.lane & 1
        part = fx.max(self.w - 2, I32(0))
        n = self.number_of(fx.min(self.lane >> 1, I32(ROUNDS - 1)))
        base = (odd == 0).select(a.accepted, a.record_rows)
        base = (part == 0).select(a.starts, (part == 1).select(base, a.slots))
        slot = n * cols + fx.min(part * 2 - 4 + odd, I32(cols - 1))
        index = (part == 0).select(n + odd, (part == 1).select(n, slot))
        place = base + I64(index) * I64(4)
        self.held.append(place)
        return mem_load(place, I32(0), I32)

    def store_tables(self, words):
        """12 words each: first token, end, accepted tokens, record, slots."""
        lane, w = self.lane, self.w
        # The lanes behind the last request have its words again.
        n = fx.min(lane >> 1, I32(ROUNDS - 1))
        place = self.lds + self.at.table + n * 48 + ((w - 2) * 2 + (lane & 1)) * 4
        when(w > 1, lambda: lds_store(place, words))

    def shared_table(self, n):
        at = self.lds + self.at.table + n * 48
        words = lds_load(at, I32, 4)
        slot = at + 16 + fx.min(self.lane, I32(self.cols - 1)) * 4
        first, end, accepted, record = (uniform(words[i]) for i in range(4))
        return SimpleNamespace(
            slot=lds_load(slot, I32),
            first=first,
            end=end,
            accepted=accepted,
            record=record,
        )

    def next_request(self, n, r):
        """*n*, *r*: the number and the plan of the next request with a valid slot."""
        n.v = n.v + 1
        r.clear()
        when(n.v < self.rounds, lambda: r.set(self.plan(self.shared_table(n.v))))

    def search(self, n, r):
        """The same behind a request without a valid slot."""

        def one():
            self.no_request(r.get())
            self.next_request(n, r)
            return (n.v < self.rounds) & ~r.get().ok

        repeat_while(one)

    def ask_taps(self):
        kind, width = self.w - 4, self.width * 4

        def load():
            addr = _plus(self.a.conv_w, kind * (4 * width) + self.head * (K * 4))
            to = self.lds + self.at.taps + kind * 2048
            load_rows(to, addr, 512, 4, width)

        when((kind >= 0) & (kind < 3), load)

    def ask_rows(self, r):
        """What the convolution needs, by waves 1 to 3."""
        kind, width, step = self.w - 1, self.width * 2, self.sizes.proj_step

        def load():
            to = self.lds + self.at.x + kind * self.at.x_step
            history = kind * width + r.seed * (3 * width)
            tokens = kind * width + self.head * (K * 2)
            load_rows(to, _plus(self.history_of(r), history), 256, 3, 3 * width)
            to = to + 3 * 256
            load_rows(to, _plus(self.rows_of(r), tokens), 256, r.tokens, step)

        when((kind >= 0) & (kind < 3), load)

    def ask_records(self, r):
        when((self.w == self.merger) & (r.seed > 0), lambda: self.load_records(r))

    def ask_state(self, r):
        to = self.lds + self.at.state + self.w * 8192
        load_rows(to, self.state_of(r), 512, 16, 512)

    def shared_rows(self, kind, first, count):
        """As ``load_input_rows``. Rows behind the last token have no meaning."""
        at = self.lds + self.at.x + kind * self.at.x_step + first * 256 + self.lane * 8
        rows = range((self.cols + 1) // 2 + 3)
        return [lds_load(at + fx.min(I32(j), count + 2) * 256, I32, 2) for j in rows]

    def shared_taps(self, kind):
        at = self.lds + self.at.taps + kind * 2048 + self.row16
        return [lds_load(at + i * 512, F32, 4) for i in range(4)]

    def start_many(self):
        """Everything that a block needs once, and the plan of its first request."""
        a, stride = self.a, PLACES // self.heads
        # Slower where all blocks begin with the state at once.
        self.clauses = True
        table, tables = self.table(self.request), self.gather_tables()
        self.held += [a.accepted, a.record_rows, a.a_log]
        self.a_log = global_load(a.a_log, self.head * 4, F32, space=4)
        self.dt_bias = self.bias()
        self.rounds = (a.requests - self.request + (stride - 1)) >> (
            stride.bit_length() - 1
        )
        frame = self.frame
        self.number, self.following = (frame.reg(I32, init=I32(0)) for _ in range(2))
        self.now, self.coming, self.before = (_Request(frame) for _ in range(3))
        self.is_first = frame.reg(I32, init=I32(1))
        return table, tables

    def load_shared(self):
        fence()
        self.held += prefetch_kernel_code(WAVES)
        self.load_weights()
        self.ask_taps()
        when(self.w == 7, self.load_norm)
        fence()

    def run_many(self, table, tables, work):
        """*work* starts with the first request that has a valid slot."""
        self.now.set(self.plan(table))
        self.release(self.a_log)

        def skip():
            self.store_tables(tables)
            signal()
            wait()
            self.search(self.number, self.now)

        when(unlikely(~self.now.get().ok), skip)
        when(self.now.get().ok, work)
        _wait_tensor_loads()
        rocdl.s_wait_loadcnt(0)

    def give_way(self, nap):
        """The second and the third block of a compute unit ask for their first state
        later, so that the block in front has its rows early. *nap*: times 64 clocks."""
        for first in (PLACES // 3, 2 * PLACES // 3):
            when(self.block >= first, lambda: rocdl.s_sleep(nap))

    def find_next(self):
        """The plan of the next request. Returns if there is one."""
        n, r = self.following, self.coming
        n.v = self.number.v
        self.next_request(n, r)
        invalid = (n.v < self.rounds) & ~r.get().ok
        when(unlikely(invalid), lambda: self.search(n, r))
        return r.get().ok

    def go_on(self):
        self.before.set(self.now.get())
        self.now.set(self.coming.get())
        self.number.v = self.following.v
        self.is_first.v = I32(0)

    def many(self):
        """While a block works on a head, the inputs of the next one are on the way. For
        one column, or with matrices."""
        at, cols, matrix = self.at, self.cols, self.matrix
        self.by_half = True
        if matrix:
            rocdl.s_setprio(3)
        table, tables = self.start_many()
        self.load_shared()
        raw = self.frame.reg(fx.Uint16)

        def ask(r, cond):
            """The small inputs of a head."""
            base, token = self.beta_address(r)
            self.held += [base, token]

            def load():
                self.ask_rows(r)
                when(self.w == 5, lambda: self.load_decay_inputs(r, self.lds + at.fa))
                raw.v = global_load(base, token, fx.Uint16)

            when(cond, load)

        def one():
            self.again()
            lds, w, r, columns = self.lds, self.w, self.now.get(), self.columns()
            (kind, first, count), memory = self.task(), self.state_of(r)
            is_first = self.is_first.v != 0
            self.emit(self.before.get(), lds + at.o, not matrix, ~is_first)
            fence()
            self.load_state(memory, columns)
            fence()

            def start():
                self.store_tables(tables)
                signal()
                wait()

            when(is_first, start)
            rows, taps = self.shared_rows(kind, first, count), self.shared_taps(kind)
            self.convolve(rows, taps, kind, first, count)
            # The records may be still on the way.
            when(
                (w == self.merger) & (r.seed > 0),
                lambda: _wait_tensor_loads(1),
                _wait_tensor_loads,
            )
            beta = self.beta(raw.v)
            _use(beta)  # else the raw value is copied, and the first round waits for it
            self.decays_of_head(lds + at.fa, r.tokens, self.a_log, self.dt_bias)
            signal()
            # The old history was in shared memory before this head began.
            self.store_history(self.next_history(r, kind, first, count), first, rows)
            wait()
            when(w == 4, lambda: self.load_gates(r))
            more = self.find_next()
            ask(self.coming.get(), more)
            fence()

            def merge():
                _wait_tensor_loads()
                self.merge_replay(r, lds + at.a)

            when(w == self.merger, merge)
            if matrix:
                when(w < cols, lambda: self.products(lds + at.a, beta))
            signal()
            wait()
            if matrix:
                self.held += self.record(r, at.a)
            self.again()
            lds, w, columns = self.lds, self.w, self.columns()
            if matrix:
                when(more, lambda: rocdl.s_setprio(1), lambda: rocdl.s_setprio(0))
            self.replay(r, columns, self.release)
            if matrix:
                self.update_with_matrices(r, columns, beta)
            else:
                self.update_with_sums(columns, beta, lds + at.o)
            _wait_tensor_loads()
            if matrix:
                rocdl.s_setprio(3)
            signal()
            self.store_state(memory, columns)
            fence()
            if matrix:
                when(more, self.load_weights)
            wait()
            when(more, lambda: self.ask_records(self.coming.get()))
            self.emit(r, lds + at.o, not matrix, ~more)
            return more

        def work():
            r = self.now.get()
            ask(r, r.ok)
            self.ask_records(r)
            _wait_tensor_loads()
            # With a longer nap the core clock falls under load, by 8% for the whole launch.
            self.give_way(12 if matrix and cols < MAX_COLS else 16)
            repeat_while(one, self.go_on)

        self.run_many(table, tables, work)

    def many_through_lds(self):
        """The same, and the state comes with the data mover: a load to registers would
        hold back the wave until its addresses have left them. The decays of all
        requests are made first, so the weights give their place to the state."""
        a, at, cols, w = self.a, self.at, self.cols, self.w
        row = cols * 512
        rocdl.s_setprio(3)
        table, tables = self.start_many()
        # The waves from 4 on: the span of one request. Every eight lanes: also one.
        part = fx.max(w - 4, I32(0))
        span = pin_scalar(self.number_of(part) * 4)
        self.held.append(span)
        span = global_load(a.starts, span, I32, 2, space=4, align=4)
        spans = mem_load(a.starts, self.number_of(self.g), I32, 2)
        self.load_shared()

        def decay_inputs():
            tokens = pin_scalar(self.tokens_of(span[0], span[1]))
            addr = _plus(a.proj, span[0] * self.sizes.proj_step) + I64(8 * self.width)
            to = self.lds + at.fa + part * (cols * PITCH)
            step = self.sizes.proj_step
            load = lambda: load_rows(to, addr, 256, tokens, step, PAD_256)
            when(tokens > 0, load)

        when(w >= 4, decay_inputs)
        last = self.frame.reg(I32, init=I32(0))
        beta_row = _plus(a.proj, (4 * self.width + K) * 2 + self.head * 2)

        def betas():
            tokens = self.tokens_of(spans[0], spans[1], hold=lambda x: x)
            token = spans[0] + fx.min(self.lane & 7, tokens - 1)
            token = (tokens > 0).select(token, I32(0)) * self.sizes.proj_step
            raw = U32(global_load(beta_row, token, fx.Uint16))
            lds_store(self.lds + at.betas + self.lane * 4, raw)

        def one():
            self.again()
            lds, w, r, number = self.lds, self.w, self.now.get(), self.number.v
            kind, first, count = self.task()
            decays, is_first = at.a + number * row, self.is_first.v != 0
            rows, taps = self.shared_rows(kind, first, count), self.shared_taps(kind)
            fence()
            self.emit(self.before.get(), lds + at.a + last.v * row, True, ~is_first)
            self.convolve(rows, taps, kind, first, count)
            # The records of this request: behind the barrier the others may change them.
            when((w == 0) & ~is_first, _wait_tensor_loads)
            signal()
            self.store_history(self.next_history(r, kind, first, count), first, rows)
            wait()
            when(w == 4, lambda: self.load_gates(r))
            more = self.find_next()
            when(more, lambda: self.ask_rows(self.coming.get()))
            fence()
            when(w == 0, lambda: self.merge_replay(r, lds + decays))
            tokens = (w > 0) & (w < cols)
            when(tokens, lambda: self.products(lds + decays, None))
            # Behind the barrier the outputs take the place of the decays.
            self.held += self.record(r, decays)
            signal()
            # Behind the state only the rows of the next request, or the gates of this
            # one, may be on the way.
            has_rows = more & (w > 0) & (w < 4)
            others = lambda: when(
                w == 4, lambda: _wait_tensor_loads(1), _wait_tensor_loads
            )
            when(has_rows, lambda: _wait_tensor_loads(2), others)
            wait()
            self.again()
            lds, w, columns = self.lds, self.w, self.columns()
            tile = lds + at.state + (w * 16 + self.g * 4) * 512
            self.load_tile(tile, 512, columns)
            when(more, lambda: rocdl.s_setprio(1), lambda: rocdl.s_setprio(0))
            place = lds + at.betas + number * 32 + (self.lane & 7) * 4
            beta = self.beta(lds_load(place, U32))

            def next_state():
                self.release()

                def ask():
                    rocdl.s_wait_dscnt(0)
                    fence()
                    self.ask_state(self.coming.get())
                    fence()

                when(more, ask)

            self.replay(r, columns, next_state)
            self.update_with_sums(columns, beta, lds + decays)
            when(more, lambda: _wait_tensor_loads(1), _wait_tensor_loads)
            rocdl.s_setprio(3)
            signal()
            self.store_state(self.state_of(r), columns)
            fence()
            wait()
            when(more, lambda: self.ask_records(self.coming.get()))
            self.emit(r, lds + decays, True, ~more)
            last.v = number
            return more

        def work():
            r = self.now.get()
            self.ask_rows(r)
            self.ask_records(r)
            when(self.w == 3, betas)
            self.store_tables(tables)
            _wait_tensor_loads()
            self.release(beta_row)
            # The weights lie in the state rows of the other waves.
            when(self.w < 3, lambda: self.ask_state(r))
            signal()
            wait()
            self.decays_of_all(self.rounds, self.a_log, self.dt_bias)
            signal()
            wait()
            when(self.w >= 3, lambda: self.ask_state(r))
            repeat_while(one, self.go_on)

        self.run_many(table, tables, work)

    # -- one head of one request

    def direct(self, through_lds):
        """All steps for a head, then the block ends. *through_lds*: the state comes with
        the data mover."""
        a, at, cols, w, lds = self.a, self.at, self.cols, self.w, self.lds
        if cols > 1:
            rocdl.s_setprio(3)
        # Everything that takes long hangs on the table of the request.
        table = self.table(self.request)
        a_log = global_load(a.a_log, self.head * 4, F32, space=4)
        fence()
        self.held += prefetch_kernel_code(WAVES)
        kind, first, count = self.task()
        self.load_weights()
        taps = self.load_taps(kind)
        bias = self.bias()
        fence()
        r = self.plan(table)
        self.release(a_log)

        def head():
            inputs = lds + w * at.fa_wave + at.fa
            self.load_decay_inputs(r, inputs)
            when(w == 4, lambda: self.load_gates(r))
            when(w == 5, self.load_norm)
            if cols > 1:
                records = lambda: self.load_records(r)
                when(w == 3, lambda: when(r.seed > 0, records))
            places = self.input_rows(r, first, count)
            rows = self.load_input_rows(r, kind, places)
            raw = global_load(*self.beta_address(r), fx.Uint16)
            fence()
            memory = self.state_of(r)
            columns = self.columns()
            load = None
            if through_lds:
                # Behind the state loads of all blocks the small ones take longer.
                rocdl.s_wait_loadcnt(0)
                _wait_tensor_loads()
                tiles = lds + at.tiles
                load_rows(tiles + w * (16 * TILE_PITCH), memory, 512, 16, 512, PAD_512)
                fence()
                # So early that the waits overlap.
                operands = self.decay_operands(inputs, r.tokens)
                early = [self.load_operands(*operands, j) for j in range(4)]
                load = early.__getitem__
            else:
                if cols >= MATRIX_COLS - 1:
                    # The small loads go first, then the state of the block in front.
                    _wait_translations()
                    self.give_way(24)
                self.load_state(memory, columns)
            fence()
            self.convolve(rows, taps, kind, first, count)
            self.release()
            fence()
            beta = self.beta(raw)
            _wait_tensor_loads(int(through_lds))
            self.decays_of_head(inputs, r.tokens, a_log, bias, load)
            signal()
            next_places = self.next_history(r, kind, first, count)
            fence()
            wait()
            when(w == self.merger, lambda: self.merge_replay(r, lds + at.a))
            if self.matrix:
                when(w < cols, lambda: self.products(lds + at.a, beta))
            elif cols > 1:
                tokens = (w > 0) & (w < cols)
                when(tokens, lambda: self.products(lds + at.a, beta))
            signal()
            # The next history while the others finish.
            self.store_history(next_places, first, rows)
            if cols > 1:
                self.record(r, at.a)
            wait()
            self.again()
            columns = self.columns()
            if through_lds:
                _wait_tensor_loads()
                tile = tiles + (w * 16 + self.g * 4) * TILE_PITCH
                self.load_tile(tile, TILE_PITCH, columns)
            if cols > 1:
                rocdl.s_setprio(0)
            self.replay(r, columns)
            save = lambda: self.store_state(memory, columns)
            early = I32(0) != 0
            if self.matrix:
                self.update_with_matrices(r, columns, beta)
            else:
                if cols > 1:  # one wave of each SIMD stores as soon as it can
                    early = (I32(0x55) >> w & 1) != 0
                self.update_with_sums(columns, beta, lds + at.o, early, save)
            if cols > 1:
                rocdl.s_setprio(3)
            signal()
            # A store holds back the wave until its data has left the registers, so no
            # other wave waits for this one now.
            if self.matrix or cols == 1:
                save()
            else:
                when(~early, save)
            wait()
            self.emit(r, lds + at.o, not self.matrix)

        def nothing():
            self.no_request(r)
            _wait_tensor_loads()
            rocdl.s_wait_loadcnt(0)

        when(unlikely(~r.ok), nothing, head)


def _arguments(**arguments):
    return SimpleNamespace(**arguments)


def _finish(launcher, name, blocks=3):
    """*blocks* of a compute unit at the same time."""
    launcher.func.__name__ = f"launch_{name}"
    launcher.compile_hints["waves_per_eu"] = (2 * blocks, 2 * blocks)
    launcher.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # Branches on scalar conditions stay branches.
        "structurizecfg-skip-uniform-regions": True,
        "vectorize-slp": False,
    }
    return launcher


def make_kda_replay_decode_many_kernel(cols: int, heads: int):
    """Launcher for more heads than ``PLACES`` in all requests together."""
    _check(cols, heads)
    name = f"kda_replay_decode_many_c{cols}_h{heads}"
    through_lds = 1 < cols < MATRIX_COLS
    places = _many_places(cols, through_lds)

    @flyc.kernel(name=name, known_block_size=[BLOCK, 1, 1])
    def kda_replay_decode_many(
        proj: fx.Int64,
        w_fb: fx.Int64,
        a_log: fx.Int64,
        dt_bias: fx.Int64,
        conv_w: fx.Int64,
        conv_state: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        out: fx.Int64,
        records: fx.Int64,
        record_rows: fx.Int64,
        counts: fx.Int32,
        shape: fx.Int32,
        requests: fx.Int32,
        norm: fx.Int64,  # the last: there is no register for it at the start
    ):
        arguments = _arguments(
            proj=proj,
            w_fb=w_fb,
            a_log=a_log,
            dt_bias=dt_bias,
            conv_w=conv_w,
            conv_state=conv_state,
            state=state,
            slots=slots,
            starts=starts,
            accepted=accepted,
            norm=norm,
            out=out,
            records=records,
            record_rows=record_rows,
            counts=counts,
            shape=shape,
            requests=requests,
        )
        block = _Block(arguments, heads, cols, places, places.end)
        block.many_through_lds() if through_lds else block.many()

    @flyc.jit
    def launch_kda_replay_decode_many(
        proj: fx.Int64,
        w_fb: fx.Int64,
        a_log: fx.Int64,
        dt_bias: fx.Int64,
        conv_w: fx.Int64,
        conv_state: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        norm: fx.Int64,
        out: fx.Int64,
        records: fx.Int64,
        record_rows: fx.Int64,
        counts: fx.Int32,
        shape: fx.Int32,
        requests: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kda_replay_decode_many(
            proj,
            w_fb,
            a_log,
            dt_bias,
            conv_w,
            conv_state,
            state,
            slots,
            starts,
            accepted,
            out,
            records,
            record_rows,
            counts,
            shape,
            requests,
            norm,
            value_attrs={"rocdl.cluster_dims": f"{CLUSTER},1,1"},
        ).launch(
            grid=(blocks, 1, 1),
            block=(BLOCK, 1, 1),
            stream=stream,
            cluster=(CLUSTER, 1, 1),
        )

    return _finish(launch_kda_replay_decode_many, name)


def _check(cols, heads):
    if cols not in range(1, MAX_COLS + 1) or heads not in HEADS:
        raise ValueError(f"no kernel for {cols} columns, {heads} heads")


def make_kda_replay_decode_kernel(cols: int, heads: int, through_lds: bool):
    """Launcher for *cols* columns of the slot table and *heads* heads a rank."""
    _check(cols, heads)
    name = f"kda_replay_decode_c{cols}_h{heads}" + ("_lds" if through_lds else "")
    places = _direct_places(cols, cols >= MATRIX_COLS)
    lds_bytes = places.tiles + 128 * TILE_PITCH if through_lds else places.end

    @flyc.kernel(name=name, known_block_size=[BLOCK, 1, 1])
    def kda_replay_decode(
        proj: fx.Int64,
        w_fb: fx.Int64,
        a_log: fx.Int64,
        dt_bias: fx.Int64,
        conv_w: fx.Int64,
        conv_state: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        norm: fx.Int64,
        out: fx.Int64,
        records: fx.Int64,
        record_rows: fx.Int64,
        counts: fx.Int32,
        shape: fx.Int32,
    ):
        arguments = _arguments(
            proj=proj,
            w_fb=w_fb,
            a_log=a_log,
            dt_bias=dt_bias,
            conv_w=conv_w,
            conv_state=conv_state,
            state=state,
            slots=slots,
            starts=starts,
            accepted=accepted,
            norm=norm,
            out=out,
            records=records,
            record_rows=record_rows,
            counts=counts,
            shape=shape,
        )
        _Block(arguments, heads, cols, places, lds_bytes).direct(through_lds)

    @flyc.jit
    def launch_kda_replay_decode(
        proj: fx.Int64,
        w_fb: fx.Int64,
        a_log: fx.Int64,
        dt_bias: fx.Int64,
        conv_w: fx.Int64,
        conv_state: fx.Int64,
        state: fx.Int64,
        slots: fx.Int64,
        starts: fx.Int64,
        accepted: fx.Int64,
        norm: fx.Int64,
        out: fx.Int64,
        records: fx.Int64,
        record_rows: fx.Int64,
        counts: fx.Int32,
        shape: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kda_replay_decode(
            proj,
            w_fb,
            a_log,
            dt_bias,
            conv_w,
            conv_state,
            state,
            slots,
            starts,
            accepted,
            norm,
            out,
            records,
            record_rows,
            counts,
            shape,
            value_attrs={"rocdl.cluster_dims": f"{CLUSTER},1,1"},
        ).launch(
            grid=(blocks, 1, 1),
            block=(BLOCK, 1, 1),
            stream=stream,
            cluster=(CLUSTER, 1, 1),
        )

    return _finish(launch_kda_replay_decode, name, 2 if through_lds else 3)
