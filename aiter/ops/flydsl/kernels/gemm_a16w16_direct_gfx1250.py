# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 GEMM for few rows: Y[M,N] = X[M,K] @ W[N,K]^T for operands that are contiguous along K, no exchange between
workgroups.

One workgroup per CU owns `cols` columns for all rows. Its four waves split K. Every wave loads its own part of X and W
into LDS that nobody else uses and that is written once, so the only synchronization is one workgroup barrier for the
sum of the four parts. The time is then the launch, one pass over W and a short end.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, vector
from flydsl._mlir.dialects import rocdl as raw_rocdl
from flydsl.expr import rocdl, tdm_ops
from flydsl.expr.rocdl.cluster import cluster_wait
from flydsl.expr.typing import T

from .gemm_a16w16_tdm_gfx1250 import (
    CLUSTER_BARRIER,
    RING_CUS,
    RING_DROP,
    RING_LDS,
    WAVE_SIZE,
    WG_BARRIER,
    _fence,
    _if,
    _likely,
    _local,
    _pin,
    _vec,
)

WAVES = 4
DIRECT_AHEAD = 10  # K steps from the LDS load of a fragment to its product


class DirectPlan:
    """Compile-time layout. A K step is one product, 32 values of K."""

    def __init__(self, n, k, rows, cols, y_bytes, residual, ldy, share=1):
        self.share = share  # workgroups of a cluster that get X with one multicast
        self.n, self.k, self.rows, self.cols = n, k, rows, cols
        self.yb, self.residual, self.ldy = y_bytes, residual, ldy
        ok = min(n, k, rows, cols) > 0 and k % (32 * WAVES) == 0 and n % cols == 0
        ok &= (rows == 8 or rows % 16 == 0) and cols * y_bytes % 4 == 0
        ok &= y_bytes in (2, 4) and not (residual and y_bytes != 2)
        ok = ok and share in (1, 2, 4) and n // cols % share == 0
        if not ok or n // cols > RING_CUS:
            raise ValueError(f"no direct plan for N={n} K={k} {rows=} {cols=}")
        self.workgroups = n // cols
        self.mr, self.nb = -(-rows // 16), -(
            -cols // 16
        )  # blocks of 16 rows, of 16 columns
        steps = k // (32 * WAVES)  # K steps of a wave
        # parts of K, each with one tensor load for X and one for W: the first products need the first part only
        self.parts = next(
            c for c in (4, 3, 2, 1) if steps % c == 0 and steps // c >= min(4, steps)
        )
        self.ks = steps // self.parts
        self.part_bytes = self.ks * 64
        self.pitch = (
            self.part_bytes + 16
        )  # odd multiple of 16 B: the rows of a fragment are on different banks
        self.x_tile, self.w_tile = rows * self.pitch, cols * self.pitch
        self.wave_bytes = self.parts * (self.x_tile + self.w_tile)
        self.sums = WAVES * self.wave_bytes
        self.lds = self.sums + WAVES * self.mr * self.nb * 1024
        if self.lds > RING_LDS:
            raise ValueError(
                f"no direct plan for N={n} K={k} {rows=} {cols=}: {self.lds} B of LDS"
            )


def _direct_body(x, w, y, m, lds, p):
    raw, i32, i64 = fx.as_ir_value, fx.Int32, fx.Int64
    v4i, v8i = _vec(4, T.i32), _vec(8, T.i32)
    v8b, v16b = _vec(8, T.bf16), _vec(16, T.bf16)
    v4f, v8f = _vec(4, T.f32), _vec(8, T.f32)
    ptr3 = llvm.PointerType.get(address_space=3)

    def order():
        return rocdl.sched_barrier(0)

    def flags(v):
        return ir.IntegerAttr.get(T.i32, v)

    nuw = arith.IntegerOverflowFlags.nuw

    def add(v, c):
        return arith.addi(raw(v), raw(i32(c)), overflow_flags=nuw)

    def lds_ptr(at):
        return llvm.inttoptr(ptr3, raw(at))

    wave = _local(i32(rocdl.wave_id()))
    lane = i32(fx.thread_idx.x) & (WAVE_SIZE - 1)
    col0 = i32(fx.block_idx.x) * p.cols

    if p.share > 1:  # this workgroup is ready for the multicast of X
        _if(_likely(_local(wave) == 0), lambda: rocdl.s_barrier_signal(CLUSTER_BARRIER))

    # ---- all tensor loads at once, for every part of K first W, which comes from memory, then X
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()
    row_bytes = p.k * 2

    def group1(valid, rows, mask=0):
        words = [i32(mask), i32(p.part_bytes << 16), valid << 16, i32(p.pitch << 16)]
        words += [i32(rows), i32(row_bytes), i32(1 << 16), i32(0)]
        return vector.from_elements(v8i, [raw(v) for v in words])

    def tensor_load(dst, addr, g1, policy):
        lo = i32(arith.trunci(T.i32, raw(addr)))
        hi = i32(arith.trunci(T.i32, arith.shrui(raw(addr), raw(i64(32)))))
        words = (i32(1), dst, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        g0 = vector.from_elements(v4i, [raw(v) for v in words])
        rocdl.sched_barrier(0)
        rocdl.tensor_load_to_lds(g0, g1, z4, z4, z8, cache_policy=policy)
        # gfx1250 context-save workaround. The next issued instruction must be V_NOP: it takes the descriptors, so that no
        # register gets free, and is loaded again, in front of it.
        rocdl.sched_barrier(0)
        llvm.inline_asm(None, [g0, g1], "v_nop", "s,s", has_side_effects=True)
        rocdl.sched_barrier(0)

    k0 = i64(wave * (p.parts * p.part_bytes))
    x_at = i64(fx.ptrtoint(x)) + k0
    w_at = i64(fx.ptrtoint(w)) + i64(col0) * row_bytes + k0
    x_lds = lds + wave * p.wave_bytes
    w_lds = x_lds + p.parts * p.x_tile
    g_x, g_w = group1(m, p.rows, (1 << p.share) - 1 if p.share > 1 else 0), group1(
        i32(p.cols), p.cols
    )
    for c in range(p.parts):
        tensor_load(
            w_lds + c * p.w_tile, w_at + c * p.part_bytes, g_w, 1
        )  # TH_LOAD_NT: nobody else reads this part of W
        if (
            c == 0 and p.share > 1
        ):  # all workgroups of a multicast must be there before its first request
            rocdl.sched_barrier(0)
            cluster_wait()
            rocdl.sched_barrier(0)
        tensor_load(x_lds + c * p.x_tile, x_at + c * p.part_bytes, g_x, 0)

    # ---- output addresses. A block has 16 columns, a lane 8 of them; the last block of a workgroup can be narrower.
    line = p.ldy * p.yb
    size = i64(m) * line
    y_rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(y, num_records_bytes=size))
    half = lane >> 4
    to_y = (lane & 15) * line + half * (8 * p.yb)
    zero_off = raw(col0 * p.yb)

    def pieces(b):
        """(lanes of this half or None for all, bytes of a lane) for the columns of block b."""
        left = min(16, p.cols - 16 * b)
        low, high = min(left, 8), max(left - 8, 0)
        if low == high:
            return [(None, low)]
        return [(h, c) for h, c in ((0, low), (1, high)) if c]

    def y_offset(a, h):
        # the range check of a raw buffer ignores the scalar offset: a row past M needs a dropped vector offset
        ok = (lane & 15) + a * 16 < m
        if h is not None:
            ok = ok & (half == h)
        return _fence(ok.select(to_y + a * 16 * line, i32(RING_DROP)))

    offsets = {
        (a, h): y_offset(a, h)
        for a in range(p.mr)
        for b in range(p.nb)
        for h, _ in pieces(b)
    }

    def chunks(count):
        """Dwords of the stores of `count` values."""
        words = count * p.yb // 4
        return [(i, min(4, words - i)) for i in range(0, words, 4)]

    def word_type(c):
        return T.i32 if c == 1 else _vec(c, T.i32)

    def old_y(a, b):
        """The old values of Y for a block as one <4 x i32> per lane. Only the wave that stores the block reads them:
        a read of another wave could still be on its way when the block is stored."""
        parts = []
        owner = wave == (a * p.nb + b) % WAVES
        for h, count in pieces(b):
            at = _fence(owner.select(fx.Int32(offsets[a, h]), i32(RING_DROP)))
            for i, c in chunks(count):
                v = raw_rocdl.raw_ptr_buffer_load(
                    word_type(c),
                    y_rsrc,
                    add(at, b * 16 * p.yb + i * 4),
                    zero_off,
                    aux=flags(0),
                )
                parts.append((h, c, v))
        return parts

    before = {}
    if p.residual:
        before = {(a, b): old_y(a, b) for a in range(p.mr) for b in range(p.nb)}
    order()

    # ---- products
    row_x = lane & 7 if p.rows == 8 else lane & 15
    x_reg = [
        _fence(x_lds + c * p.x_tile + row_x * p.pitch + half * 16)
        for c in range(p.parts)
    ]
    last = p.cols - 16 * (
        p.nb - 1
    )  # columns of the last block: its other lanes repeat the last column

    def w_row(b):
        r = lane & 15
        if b == p.nb - 1 and last < 16:
            r = (r < last).select(r, i32(last - 1))
        return r + 16 * b

    w_reg = [
        [
            _fence(w_lds + c * p.w_tile + w_row(b) * p.pitch + half * 16)
            for b in range(p.nb)
        ]
        for c in range(p.parts)
    ]

    def fragment(base, at):
        v = [
            llvm.load(v8b, lds_ptr(add(base, at + h * 32)), alignment=16)
            for h in range(2)
        ]
        return llvm.shufflevector(v16b, *v, list(range(16)))

    zero = raw(fx.full(8, 0.0, fx.Float32))
    acc = [[zero] * p.nb for _ in range(p.mr)]
    held = []
    for c in range(p.parts):
        order()
        rocdl.s_wait_tensorcnt(2 * (p.parts - 1 - c))
        order()

        def load(j, c=c):
            ws = [fragment(w_reg[c][b], j * 64) for b in range(p.nb)]
            xs = [fragment(x_reg[c], a * 16 * p.pitch + j * 64) for a in range(p.mr)]
            return ws, xs

        ready = {j: load(j) for j in range(min(DIRECT_AHEAD, p.ks))}
        order()
        for j in range(p.ks):
            ws, xs = ready.pop(j)
            for a in range(p.mr):
                for b in range(p.nb):
                    acc[a][b] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                        v8f, ws[b], xs[a], acc[a][b]
                    )
            held.append(ws + xs)
            if (
                len(held) > 2
            ):  # a load into an operand of a running product waits for the whole pipe
                for v in held.pop(0):
                    _pin(v)
            if j + DIRECT_AHEAD < p.ks:
                ready[j + DIRECT_AHEAD] = load(j + DIRECT_AHEAD)
            order()
    for vs in held:
        for v in vs:
            _pin(v)

    # ---- the four parts of K meet in the LDS, wave (block % 4) adds them in the order of K and stores the block
    blocks = [(a, b) for a in range(p.mr) for b in range(p.nb)]
    sums = lds + p.sums

    def part(wv, i):
        return (wv * len(blocks) + i) * 1024

    put = _fence(sums + wave * (len(blocks) * 1024) + lane * 16)
    get = _fence(sums + lane * 16)

    def split(v, h):
        return llvm.bitcast(
            v4i, llvm.shufflevector(v4f, v, v, list(range(4 * h, 4 * h + 4)))
        )

    for i, (a, b) in enumerate(blocks):
        for h in range(2):
            llvm.store(
                split(acc[a][b], h), lds_ptr(add(put, i * 1024 + h * 512)), alignment=16
            )
    order()
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(WG_BARRIER)
    rocdl.s_barrier_wait(WG_BARRIER)
    order()

    def finish(i, a, b):
        got = []
        for wv in range(WAVES):
            if wv == i % WAVES:
                got.append(acc[a][b])
                continue
            v = [
                llvm.load(v4f, lds_ptr(add(get, part(wv, i) + h * 512)), alignment=16)
                for h in range(2)
            ]
            got.append(llvm.shufflevector(v8f, *v, list(range(8))))
        total = got[0]
        for v in got[1:]:
            total = arith.addf(total, v)
        if p.residual:
            old = llvm.mlir_poison(v4i)
            for h, c, v in before[a, b]:
                wide = v
                if c == 1:
                    wide = vector.from_elements(v4i, [v] * 4)
                elif c < 4:
                    wide = llvm.shufflevector(
                        v4i, v, v, [min(q, c - 1) for q in range(4)]
                    )
                old = (
                    wide if h in (None, 0) else arith.select(raw(half == h), wide, old)
                )
            total = arith.addf(total, arith.extf(v8f, llvm.bitcast(v8b, old)))
        words = (
            llvm.bitcast(v4i, arith.truncf(v8b, total))
            if p.yb == 2
            else llvm.bitcast(v8i, total)
        )
        for h, count in pieces(b):
            for q, c in chunks(count):
                if c == 1:
                    v = vector.extract(words, [], [q])
                else:
                    v = llvm.shufflevector(
                        word_type(c), words, words, list(range(q, q + c))
                    )
                raw_rocdl.raw_ptr_buffer_store(
                    v,
                    y_rsrc,
                    add(offsets[a, h], b * 16 * p.yb + q * 4),
                    zero_off,
                    aux=flags(0),
                )

    for owner in range(min(WAVES, len(blocks))):

        def mine(owner=owner):
            for i in range(owner, len(blocks), WAVES):
                finish(i, *blocks[i])

        _if(wave == owner, mine)


@functools.lru_cache(maxsize=128)
def build_gemm_tdm_direct_gfx1250(
    n: int,
    k: int,
    rows: int,
    cols: int,
    fp32_out: bool,
    add_residual: bool,
    ldy: int,
    share: int = 1,
    device_id: int = 0,
):
    p = DirectPlan(n, k, rows, cols, 4 if fp32_out else 2, add_residual, ldy, share)

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, m: fx.Int32):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        _direct_body(x, w, y, m, fx.Int32(fx.ptrtoint(shared.data.ptr)), p)

    @flyc.jit
    def launch(
        x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, m: fx.Int32, stream: fx.Stream
    ):
        block = (WAVES * WAVE_SIZE, 1, 1)
        if share == 1:
            kernel(x, w, y, m).launch(
                grid=(p.workgroups, 1, 1), block=block, stream=stream
            )
        else:
            kernel(
                x, w, y, m, value_attrs={"rocdl.cluster_dims": f"{share},1,1"}
            ).launch(
                grid=(p.workgroups, 1, 1),
                block=block,
                stream=stream,
                cluster=(share, 1, 1),
            )

    kernel._func.__name__ = (
        f"hgemm_direct_bf16_n{n}_k{k}_r{rows}_c{cols}{'_fp32' if fp32_out else ''}"
        f"{'_residual' if add_residual else ''}{f'_ldy{ldy}' if ldy != n else ''}{f'_x{share}' if share > 1 else ''}"
    )
    launch.compile_hints["waves_per_eu"] = 1
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    return launch
