# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 GEMM for 9 to 64 rows: Y[M,N] = X[M,K] @ W[N,K]^T for operands that are contiguous along K. A cluster shares K.

The cluster owns some blocks of 16 columns, each of its `split_k` workgroups ("peers") one part of K. Two waves of a
workgroup share its blocks, two its part of K. A wave asks for all of its W at once, into LDS that only it reads. After the
products the two halves of K meet in the LDS, and the partial sums go through memory to the peer that owns the block.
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
    CPOL_DEV,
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

SPLIT_AHEAD = 10  # K steps from the LDS load of a W fragment to its product


class SplitPlan:
    """Compile-time layout. A K step is one product, 32 values of K."""

    def __init__(self, n, k, rows, split_k, y_bytes):
        self.n, self.k, self.rows, self.s, self.yb = n, k, rows, split_k, y_bytes
        if (
            rows not in (16, 32, 64)
            or split_k not in (4, 8)
            or y_bytes not in (2, 4)
            or k % (256 * split_k // 2)
        ):
            raise ValueError(f"no split plan for N={n} K={k} {rows=} {split_k=}")
        self.clusters = RING_CUS // split_k
        self.b, rest = divmod(
            n, 16 * self.clusters
        )  # blocks of 16 columns of a cluster
        if rest or not 2 <= self.b <= split_k:
            raise ValueError(f"no split plan for N={n} K={k} {rows=} {split_k=}")
        self.b0 = (
            self.b + 1
        ) // 2  # blocks of waves 0 and 1; waves 2 and 3 have the others
        self.miss = (
            2 * self.b0 - self.b
        )  # 1: they have one block less, their first turn is empty
        self.mr = rows // 16
        self.half = k * 2 // split_k // 2  # bytes of K of a wave, whole 128 B lines
        self.ks = self.half // 64
        self.pitch = self.half + (
            16 if self.half % 32 == 0 else 32
        )  # rows of a fragment on different banks
        self.x_half = rows * self.pitch
        self.w_tile = 16 * self.pitch
        self.lds = 2 * self.x_half + 2 * self.b * self.w_tile
        # units: the sums of 16 rows of a block. Two that follow each other: wave h of the pair adds and sends unit h
        units = [(b, a) for b in range(self.b0) for a in range(self.mr)]
        self.pairs = [
            (units[i], units[i + 1] if i + 1 < len(units) else None)
            for i in range(0, len(units), 2)
        ]
        self.slots = max(
            1, self.mr // 2
        )  # units of a wave that belong to a block of its own workgroup
        self.stride = rows * 64 + 128
        self.workspace = self.clusters * self.b * split_k * self.stride
        if (
            self.lds > RING_LDS
            or self.b0 * self.mr * 1024 > (self.b - self.b0) * self.w_tile
        ):
            raise ValueError(
                f"no split plan for N={n} K={k} {rows=} {split_k=}: {self.lds} B of LDS"
            )


def _split_body(x, w, y, sums, m, lds, p):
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
    h, g = wave & 1, wave >> 1  # half of the K part, half of the blocks
    cl, peer = i32(rocdl.cluster_id_x(T.i32)), i32(rocdl.cluster_workgroup_id_x())
    row_bytes = p.k * 2

    def barrier():
        rocdl.s_barrier_signal(WG_BARRIER)
        rocdl.s_barrier_wait(WG_BARRIER)

    # ---- tensor loads: half of the rows of X for this half of K, then all blocks of W of this wave
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()

    def group1(valid, rows):
        words = [i32(0), i32(p.half << 16), valid << 16, i32(p.pitch << 16)]
        words += [i32(rows), i32(row_bytes), i32(1 << 16), i32(0)]
        return vector.from_elements(v8i, [raw(v) for v in words])

    def tensor_load(dst, addr, g1, policy):
        lo = i32(arith.trunci(T.i32, raw(addr)))
        hi = i32(arith.trunci(T.i32, arith.shrui(raw(addr), raw(i64(32)))))
        words = (i32(1), dst, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        g0 = vector.from_elements(v4i, [raw(v) for v in words])
        order()
        rocdl.tensor_load_to_lds(g0, g1, z4, z4, z8, cache_policy=policy)
        # gfx1250 context-save workaround. The next issued instruction must be V_NOP: it takes the descriptors, so that no
        # register gets free, and is loaded again, in front of it.
        order()
        llvm.inline_asm(None, [g0, g1], "v_nop", "s,s", has_side_effects=True)
        order()

    k0 = i64(peer * (2 * p.half) + h * p.half)
    half_rows = p.rows // 2
    first = g * half_rows
    x_valid = fx.max(i32(0), fx.min(_local(i32(half_rows)), m - first))
    x_at = i64(fx.ptrtoint(x)) + i64((first < m).select(first, i32(0))) * row_bytes + k0
    tensor_load(
        lds + h * p.x_half + first * p.pitch, x_at, group1(x_valid, half_rows), 0
    )

    # blocks of this wave in the cluster: turn t has block g * b - miss + t; turn 0 of waves 2 and 3 is empty with `miss`
    base_b = g * (p.b0 - p.miss)
    w_at = i64(fx.ptrtoint(w)) + i64((cl * p.b + base_b) * 16) * row_bytes + k0
    # area of waves (h, 0): b0 tiles, of waves (h, 1): b - b0 tiles
    w_lds = lds + 2 * p.x_half + (h * p.b + base_b) * p.w_tile
    g_w = group1(i32(16), 16)

    def here(t):
        return (g == 0) | (t >= p.miss)

    for t in range(p.b0):
        # TH_LOAD_NT: nobody else reads this part of W
        def load(t=t):
            return tensor_load(
                w_lds + t * p.w_tile, w_at + i64(t * 16 * row_bytes), g_w, 1
            )

        if t < p.miss:
            _if(g == 0, load)
        else:
            load()

    # ---- X is shared by the two waves with the same half of K
    order()
    rocdl.s_wait_tensorcnt(p.b0)
    if p.miss:  # waves 2 and 3 have one request less behind the one for X
        _if(g != 0, lambda: rocdl.s_wait_tensorcnt(p.b0 - 1))
    barrier()
    order()
    lane = i32(fx.thread_idx.x) & (WAVE_SIZE - 1)
    lane_at = (lane & 15) * p.pitch + (lane >> 4) * 16
    x_reg = _fence(lds + h * p.x_half + lane_at)

    # the products of the empty turn are not used: they read X, which is complete
    def w_from(t):
        return (
            (g == 0).select(w_lds, lds + h * p.x_half)
            if t < p.miss
            else w_lds + t * p.w_tile
        )

    w_reg = [_fence(w_from(t) + lane_at) for t in range(p.b0)]

    def fragment(base, at):
        v = [
            llvm.load(v8b, lds_ptr(add(base, at + i * 32)), alignment=16)
            for i in range(2)
        ]
        return llvm.shufflevector(v16b, *v, list(range(16)))

    xs = [
        [fragment(x_reg, a * 16 * p.pitch + j * 64) for a in range(p.mr)]
        for j in range(p.ks)
    ]
    order()

    # ---- products
    zero = raw(fx.full(8, 0.0, fx.Float32))
    acc = [[zero] * p.mr for _ in range(p.b0)]
    held = []
    for t in range(p.b0):
        order()
        rocdl.s_wait_tensorcnt(
            p.b0 - 1 - t
        )  # the empty turn is the first one, so the count is right for all waves
        order()
        ready = {j: fragment(w_reg[t], j * 64) for j in range(min(SPLIT_AHEAD, p.ks))}
        order()
        for j in range(p.ks):
            f = ready.pop(j)
            for a in range(p.mr):
                acc[t][a] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                    v8f, f, xs[j][a], acc[t][a]
                )
            held.append(f)
            if (
                len(held) > 2
            ):  # a load into an operand of a running product waits for the whole pipe
                _pin(held.pop(0))
            if j + SPLIT_AHEAD < p.ks:
                ready[j + SPLIT_AHEAD] = fragment(w_reg[t], (j + SPLIT_AHEAD) * 64)
            order()
    for v in held:
        _pin(v)

    # ---- the two halves of K: wave h of the pair adds unit h of every pair of units, the other one goes to the partner.
    # The sums lie where this wave had its W, which only it has read
    def pick(first_value, second_value):
        return arith.select(raw(h == 0), first_value, second_value)

    def split(v, i):
        return llvm.bitcast(
            v4i, llvm.shufflevector(v4f, v, v, list(range(4 * i, 4 * i + 4)))
        )

    other_base = lds + 2 * p.x_half + ((h ^ 1) * p.b + base_b) * p.w_tile
    skip = g * (
        p.miss * p.w_tile
    )  # the area of waves 2 and 3 starts behind the empty turn
    give, take = _fence(w_lds + skip + lane * 16), _fence(other_base + skip + lane * 16)
    order()
    rocdl.s_wait_dscnt(0)
    order()

    def value(u):
        return zero if u is None else acc[u[0]][u[1]]

    for i, (u0, u1) in enumerate(p.pairs):
        out = pick(value(u1), value(u0))
        for q in range(2):
            llvm.store(
                split(out, q), lds_ptr(add(give, i * 1024 + q * 512)), alignment=16
            )
    order()
    rocdl.s_wait_dscnt(0)
    barrier()
    order()
    mine = []  # (block turn, block of 16 rows, is there one, sum)
    for i, (u0, u1) in enumerate(p.pairs):
        v = [
            llvm.load(v4f, lds_ptr(add(take, i * 1024 + q * 512)), alignment=16)
            for q in range(2)
        ]
        v = llvm.shufflevector(v8f, *v, list(range(8)))
        total = arith.addf(pick(value(u0), value(u1)), v)
        last = u1 or (0, 0)
        t, a = (h == 0).select(i32(u0[0]), i32(last[0])), (h == 0).select(
            i32(u0[1]), i32(last[1])
        )
        exists = here(t) if u1 else here(t) & (h == 0)
        mine.append((t, a, exists, total))

    # ---- partial sums to the owner of the block, peer b for block b. 16 B of slack avoid a slow aligned store pattern
    sums_rsrc = rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(sums, num_records_bytes=i64(p.workspace))
    )

    def slot(b, sender):
        return (cl * (p.b * p.s) + b * p.s + sender) * p.stride + 16

    def row(a):
        return (lane & 15) + a * 16

    pins = []
    for t, a, exists, total in mine:
        b = base_b + t
        to = _fence(
            (exists & (b != peer) & (row(a) < m)).select(lane * 16, i32(RING_DROP))
        )
        at = rocdl.readfirstlane(T.i32, raw(slot(b, peer) + a * 1024))
        for q in range(2):
            raw_rocdl.raw_ptr_buffer_store(
                split(total, q),
                sums_rsrc,
                add(to, q * 512),
                at,
                aux=flags(CPOL_DEV | 3),
            )
        pins += [to, total]
    # what this wave finishes: its units of the block with the number of this workgroup
    own = []
    for q in range(p.slots):
        units = mine[q :: p.slots]
        t, a, exists, total = units[0]
        for t2, a2, exists2, total2 in units[1:]:
            hit = base_b + t2 == peer
            total = arith.select(raw(hit), total2, total)
            exists, a, t = (
                hit.select(exists2, exists),
                hit.select(a2, a),
                hit.select(t2, t),
            )
        own.append((_local(a), exists & (base_b + t == peer), total))
    order()
    for v in pins:
        _pin(v)
    rocdl.s_wait_storecnt(0)
    barrier()
    order()
    _if(_likely(_local(wave) == 0), lambda: rocdl.s_barrier_signal(CLUSTER_BARRIER))
    senders = [
        (peer + i >= p.s).select(peer + i - p.s, peer + i) for i in range(1, p.s)
    ]
    from_at = [[_local(slot(peer, v) + a * 1024) for v in senders] for a, _, _ in own]
    order()
    cluster_wait()
    order()

    # ---- the owner adds and stores
    line = p.n * p.yb
    y_rsrc = rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(y, num_records_bytes=i64(m) * line)
    )
    got = []
    for (a, have, total), places in zip(own, from_at):
        live = have & (row(a) < m)
        at = _fence(live.select(lane * 16, i32(RING_DROP)))
        parts = [
            [
                raw_rocdl.raw_ptr_buffer_load(
                    v4i, sums_rsrc, add(at, q * 512), raw(o), aux=flags(CPOL_DEV)
                )
                for q in range(2)
            ]
            for o in places
        ]
        got.append((a, live, total, parts))
    order()
    col = _local((cl * p.b + peer) * (16 * p.yb))
    for a, live, total, parts in got:
        values = [
            llvm.shufflevector(
                v8f, *(llvm.bitcast(v4f, v) for v in two), list(range(8))
            )
            for two in parts
        ]
        rest = values[0]
        for v in values[1:]:
            rest = arith.addf(rest, v)
        total = arith.addf(total, rest)
        to = _fence(
            live.select(row(a) * line + (lane >> 4) * (8 * p.yb), i32(RING_DROP))
        )
        words = (
            [llvm.bitcast(v4i, arith.truncf(v8b, total))]
            if p.yb == 2
            else [split(total, q) for q in range(2)]
        )
        for q, v in enumerate(words):
            raw_rocdl.raw_ptr_buffer_store(
                v, y_rsrc, add(to, q * 16), raw(col), aux=flags(0)
            )


@functools.lru_cache(maxsize=128)
def build_gemm_tdm_split_gfx1250(
    n: int, k: int, rows: int, split_k: int, fp32_out: bool, device_id: int = 0
):
    p = SplitPlan(n, k, rows, split_k, 4 if fp32_out else 2)

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(
        x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, sums: fx.Pointer, m: fx.Int32
    ):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        _split_body(x, w, y, sums, m, fx.Int32(fx.ptrtoint(shared.data.ptr)), p)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        sums: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x, w, y, sums, m, value_attrs={"rocdl.cluster_dims": f"{p.s},1,1"}
        ).launch(
            grid=(RING_CUS, 1, 1),
            block=(4 * WAVE_SIZE, 1, 1),
            stream=stream,
            cluster=(p.s, 1, 1),
        )

    kernel._func.__name__ = (
        f"hgemm_split_bf16_n{n}_k{k}_r{rows}_s{split_k}{'_fp32' if fp32_out else ''}"
    )
    launch.compile_hints["waves_per_eu"] = 1  # all 1024 VGPRs
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    return launch
