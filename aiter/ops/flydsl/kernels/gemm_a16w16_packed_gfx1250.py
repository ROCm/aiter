# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fixed-shape packed BF16 projection using the regular split-K exchange."""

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
    RING_DROP,
    WAVE_SIZE,
    WG_BARRIER,
    TdmSplitKPlan,
    _fence,
    _if,
    _likely,
    _local,
    _pin,
    _udiv,
    _vec,
)


def _tdm_splitk_body(x, w, y, sums, m, lds, p, rows):
    raw, i32, i64 = fx.as_ir_value, fx.Int32, fx.Int64
    v4i, v8i = _vec(4, T.i32), _vec(8, T.i32)
    v8b, v16b = _vec(8, T.bf16), _vec(16, T.bf16)
    v4f, v8f = _vec(4, T.f32), _vec(8, T.f32)
    ptr3 = llvm.PointerType.get(address_space=3)

    def order():
        return rocdl.sched_barrier(0)

    def policy(v):
        return ir.IntegerAttr.get(T.i32, v)

    wave = _local(i32(rocdl.wave_id()))
    lane = i32(fx.thread_idx.x) & (WAVE_SIZE - 1)

    def signal_cluster():
        leader = _likely(_local(wave) == 0)
        _if(leader, lambda: rocdl.s_barrier_signal(CLUSTER_BARRIER))

    signal_cluster()
    cl, rank = i32(rocdl.cluster_id_x(T.i32)), i32(rocdl.cluster_workgroup_id_x())
    # ---- place of this workgroup: K peer, row group, column group
    assert (p.k, p.s, p.cm, p.cn, p.mr, p.ph, p.pairs) == (
        7168,
        7,
        1,
        2,
        1,
        2,
        0,
    )
    assert (p.cols, p.wide, p.nb, p.own, p.extra, p.groups) == (
        16,
        p.n // 32,
        7,
        1,
        0,
        1,
    )
    peer, rest = rank % p.s, _udiv(rank, p.s)
    row_peer, col_peer = rest % p.cm, _udiv(rest, p.cm)
    assert p.n in (2048, 3072, 3584)
    assert p.sum_bytes == 4096 and p.group_bytes == 172032 and p.cs == 14
    tiles = p.n // 512
    blocks = 1 if tiles == 4 else 2
    # Wave z owns peer z and (when present) z+4. Nonowners use OOB offsets.
    owner = (wave == peer) if blocks == 1 else (wave == (peer & 3)) & (peer < tiles)
    row0 = i32(0)

    def column(t):
        assert t == 6
        b = wave if blocks == 1 else peer
        return owner, ((cl * tiles + b) * 2 + col_peer) * 16

    def wrap(v):
        return (v >= p.s).select(v - p.s, v)

    def barrier():
        rocdl.s_barrier_signal(WG_BARRIER)
        rocdl.s_barrier_wait(WG_BARRIER)
        order()

    def buffer(ptr, size):
        return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, num_records_bytes=size))

    desc = buffer(w, i64(p.n * 14336))

    def offset(t):
        addr = (((cl * 7 + peer) * tiles + t) * 2 + col_peer) * 32768
        if blocks == 1:
            return raw(_fence(addr + lane * 16))
        return raw(_fence((t < tiles).select(addr + lane * 16, i32(RING_DROP))))

    wi = [offset(wave + z * 4) for z in range(blocks)]
    wk0 = raw(i32(0))

    def weight(j, z):
        stride = 512
        v = [
            raw_rocdl.raw_ptr_buffer_load(
                v4i,
                desc,
                # nuw: LLVM then puts the constant into the instruction. Without it every load
                # gets an add, and the reuse of its register waits for the address translation
                arith.addi(
                    wi[z],
                    raw(i32((2 * j + u) * stride)),
                    overflow_flags=arith.IntegerOverflowFlags.nuw,
                ),
                wk0,
                aux=policy(1),
            )
            for u in range(2)
        ]
        return llvm.bitcast(v16b, llvm.shufflevector(v8i, *v, list(range(8))))

    # Overlap independent reads of the immutable weight with the entry wait.
    early = (8 if rows == 8 else 4) if blocks == 1 else 2
    pending = {(j, z): weight(j, z) for j in range(early) for z in range(blocks)}
    order()
    cluster_wait()
    order()

    def tensor_load(dst, addr, mask, width, valid, rows):
        words = [
            mask,
            width << 16,
            valid << 16,
            i32(p.pitch << 16),
            i32(rows),
            i32(row_bytes),
            i32(1 << 16),
            i32(0),
        ]
        g1 = vector.from_elements(v8i, [raw(v) for v in words])
        lo = i32(arith.trunci(T.i32, raw(addr)))
        hi = i32(arith.trunci(T.i32, arith.shrui(raw(addr), raw(i64(32)))))
        words = (i32(1), dst, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        g0 = vector.from_elements(v4i, [raw(v) for v in words])
        rocdl.tensor_load_to_lds(g0, g1, z4, z4, z8, cache_policy=0)
        # Keep a vector no-op adjacent to every gfx1250 tensor issue.
        rocdl.sched_barrier(0)
        llvm.inline_asm(None, [], "v_nop", "", has_side_effects=True)
        rocdl.sched_barrier(0)

    # Slots 0 and 2 in each group of four hold the two activation tiles.
    assert (p.pitch, p.tile, p.lds) == (1040, 16640, 299520)
    row_bytes = 14336
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()
    k0 = peer * 2048
    xb = i64(fx.ptrtoint(x)) + i64(k0)

    def slot(i):
        return lds + (wave * 4 + i) * p.tile

    # Only the two wave-private X packets use TDM. Start W while they arrive.
    for h in range(2):
        tensor_load(slot(2 * h), xb + h * 1024, i32(0), i32(1024), m, rows)
    order()
    lane_at = (lane & (rows - 1)) * p.pitch + (lane >> 4) * 16
    regs = [_fence(slot(2 * i) + lane_at) for i in range(2)]

    def read(i, j):
        return llvm.shufflevector(
            v16b,
            *[
                llvm.load(
                    v8b,
                    llvm.inttoptr(ptr3, raw(regs[i] + (j * 64 + v * 32))),
                    alignment=16,
                )
                for v in range(2)
            ],
            list(range(16)),
        )

    if rows == 8:
        lead, look = (28, 8) if p.n == 3072 else (25, 16)
    else:
        lead, look = 22, 12
    if blocks == 1:
        lead, look = 32, 32
    for j in range(early, lead):
        for z in range(blocks):
            pending[j, z] = weight(j, z)
    acc = [raw(fx.full(8, 0.0, fx.Float32)) for z in range(blocks)]
    order()
    rocdl.s_wait_tensorcnt(0)
    order()
    if blocks == 1 and rows == 8:
        for h in range(2):
            if h:
                order()
            acts = {j: read(h, j) for j in range(12)}
            order()
            for j in range(16):
                k = h * 16 + j
                acc[0] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                    v8f, pending.pop((k, 0)), acts.pop(j), acc[0]
                )
                if j + 12 < 16:
                    acts[j + 12] = read(h, j + 12)
                order()
            assert not acts
    else:
        acts = {j: read(j // 16, j % 16) for j in range(look)}
        order()
        for j in range(32):
            xreg = acts.pop(j)
            for z in range(blocks):
                acc[z] = raw_rocdl.wmma_f32_16x16x32_bf16_(
                    v8f, pending.pop((j, z)), xreg, acc[z]
                )
                if j + lead < 32:
                    pending[j + lead, z] = weight(j + lead, z)
            if j + look < 32:
                q = j + look
                acts[q] = read(q // 16, q % 16)
            order()
    assert not acts and not pending
    order()
    own = acc[0] if blocks == 1 else arith.select(raw(peer < 4), acc[0], acc[1])

    ldy = p.n * p.yb
    y_rsrc, sums_rsrc = buffer(y, i64(m) * ldy), buffer(sums, i64(p.workspace))
    sums_at = ((cl * p.cm + row_peer) * p.cn + col_peer) * p.group_bytes
    # Dead rows have neither a writer nor a reader.
    live = (lane & 15) < m
    idx = ((lane & 7) + (lane >> 4) * 8) if rows == 8 else lane
    at = _fence(idx * 16)
    targets = [wave] if blocks == 1 else [wave, wave + 4]

    def remote(t):
        valid = (t != peer) if blocks == 1 else ((t != peer) & (t < tiles))
        return _fence((valid & live).select(at, i32(RING_DROP)))

    lane_sums = [remote(t) for t in targets]
    lane_rx = _fence((owner & live).select(at, i32(RING_DROP)))
    lane_y = _fence((lane & 15) * ldy + (lane >> 4) * (8 * p.yb))
    # LLVM otherwise keeps the add instead of an instruction offset
    nuw = arith.IntegerOverflowFlags.nuw

    def add(v, c):
        return arith.addi(raw(v), raw(i32(c)), overflow_flags=nuw)

    def split(v, h):
        half = llvm.shufflevector(v4f, v, v, list(range(4 * h, 4 * h + 4)))
        return llvm.bitcast(v4i, half)

    def merge(lo, hi):
        lo, hi = llvm.bitcast(v4f, lo), llvm.bitcast(v4f, hi)
        return llvm.shufflevector(v8f, lo, hi, list(range(8)))

    # 16-byte slack avoids a slow aligned store pattern on fully live rows.
    def slot(target, sender):
        if blocks == 1:
            target = (target - sender + 7) & 3
            return sums_at + (target * 7 + sender) * 4096 + 16
        return sums_at + (target * 7 + sender) * 2048 + 16

    send_at = [rocdl.readfirstlane(T.i32, raw(slot(t, peer))) for t in targets]

    def send(z):
        for h in range(2):
            raw_rocdl.raw_ptr_buffer_store(
                split(acc[z], h),
                sums_rsrc,
                add(lane_sums[z], h * (rows * 32)),
                send_at[z],
                aux=policy(CPOL_DEV | 3),
            )

    def fetch(at, a):
        """Row block a of the sums at `at`."""
        return [
            raw_rocdl.raw_ptr_buffer_load(
                v4i,
                sums_rsrc,
                add(lane_rx, a * 1024 + h * (rows * 32)),
                raw(at),
                aux=policy(CPOL_DEV),
            )
            for h in range(2)
        ]

    def _keep_s(v):
        llvm.inline_asm(None, [raw(v)], "", "s", has_side_effects=True)

    out_pins = []

    def output(t, a, total, record=True):
        """Row block a of this wave; outside of Y the offset is past the buffer."""
        inside, col = column(t)
        to = raw(
            _local(inside.select(col * p.yb + (row0 + a * 16) * ldy, i32(RING_DROP)))
        )
        v = (
            [llvm.bitcast(v4i, arith.truncf(v8b, total))]
            if p.yb == 2
            else [split(total, h) for h in range(2)]
        )
        for h, piece in enumerate(v):
            raw_rocdl.raw_ptr_buffer_store(
                piece, y_rsrc, add(lane_y, h * 16), to, aux=policy(0)
            )
            if record:
                out_pins.append(("v", piece))
        if record:
            out_pins.append(("s", to))
        return v, to

    arrived_other = [[[] for _ in range(p.mr)] for _ in range(p.own)]
    rx_other_at = [[None] * (p.s - 1) for _ in range(p.own)]
    rx_pins = []

    def prep_receive():
        """Compute partial-sum addresses before cluster_wait so SALU hides behind peer skew."""
        for t in range(p.extra, p.sends):
            _, r, i = p.step(t)
            sender = wrap(peer + (p.s - 1 - i))
            # Same source order as the branch and the same FP32 additions.
            rx_other_at[r][i] = _local(slot(peer, sender))

    def issue_receive():
        for r in range(p.own):
            for a in range(p.mr):
                for i in range(p.s - 1):
                    o = rx_other_at[r][i]
                    arrived_other[r][a].append(fetch(o, a))
                    rx_pins.append(o)

    def finish_own(r, a):
        t = p.nb - p.own + r
        s_acc = None
        for got in arrived_other[r][a]:
            v = merge(*got)
            s_acc = v if s_acc is None else arith.addf(s_acc, v)
        output(t, a, arith.addf(own, s_acc))
        order()

    for z in range(blocks):
        send(z)
    order()
    for z in range(blocks):
        _pin(acc[z])
        _keep_s(send_at[z])
    rocdl.s_wait_storecnt(0)
    barrier()
    signal_cluster()
    order()
    prep_receive()
    _pin(lane_y)
    order()
    cluster_wait()
    order()
    issue_receive()
    order()
    for v in rx_pins:
        _keep_s(v)
    order()

    for v in lane_sums:
        _pin(v)

    for r in range(p.own):
        for a in range(p.mr):
            finish_own(r, a)
    order()
    for kind, v in out_pins:
        if kind == "v":
            _pin(v)
        else:
            _keep_s(v)


def build_gemm_tdm_splitk_gfx1250(
    n: int,
    k: int,
    groups_m: int,
    tile_m: int,
    cluster_m: int,
    cluster_n: int,
    split_k: int,
    phases: int,
    pairs: bool,
    fp32_out: bool,
    rows: int,
    device_id: int = 0,
):
    if (
        k,
        groups_m,
        tile_m,
        cluster_m,
        cluster_n,
        split_k,
        phases,
        pairs,
        fp32_out,
    ) != (7168, 1, 64, 1, 2, 7, 2, False, False) or n not in (2048, 3072, 3584):
        raise ValueError("expected packed BF16 [2048, 3072 or 3584] by 7168 weights")
    if rows not in (8, 16):
        raise ValueError("packed projection needs 8 or 16 rows")
    p = TdmSplitKPlan(
        n,
        k,
        groups_m,
        tile_m,
        cluster_m,
        cluster_n,
        split_k,
        phases,
        pairs,
        4 if fp32_out else 2,
    )

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(
        x: fx.Pointer, w: fx.Pointer, y: fx.Pointer, sums: fx.Pointer, m: fx.Int32
    ):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        _tdm_splitk_body(
            x, w, y, sums, m, fx.Int32(fx.ptrtoint(shared.data.ptr)), p, rows
        )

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
            x, w, y, sums, m, value_attrs={"rocdl.cluster_dims": f"{p.cs},1,1"}
        ).launch(
            grid=(p.clusters * p.cs, 1, 1),
            block=(4 * WAVE_SIZE, 1, 1),
            stream=stream,
            cluster=(p.cs, 1, 1),
        )

    kernel._func.__name__ = f"hgemm_packed_v4_m{rows}_n{n}_k7168_c7x1x2"
    launch.compile_hints["waves_per_eu"] = 1  # all 1024 VGPRs
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 8,
    }
    return launch
