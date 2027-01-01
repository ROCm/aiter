# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Batched BF16 GEMM for gfx1250: Y[b] = X[b] @ W[b]^T with a W[b] that fits in the registers of a workgroup."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import arith, llvm, vector
from flydsl._mlir.dialects import rocdl as raw_rocdl
from flydsl.expr import rocdl, tdm_ops
from flydsl.expr.typing import T

from .gemm_a16w16_tdm_gfx1250 import _fence, _for, _if, _local, _udiv, _vec
from .gemm_common_gfx1250 import prefetch_kernel_code

WAVE_SIZE = 32
CUS = 256
LDS_BYTES = 320 * 1024
MAX_SLOTS = 7
PAD = 32  # bytes after every LDS row: the 16 rows of a fragment then lie on different banks
WG_BARRIER = -1


class BatchedPlan:
    """Compile-time layout. A workgroup owns ``tile_n`` columns of one batch and goes through its rows, ``tile_m`` at a time.

    LDS: ``slots`` X tiles, then ``slots`` Y tiles. W lies over the last slots until it is in the registers.
    """

    def __init__(self, n, k, tile_m, tile_n, waves_m, slots, w_k_contiguous):
        waves_n = 4 // waves_m
        self.n, self.k, self.tm, self.tn = n, k, tile_m, tile_n
        self.wm, self.wn, self.k_rows = waves_m, waves_n, w_k_contiguous
        self.rm, self.rn = tile_m // waves_m, tile_n // waves_n  # of a wave
        self.mr, self.nr, self.ks = self.rm // 16, self.rn // 16, k // 32
        self.w_rows, w_cols = (tile_n, k) if w_k_contiguous else (k, tile_n)
        self.x_width, self.w_width, self.y_width = k * 2, w_cols * 2, tile_n * 2
        self.x_slot = tile_m * (self.x_width + PAD)
        self.y_slot = tile_m * (self.y_width + PAD)
        self.w_size = self.w_rows * (self.w_width + PAD)
        self.slots = slots
        self.y_at = slots * self.x_slot
        self.lds = self.y_at + slots * self.y_slot
        self.w_at = self.lds - self.w_size
        # X tiles that can come in while W is still in the LDS
        self.early = min(self.w_at // self.x_slot, slots - 1)
        vgprs = 8 * (
            self.nr * self.ks + self.mr * self.ks + self.mr * self.nr
        )  # W, X tile, sums
        widths = (self.x_width, self.w_width, self.y_width)
        if (
            waves_m not in (1, 2)
            or n % tile_n
            or tile_m % 32
            or tile_m % (16 * waves_m)
            or tile_n % (32 * waves_n)
            or k % 32
            or self.w_rows % 4
            or any(v & (v - 1) or not 128 <= v <= 1024 for v in widths)
            or not 3 <= slots <= MAX_SLOTS
            or self.lds > LDS_BYTES
            or self.early < 1
            or vgprs > 900
        ):
            raise ValueError(
                f"batched TDM GEMM does not support N={n} K={k} {tile_m=} {tile_n=} {waves_m=} {slots=}"
            )


def _batched_body(x, w, y, args, lds, p):
    raw, i32, i64 = fx.as_ir_value, fx.Int32, fx.Int64
    m, groups, workgroups, x_row, x_batch, w_row, w_batch, y_row, y_batch = args
    v8b, v16b, v8f = _vec(8, T.bf16), _vec(16, T.bf16), _vec(8, T.f32)
    v4i, v8i = _vec(4, T.i32), _vec(8, T.i32)
    ptr3 = llvm.PointerType.get(address_space=3)
    wave, lane = i32(rocdl.wave_id()), fx.thread_idx.x & 31
    wave_m, wave_n = (wave >> 1, wave & 1) if p.wm == 2 else (i32(0), wave)
    zero = raw(fx.full(8, 0.0, fx.Float32))
    z4, z8 = tdm_ops._zero_dgroup_v4i32(), tdm_ops._zero_dgroup_v8i32()

    # Raw LLVM for the LDS: every access is 16 bytes from a register of its own plus a constant offset, and a
    # fragment stays one SSA value from its load to its WMMAs
    def fragment(base, offset):
        """16 rows x 32 columns of 2 bytes; a lane holds 2 x 8 neighbours of one row."""
        halves = (llvm.inttoptr(ptr3, raw(base + at)) for at in (offset, offset + 32))
        halves = [llvm.load(v8b, half, alignment=16) for half in halves]
        return llvm.shufflevector(v16b, *halves, list(range(16)))

    def tensor(op, at, addr, width, valid, rows, stride, padded):
        """Tensor load or store of `rows` rows of `width` bytes, `valid` of them inside the tensor."""
        # all words of the descriptor by hand: the valid rows, the strides and both addresses are run-time values
        # a load skips PAD bytes of the LDS after every row, a store clips them
        pad = 1 << 20 | (width.bit_length() - 4) << 22 | (PAD // 4 - 1) << 25
        tile = width if padded else width + PAD
        words = [i32(pad if padded else 0), i32(width << 16), valid << 16]
        words += [i32(tile << 16), rows, stride, i32(1 << 16), i32(0)]
        g1 = vector.from_elements(v8i, [raw(v) for v in words])
        lo = i32(arith.trunci(T.i32, raw(addr)))
        hi = i32(arith.trunci(T.i32, arith.shrui(raw(addr), raw(i64(32)))))
        words = (i32(1), at, lo, (hi & 0x01FFFFFF) | i32(-(1 << 31)))
        g0 = vector.from_elements(v4i, [raw(v) for v in words])
        rocdl.sched_barrier(0)
        op(g0, g1, z4, z4, z8, cache_policy=0)
        # gfx1250 context-save & branch-after-TDM workaround: immediate V_NOP keeping g0/g1 live.
        rocdl.sched_barrier(0)
        llvm.inline_asm(None, [g0, g1], "v_nop", "s,s", has_side_effects=True)
        rocdl.sched_barrier(0)

    def meet():
        """Everything this wave did in the LDS is done before any wave goes on."""
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(WG_BARRIER)
        rocdl.s_barrier_wait(WG_BARRIER)
        rocdl.sched_barrier(0)

    # ---- the workgroups go round the groups (a batch, tile_n columns); those of one group share its rows evenly
    wg = i32(fx.block_idx.x)
    turn = _udiv(wg, groups)
    group = wg - turn * groups
    peers = _udiv(workgroups + groups - 1 - group, groups)
    tiles = _udiv(m + p.tm - 1, p.tm)
    first = _udiv(turn * tiles, peers)
    last = _udiv((turn + 1) * tiles, peers)
    end = fx.min(last * p.tm, m)
    cols = p.n // p.tn
    batch = _udiv(group, cols)
    col = (group - batch * cols) * p.tn
    x0, y0, w0 = (i64(fx.ptrtoint(t)) for t in (x, y, w))
    x0 = x0 + i64(batch) * i64(x_batch)
    y0 = y0 + i64(batch) * i64(y_batch) + i64(col * 2)
    w0 = w0 + i64(batch) * i64(w_batch)
    w0 = w0 + i64(col) * i64(w_row if p.k_rows else i32(2))

    # ---- waves 0 and 1 load the halves of the X tiles, waves 2 and 3 store those of Y
    half = (wave & 1) * (p.tm // 2)
    # As a constant this bound turns the clamp of `valid` into v_med3_i32 and the descriptor into VGPR copies
    half_rows = _local(i32(p.tm // 2))
    loads = _local(wave) < 2

    def rows_of(tile):
        """First row of this wave's half of an X or Y tile, and how many of its rows are this workgroup's."""
        start = tile * p.tm + half
        return start, fx.max(i32(0), fx.min(half_rows, end - start))

    def load_x(tile, slot_at):
        start, valid = rows_of(tile)
        start = (valid > 0).select(start, i32(0))
        at = lds + slot_at + half * (p.x_width + PAD)
        addr = x0 + i64(start) * i64(x_row)
        op = rocdl.tensor_load_to_lds
        tensor(op, at, addr, p.x_width, valid, half_rows, x_row, True)

    def store_y(tile, slot_at):
        start, valid = rows_of(tile)
        at = lds + p.y_at + slot_at + half * (p.y_width + PAD)
        addr = y0 + i64(start) * i64(y_row)
        op = rocdl.tensor_store_from_lds
        args = op, at, addr, p.y_width, valid, valid, y_row, False
        _if(valid > 0, lambda: tensor(*args))

    # ---- the first requests go out before anything else
    quarter = p.w_rows // 4
    at = lds + p.w_at + wave * (quarter * (p.w_width + PAD))
    addr = w0 + i64(wave * quarter) * i64(w_row)
    op, rows = rocdl.tensor_load_to_lds, i32(quarter)
    tensor(op, at, addr, p.w_width, rows, rows, w_row, True)

    def load_first(begin, stop):
        for s in range(begin, stop):
            load_x(first + s, i32(s * p.x_slot))

    _if(loads, lambda: load_first(0, p.early))
    rocdl.sched_barrier(0)
    prefetch_kernel_code(4)
    rocdl.sched_barrier(0)

    # ---- W to the registers
    _if(
        loads,
        lambda: rocdl.s_wait_tensorcnt(p.early),
        lambda: rocdl.s_wait_tensorcnt(0),
    )
    meet()
    pitch = p.w_width + PAD
    base = lds + p.w_at + (lane & 15) * pitch + (lane >> 4) * 16
    base = _fence(base + wave_n * p.rn * (pitch if p.k_rows else 2))
    if p.k_rows:
        w_frag = [
            [fragment(base, b * 16 * pitch + s * 64) for s in range(p.ks)]
            for b in range(p.nr)
        ]
    else:
        # The rows of W go along N. A product with half an identity matrix turns 16 x 16 values so that a lane
        # holds neighbours along K. That takes an eighth of the LDS reads of loads that gather single values.
        at = (lane & 15) - (lane >> 4) * 8
        ones = [
            ((at >> 1) == q).select((at & 1) * 0x3F7FC080 + 0x3F80, i32(0))
            for q in range(4)
        ]
        ones = vector.from_elements(v4i, [raw(v) for v in ones])
        halves = llvm.bitcast(v8b, ones), llvm.bitcast(v8b, z4)
        eye = [
            llvm.shufflevector(v16b, *pair, list(range(16)))
            for pair in (halves, halves[::-1])
        ]
        w_half, parts = {}, {}
        for kb in range(p.k // 16):
            for q in range(p.nr // 2):
                parts[kb, q] = fragment(base, kb * 16 * pitch + q * 64)
        rocdl.sched_barrier(0)
        # raw WMMAs, here and below: fx.mma_atom_call takes tensors, the operands are vector values. Products with
        # 0 and 1 are exact: the BF16 result, which is cut off, will do here
        for (kb, q), part in parts.items():
            for i in range(2):
                w_half[q * 2 + i, kb] = raw_rocdl.wmma_bf16f32_16x16x32_bf16_(
                    v8b, part, eye[i], zero
                )
        w_frag = [
            [
                llvm.shufflevector(
                    v16b, w_half[b, 2 * s], w_half[b, 2 * s + 1], list(range(16))
                )
                for s in range(p.ks)
            ]
            for b in range(p.nr)
        ]
    rocdl.sched_barrier(0)
    if p.early < p.slots - 1:  # the other X tiles go where W was
        meet()
        _if(loads, lambda: load_first(p.early, p.slots - 1))
        rocdl.sched_barrier(0)
    rocdl.s_wait_tensorcnt(p.slots - 2)
    meet()
    s = p.slots - 1
    _if(loads, lambda: load_x(first + s, i32(s * p.x_slot)))
    rocdl.sched_barrier(0)

    # ---- one turn: X tile `tile` from its slot times W into the Y slot, then refill the slot and store Y
    x_pitch, y_pitch = p.x_width + PAD, p.y_width + PAD
    x_lane = lds + wave_m * (p.rm * x_pitch) + (lane & 15) * x_pitch
    x_lane = _fence(x_lane + (lane >> 4) * 16)
    y_lane = lds + p.y_at + wave_m * (p.rm * y_pitch) + wave_n * (p.rn * 2)
    y_lane = _fence(y_lane + (lane & 15) * y_pitch + (lane >> 4) * 16)

    def turn_body(t, state):
        slot = i32(state[0])
        px, py = _fence(x_lane + slot * p.x_slot), _fence(y_lane + slot * p.y_slot)
        x_frag = [
            [fragment(px, a * 16 * x_pitch + s * 64) for s in range(p.ks)]
            for a in range(p.mr)
        ]
        rocdl.sched_barrier(0)  # LLVM would load one K step at a time and wait for each
        for a in range(p.mr):
            sums = [zero] * p.nr
            for s in range(p.ks):
                for b in range(p.nr):
                    operands = w_frag[b][s], x_frag[a][s], sums[b]
                    sums[b] = raw_rocdl.wmma_f32_16x16x32_bf16_(v8f, *operands)
            for b in range(p.nr):
                to = llvm.inttoptr(ptr3, raw(py + (a * 16 * y_pitch + b * 32)))
                # a WMMA with a BF16 result cuts it off, this rounds
                llvm.store(arith.truncf(v8b, sums[b]), to, alignment=16)
        rocdl.sched_barrier(0)
        # waves 0, 1: the next X tile is in. Waves 2, 3: the Y tile that was in the next slot is stored
        rocdl.s_wait_tensorcnt(p.slots - 2)
        meet()
        _if(
            loads,
            lambda: load_x(first + t + p.slots, slot * p.x_slot),
            lambda: store_y(first + t, slot * p.y_slot),
        )
        rocdl.sched_barrier(0)
        return [(slot + 1 == p.slots).select(i32(0), slot + 1)]

    _for(last - first, [i32(0)], turn_body)
    rocdl.s_wait_tensorcnt(0)


@functools.lru_cache(maxsize=128)
def build_batched_gemm_bf16_tdm_gfx1250(
    n: int,
    k: int,
    tile_m: int,
    tile_n: int,
    waves_m: int,
    slots: int,
    w_k_contiguous: bool,
    device_id: int = 0,
):
    p = BatchedPlan(n, k, tile_m, tile_n, waves_m, slots, w_k_contiguous)

    @fx.struct
    class SharedStorage:
        data: fx.Array[fx.BFloat16, p.lds // 2, 256]

    @flyc.kernel
    def kernel(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        m: fx.Int32,
        groups: fx.Int32,
        workgroups: fx.Int32,
        x_row: fx.Int32,
        x_batch: fx.Int32,
        w_row: fx.Int32,
        w_batch: fx.Int32,
        y_row: fx.Int32,
        y_batch: fx.Int32,
    ):
        shared = fx.SharedAllocator(static=True).allocate(SharedStorage).peek()
        lds = fx.Int32(fx.ptrtoint(shared.data.ptr))
        args = (
            m,
            groups,
            workgroups,
            x_row,
            x_batch,
            w_row,
            w_batch,
            y_row,
            y_batch,
        )
        _batched_body(x, w, y, args, lds, p)

    @flyc.jit
    def launch(
        x: fx.Pointer,
        w: fx.Pointer,
        y: fx.Pointer,
        m: fx.Int32,
        groups: fx.Int32,
        workgroups: fx.Int32,
        x_row: fx.Int32,
        x_batch: fx.Int32,
        w_row: fx.Int32,
        w_batch: fx.Int32,
        y_row: fx.Int32,
        y_batch: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x,
            w,
            y,
            m,
            groups,
            workgroups,
            x_row,
            x_batch,
            w_row,
            w_batch,
            y_row,
            y_batch,
        ).launch(grid=(workgroups, 1, 1), block=(4 * WAVE_SIZE, 1, 1), stream=stream)

    kernel._func.__name__ = (
        f"batched_gemm_bf16_tdm_n{n}_k{k}_t{tile_m}x{tile_n}_w{waves_m}x{4 // waves_m}_s{slots}"
        f"{'' if w_k_contiguous else '_wt'}"
    )
    launch.compile_hints["waves_per_eu"] = 1  # all 1024 VGPRs
    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": True,
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
    return launch
