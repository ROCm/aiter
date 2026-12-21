# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Register prefetch and LDS layouts for aligned CDNA3 dense attention."""

import flydsl.expr as fx
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Vector as Vec

from ..fmha_dense_config import GFX942_REBASE_DELTA


def rebase_max(previous, candidate):
    """Rescale the wave when any row exceeds the BF16 headroom."""
    # FlyDSL 0.6 has no typed wave vote. Branching on the ballot lets
    # the entire wave skip the output rescale for small changes.
    changed = fx.as_ir_value(candidate - previous > GFX942_REBASE_DELTA)
    update = fx.Int64(rocdl.ballot(fx.Int64.ir_type, changed)) != fx.Int64(0)
    return fx.Float32(update.select(candidate, previous)), update


def _transpose_fp8(rows, word, elem):
    """Transpose four packed rows into four columns of four FP8 bytes."""
    a, b, c, d = (row.bitcast(fx.Int32)[word] for row in rows)

    # FlyDSL 0.6 lacks a typed byte permute. Eight v_perm_b32 replace the
    # shifts and ORs emitted for scalar FP8 extracts. Each mask selects four
    # bytes from the concatenation of the low and high source dwords.
    def perm(lo, hi, mask):
        return fx.Int32(rocdl.perm_b32(hi, lo, fx.Int32(mask)))

    interleave_rows = (0x05010400, 0x07030602)
    merge_pairs = (0x05040100, 0x07060302)
    cols = []
    for mask in interleave_rows:
        ab, cd = perm(a, b, mask), perm(c, d, mask)
        cols.extend(perm(ab, cd, pair) for pair in merge_pairs)
    return Vec.from_elements(cols, fx.Int32).bitcast(elem)


class RegisterPipeline:
    """Trace-time helpers. All loops here unroll over static tile dimensions."""

    def __init__(
        self, steps, bn, threads, elem, kv_heads, tid, key, value, gload, lds_load
    ):
        self.k_base, self.k_head, self.k_lds, d = key
        self.v_base, self.v_head, self.v_lds, dv = value
        self.dv, self.blocks = dv, bn // 32
        self.k_step, self.v_step = steps
        self.k_parts, self.v_parts = d // self.k_step, bn // self.v_step
        self.k_slot, self.v_slot = bn * self.k_step, self.v_step * dv
        self.vec = 128 // elem.width
        self.chunks = self.k_step // self.vec
        self.k_xor = (self.chunks & -self.chunks) - 1
        self.pack = min(self.vec, self.v_slot // (4 * threads))
        assert self.k_slot % (threads * self.vec) == 0
        assert (
            self.pack >= self.vec // 4 and self.v_slot % (4 * threads * self.pack) == 0
        )
        self.threads, self.tid, self.elem = threads, tid, elem
        self.k_stride, self.v_stride = kv_heads * d, kv_heads * dv
        self.gload, self.lds_load = gload, lds_load

    def fetch_k(self, kv0, part=0):
        regs = []
        for i in range(self.k_slot // (self.threads * self.vec)):
            c = self.tid + i * self.threads
            r = c // self.chunks
            col = ((c % self.chunks) ^ (r & self.k_xor)) * self.vec + part * self.k_step
            offset = (kv0 + r) * self.k_stride + col
            regs.append(
                self.gload(self.k_base, self.k_head + fx.Int64(offset), self.vec)
            )
        return regs

    def write_k(self, regs, part=0):
        for i, reg in enumerate(regs):
            offset = (self.tid + i * self.threads) * self.vec + (part % 2) * self.k_slot
            fx.make_view(self.k_lds + offset, fx.make_layout(self.vec, 1)).store(reg)

    def _v_groups(self):
        for i in range(self.v_slot // (4 * self.pack * self.threads)):
            c = self.tid + i * self.threads
            yield c // (self.dv // self.pack), (c % (self.dv // self.pack)) * self.pack

    def _fetch_v(self, kv0):
        regs = []
        for group, col in self._v_groups():
            rows = []
            for j in range(4):
                offset = (kv0 + group * 4 + j) * self.v_stride + col
                rows.append(
                    self.gload(self.v_base, self.v_head + fx.Int64(offset), self.pack)
                )
            regs.append(rows)
        return regs

    def _v_offset(self, group, col):
        # Spread vector stores across banks while keeping each key quartet contiguous.
        pack = (col // self.pack) % (self.pack * 4 // self.vec)
        return (group * self.dv + (col ^ (pack * (self.vec // 4)))) * 4

    def _write_v(self, regs, part=0):
        cols = self.vec // 4
        for (group, col), rows in zip(self._v_groups(), regs):
            for j in range(self.pack // cols):
                if self.elem.width == 8:
                    packed = _transpose_fp8(rows, j, self.elem)
                else:
                    packed = Vec.from_elements(
                        [row[j * cols + x] for x in range(cols) for row in rows],
                        self.elem,
                    )
                offset = self._v_offset(group, col + j * cols)
                dst = self.v_lds + (part % 2) * self.v_slot + offset
                fx.make_view(dst, fx.make_layout(self.vec, 1)).store(packed)

    def read_v(self, row, col):
        offset = self._v_offset((row % self.v_step) // 4, col)
        offset = offset + (row // self.v_step % 2) * self.v_slot
        return self.lds_load(self.v_lds, offset, 4)

    def qk(self, kv0, q, zero, mfma, column, lane):
        scores = [zero] * self.blocks
        # Both 32x32 MFMAs reduce one 128-bit vector per step.
        kd, n = self.vec, self.vec // 2
        steps = self.k_step // kd
        for part in range(self.k_parts):
            last = part + 1 == self.k_parts
            regs = self._fetch_v(kv0) if last else self.fetch_k(kv0, part + 1)
            gpu.barrier()
            for b in range(self.blocks):
                row = lane + b * 32
                for step in range(steps):
                    col = column(step * kd, n)
                    chunk = (col // self.vec) ^ (row & self.k_xor)
                    base = (part % 2) * self.k_slot + row * self.k_step
                    off = base + chunk * self.vec + col % self.vec
                    if self.k_parts > 1:
                        k = self.lds_load(self.k_lds, off, n)
                    else:
                        # An explicit pair keeps LLVM from splitting ds_read_b128.
                        if step % 2 == 0:
                            pair = self.lds_load(self.k_lds, off, 2 * n)
                        k = Vec.from_elements(
                            [pair[(step % 2) * n + i] for i in range(n)], self.elem
                        )
                    scores[b] = mfma(k, q[part * steps + step], scores[b])
            if not last:
                self.write_k(regs, part + 1)
        return scores, regs

    def begin_pv(self, v_regs, next_key):
        # Split tiles defer the K prefetch until the last V fragment.
        k_regs = self.fetch_k(next_key) if self.v_parts == 1 else None
        self._write_v(v_regs)
        return k_regs

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, read_v):
        steps = self.v_step // self.vec
        for part in range(self.v_parts):
            last = part + 1 == self.v_parts
            if not last:
                v_regs = self._fetch_v(kv0 + (part + 1) * self.v_step)
            elif self.v_parts > 1:
                k_regs = self.fetch_k(next_key)
            # This also protects the first K slot before the next QK tile.
            gpu.barrier()
            for dt in range(len(acc)):
                for j in range(steps):
                    c = part * steps + j
                    acc[dt] = mfma(read_v(dt, c), p[c], acc[dt])
            if last:
                self.write_k(k_regs)
            else:
                self._write_v(v_regs, part + 1)
        return acc
