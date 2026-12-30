# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Architecture-specific instructions and operand layouts for paged attention."""

import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import Vector as Vec

from ..fmha_dense.fmha_dense_config import (
    RegisterPipelineGfx942,
    RegisterPipelineGfx950,
    _DmaPipeline,
)


def wave_ballot(predicate):
    # FlyDSL lacks a typed wave vote. Branch on the scalar ballot result.
    return fx.Int64(rocdl.ballot(fx.Int64.ir_type, fx.as_ir_value(predicate)))


def _page_rows(pipe, bn, page):
    """Cache one ID per page when K and V traverse the same aligned pages."""
    loads = bn * pipe.d // (pipe.vec * pipe.threads)
    chunks = pipe.d // pipe.vec
    if pipe.pack_k and (page % bn == 0 or bn % page == 0):
        count = max(1, bn // page)
        pipe.loads_per_page = loads // count
        return [i * page for i in range(count)]
    pipe.loads_per_page = 1
    return [(pipe.tid + i * pipe.threads) // chunks for i in range(loads)]


def _load_k(pipe, row, offset, n):
    """Read a native or scaled MFMA operand from the paged K tile."""
    vec = pipe.vec
    if pipe.pack_k:
        lane = pipe.h * n
        # [token group, channel chunk, token, VEC]
        chunk = offset // vec + lane // vec
        off = ((row // 16 * (pipe.d // vec) + chunk) * 16 + row % 16) * vec + lane % vec
        return pipe.lds_load(pipe.k_lds, off, n)
    # Each block repeats the same swizzle. The reduction step occupies
    # disjoint bits from the lane offset, so XOR it into the swizzled lane.
    lane = pipe.lds_col(pipe.lm, pipe.h * n, True)
    parts = []
    for i in range(0, n, vec):
        off = row * pipe.d + (lane ^ (offset + i))
        parts.append(pipe.lds_load(pipe.k_lds, off, min(n, vec)))
    if len(parts) == 1:
        return parts[0]
    return Vec.from_elements([v[j] for v in parts for j in range(vec)], pipe.elem)


class BatchPrefillGfx942(RegisterPipelineGfx942):
    """CDNA3 uses register copies and native FP8 MFMA."""

    fp8_dtype = torch.float8_e4m3fnuz
    fp8_p_shift = 7.0  # FNUZ tops out at 240, so 128 is the largest power of two.
    load_k = _load_k

    @staticmethod
    def lane_k(fp8, m, d, block_n):
        return 8 if fp8 else 4

    def _configure(self, bn, wide_k_load):
        super()._configure(bn, wide_k_load)
        # Paged loads use 128-bit vectors, including the synchronous path.
        self.dma_k = self.dma_v = False

    def commit_copy(self):
        pass

    @staticmethod
    def register_tile(d, fp8, packed, page, small, left):
        """Return the key tile and K/V prefetch steps, or use the common pipeline."""
        # With few workgroups, 64 query rows give short windows more parallelism.
        if small and (packed or 0 <= left < 512):
            return None
        if packed and fp8 and d == 256:
            return None
        if d == 256 and not fp8:
            # Overlap two half-width K and V loads without exceeding 64 KiB of LDS.
            if not packed and page >= 64:
                return 64, (128, 32)
            return 32, (d, 32)
        n = 32 if packed and (fp8 or left >= 0) else 64
        return n, (d, n)

    def page_rows(self, bn, page):
        if not self.steps:
            return _page_rows(self, bn, page)
        assert self.m == 32
        # Cache only IDs common to the K and V load schedules. For other
        # layouts each vector looks up its page after clamping the token.
        loads = bn * self.d // (self.vec * self.threads)
        self.grouped = page == 1 and self.k_step == self.d and loads % 4 == 0
        self.loads_per_page = 1
        if self.grouped:
            return [self._k_coords(i)[0] for i in range(loads)]
        if self.packed and self.fp8 and self.d == 128 and page == 16:
            return [
                (self.tid + i * self.threads) // self.d * page for i in range(loads)
            ]
        if self.packed and not self.fp8 and page == 16 and self.k_step == self.d:
            self.loads_per_page = self.d * page // (self.threads * self.vec)
            return [i * page for i in range(bn // page)]
        return [0] if page % bn == 0 else []

    def _load(self, is_v, token, col, width, later, i):
        # K is prefetched one tile ahead of V, except later parts of split K.
        pages = self.current if is_v or later else self.next_page
        slot = i // self.loads_per_page if len(pages) > 1 else 0
        page = pages[slot] if pages else None
        return self.gload(is_v, token, col, width, page)

    def _k_coords(self, i):
        c = self.tid + i * self.threads
        if self.grouped:
            # Match the four rows read by _v_groups so both loads reuse page IDs.
            r = (self.tid + i // 4 * self.threads) // self.chunks * 4 + i % 4
            return r, (c % self.chunks) ^ (r & self.k_xor)
        if self.packed:
            # Assign a group of 16 lanes to adjacent tokens of a packed chunk.
            row = c // (16 * self.chunks) * 16 + c % 16
            chunk = c // 16 % self.chunks
        else:
            row = c // self.chunks
            chunk = (c % self.chunks) ^ (row & self.k_xor)
        return row, chunk

    def _fetch_k(self, kv0, part=0):
        regs = []
        for i in range(self.k_slot // (self.threads * self.vec)):
            row, chunk = self._k_coords(i)
            col = chunk * self.vec + part * self.k_step
            regs.append(self._load(False, kv0 + row, col, self.vec, part > 0, i))
        return regs

    def _write_k(self, regs, part=0):
        if not self.packed and not self.grouped:
            return super()._write_k(regs, part)
        for i, reg in enumerate(regs):
            row, chunk = self._k_coords(i)
            off = row * self.k_step + (chunk ^ (row & self.k_xor)) * self.vec
            dst = self.k_lds + off + (part % 2) * self.k_slot
            fx.make_view(dst, fx.make_layout(self.vec, 1)).store(reg)

    def _fetch_v(self, kv0):
        if not self.packed:
            return [
                [
                    self._load(
                        True, kv0 + group * 4 + j, col, self.pack, False, i * 4 + j
                    )
                    for j in range(4)
                ]
                for i, (group, col) in enumerate(self._v_groups())
            ]
        regs = []
        for i in range(self.v_slot // (self.vec * self.threads)):
            c = self.tid + i * self.threads
            row = kv0 + c // self.dv * self.vec
            v = self._load(True, row, c % self.dv, self.vec, False, i)
            if not self.masked:
                regs.append(v)
                continue
            # A partially filled page can contain NaNs after the last key.
            # Clear invalid high bytes within each 32-bit word before PV.
            words = v.bitcast(fx.Uint32)
            per_word = 32 // self.elem.width
            packed = []
            for j in range(4):
                n = self.kv_len - row - j * per_word
                shift = fx.Uint32((per_word - n) * self.elem.width) & fx.Uint32(31)
                partial = fx.Uint32(0xFFFFFFFF) >> shift
                word = (n < per_word).select(words[j] & partial, words[j])
                packed.append((n > 0).select(word, fx.Uint32(0)))
            regs.append(Vec.from_elements(packed, fx.Uint32).bitcast(self.elem))
        return regs

    def _write_v(self, regs, part=0):
        if not self.packed:
            return super()._write_v(regs, part)
        if self.fp8:
            # Store FP8 as key quartets to avoid a 16-byte LDS bank stride.
            for i, reg in enumerate(regs):
                c = self.tid + i * self.threads
                for j in range(self.vec // 4):
                    group = c // self.dv * (self.vec // 4) + j
                    off = (group * self.dv + c % self.dv) * 4
                    dst = self.v_lds + off + (part % 2) * self.v_slot
                    values = Vec.from_elements(
                        [reg[j * 4 + t] for t in range(4)], self.elem
                    )
                    fx.make_view(dst, fx.make_layout(4, 1)).store(values)
            return
        for i, reg in enumerate(regs):
            off = (self.tid + i * self.threads) * self.vec
            dst = self.v_lds + off + (part % 2) * self.v_slot
            fx.make_view(dst, fx.make_layout(self.vec, 1)).store(reg)

    def _read_four(self, row, col):
        if not self.packed:
            return super()._read_four(row, col)
        if self.fp8:
            group = row % self.v_step // 4
            off = (group * self.dv + col) * 4 + (row // self.v_step % 2) * self.v_slot
            return self.lds_load(self.v_lds, off, 4)
        group = row % self.v_step // self.vec
        off = (group * self.dv + col) * self.vec + row % self.vec
        off = off + (row // self.v_step % 2) * self.v_slot
        return self.lds_load(self.v_lds, off, 4)

    def cast_p(self, p):
        if not self.steps or self.elem != fx.BFloat16:
            return p.to(self.elem)
        # P is finite and nonnegative. Pack the upper halfwords after
        # round-to-nearest-even, without four separate NaN fixups.
        bits = p.bitcast(fx.Uint32)
        rounded = bits + ((bits >> 16) & 1) + 0x7FFF
        halves = rounded.bitcast(fx.BFloat16)
        return halves.shuffle(halves, [1, 3, 5, 7])


class BatchPrefillGfx950(RegisterPipelineGfx950):
    """CDNA4 uses 128-bit async copies, transposed LDS reads and scaled FP8."""

    fp8_dtype = torch.float8_e4m3fn
    fp8_p_shift = 8.0
    page_rows = _page_rows
    load_k = _load_k

    @staticmethod
    def lane_k(fp8, m, d, block_n):
        # f8f6f4 consumes 32 values per lane. Both products need full tiles.
        kd = 32 * 64 // m
        return 32 if fp8 and d % kd == 0 and block_n % kd == 0 else 8

    def _configure(self, bn, wide_k_load):
        super()._configure(bn, wide_k_load)
        self.dma_k = self.dma_v = self.aligned_loads

    def make_mfma(self, k, c_frag):
        if self.fp8 and self.m * k // 64 == 8:
            return _DmaPipeline.make_mfma(self, k, c_frag)
        return super().make_mfma(k, c_frag)

    def commit_copy(self):
        if self.dma_v:
            # FlyDSL has no typed API for grouping asynchronous LDS copies.
            rocdl.asyncmark()

    def read_v(self, col, c, n, acc_row):
        # Split the XOR swizzle into lane and constant offsets. This keeps
        # the D256 inner loop from recomputing the lane address per read.
        lane = self.lds_col(self.y, self.vc, False)
        acc = self.m * self.m // 64
        values = []
        for i in range(0, n, self.tr_n):
            f = c * n + i
            row = f // acc * self.m + acc_row(f % acc)
            off = (row + self.y) * self.dv + (lane ^ self.lds_col(row, col, False))
            frag = fx.make_rmem_tensor(self.tr_n, self.elem)
            src = fx.make_view(self.v_lds + off, fx.make_layout(self.tr_n, 1))
            fx.copy(self.tr_atom, src, frag)
            v = Vec(frag.load())
            values.extend(v[j] for j in range(self.tr_n))
        return Vec.from_elements(values, self.elem)

    def cast_p(self, p):
        return p.to(self.elem)


CONFIGS = {"gfx942": BatchPrefillGfx942, "gfx950": BatchPrefillGfx950}
