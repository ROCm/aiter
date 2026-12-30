# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tile selection and trace-time specializations for varlen attention."""

import flydsl.expr as fx
import torch
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from ..tensor_shim import buf_copy_load, ptr_buf_tensor

WAVE = 64

# (Dqk, Dv) -> (block_n, QK reduction step, PV reduction step).
_REGISTER_TILES = {
    (64, 64): (64, 64, 64),
    (128, 64): (64, 128, 64),
    (128, 128): (64, 128, 64),
    (192, 128): (64, 192, 64),
    (256, 256): (128, 64, 32),
}


def gfx942_varlen_tiles(
    dtype,
    d,
    dv,
    max_q,
    max_k,
    causal,
    dropout,
    allow_register,
    num_heads,
    uneven_q,
    batch_invariant=False,
):
    """Return tile shape, register steps, grid order and buffer eligibility."""
    if batch_invariant:
        # Even a short request can share a batch with a long prefill. Keep
        # the MFMA shape and KV reduction order independent of both maxima.
        return (128, 64, 4), (128, 64), False, True
    tile = _REGISTER_TILES.get((d, dv))
    vit_d80 = dtype == torch.bfloat16 and d == dv == 80 and not causal
    if vit_d80:
        # Four waves cover 128 queries. A 64-key tile keeps two blocks in LDS
        # even with V rounded up to three 32-column MFMA fragments.
        tile = (64, 80, 64)
    if not (allow_register and tile and min(max_q, max_k) >= 128):
        # Round K and V up to whole workgroup loads. Keep the smaller
        # tile when K/V alone would fill LDS, or Philox needs the space.
        kv_bytes = 8192 * ((d + 63) // 64 + (dv + 63) // 64)
        capacity = get_lds_capacity_bytes("gfx942")
        bn = 64 if kv_bytes + (4096 if dropout else 0) < capacity else 32
        return (64, bn, 4), None, True, False

    bn, k_step, v_step = tile
    fp16 = dtype == torch.float16
    bf16 = dtype == torch.bfloat16
    fp8 = dtype == torch.float8_e4m3fnuz
    fp8_d128 = fp8 and d == dv == 128
    max_len = max(max_q, max_k)
    if fp16 and (d, dv) == (192, 128):
        # Reduce the live QK and PV fragments on this asymmetric FP16 head.
        k_step, v_step = 64, 32
    waves = 4
    if (
        causal
        and max_len <= (1024 if fp8_d128 else 512)
        and (fp16 or fp8)
        and (d, dv) in ((128, 128), (192, 128))
    ):
        waves = 2
    elif (
        fp16 and d == dv == 128 and not causal and 512 < max_q <= 1024 and max_k <= 1024
    ):
        bn = v_step = 32

    # Group adjacent tiles by sequence for KV reuse on short causal FP8
    # and selected full-attention shapes. Interleave long causal batches.
    sequence_tiles = (fp8_d128 and causal and max_len <= 512) or (
        fp16 and (d, dv) == (192, 128) and 512 < max_q <= 2048
    )
    # At low head counts, interleaving uneven causal sequences leaves a
    # long tail of partially occupied CUs. Run adjacent query tiles together.
    sequence_tiles |= vit_d80 or (
        bf16 and causal and d == dv == 256 and num_heads <= 8 and uneven_q
    )
    if not causal and max_q >= 2048:
        sequence_tiles |= (
            (bf16 and d == dv and d in (64, 256))
            or (fp16 and d == dv == 64)
            or (fp16 and d == dv == 128 and max_k == 2048)
        )
    # For long causal D64 the clamped global loads schedule better with PV.
    try_buffer = (
        vit_d80
        or (d == dv == 64 and (fp16 or bf16) and not causal)
        or (fp16 and d == dv == 64 and max_q <= 1024)
        or (fp16 and d == dv == 128)
    )
    return (waves * 32, bn, waves), (k_step, v_step), sequence_tiles, try_buffer


def gfx950_varlen_tiles(
    d, dv, max_q, max_k, left, right, dropout, alibi, allow_buffer, rows, cus
):
    """Return the tile shape and whether to try sequence-bounded buffer DMA."""
    masked = left >= 0 or right >= 0
    span = left + right + 1 if left >= 0 and right >= 0 else max_k // 2
    # For short queries, spend spare LDS on a wider key tile.
    wide = max(d, dv) <= 128 and (not masked or span >= 512)
    short_q = wide and max_q <= 64 and max_k >= 512
    bm = 128 if wide and not short_q else 64
    bn = 128 if short_q or (wide and d >= 120) else 64
    use_buffer = (
        allow_buffer
        and min(max_q, max_k) >= 2048
        and d == dv
        and d in (64, 80, 128, 256)
        and (left < 0 or d == 64)
        and right <= 0
        # D80 buffer tiles have half the rows of global tiles, doubling KV reads.
        and (d != 80 or rows <= 512 * cus)
    )
    if use_buffer:
        if d == 80:
            # Five MFMA tiles cover V and 128 keys fill all 256 DMA lanes.
            bm, bn = 64, 128
        elif dropout:
            bm = 64
        elif d == 64 and alibi:
            bn = 128
        elif d == 128 and (rows < cus * 128 or (masked and rows <= cus * 256)):
            bm = 64
    return (bm, bn, 4), use_buffer


class _VarlenPipeline:
    """One trace's K/V storage and MFMA schedule. All choices are compile-time."""

    def __init__(self, elem, m, d, dv, bn, threads, steps, kv_load):
        self.elem, self.m, self.d, self.dv = elem, m, d, dv
        self.threads, self.steps = threads, steps
        self.vec = 128 // elem.width
        self._configure(bn, kv_load)

    @staticmethod
    def lds_sizes(steps, d, dv, bn, kd, k_size, v_size):
        assert steps is None
        return k_size, v_size

    @staticmethod
    def query_tile(count, position, masked, d, steps):
        return count - 1 - position

    def bind_kv(
        self, tid, wave, key, value, kv_len, gload, lds_load, swz, k_period, v_period
    ):
        self.tid = tid
        self.lm, self.h = tid % self.m, (tid % WAVE) // self.m
        self.k_base, self.k_head, self.k_stride, self.k_lds = key
        self.v_base, self.v_head, self.v_stride, self.v_lds = value
        self.gload, self.lds_load = gload, lds_load
        self.kv_len = kv_len
        if not self.steps:
            self.swz = swz
            self.k_swz = swz(self.lm % k_period, k_period, self.k_rot)
            self.v_period = v_period
        self._prepare(wave)

    def column(self, o, n):
        return self.h * n + o

    def _buffer(self, base, start, stride, width):
        # The descriptor starts at one sequence and KV head. Its byte limit
        # zero-fills tail rows without reading the next packed sequence.
        return ptr_buf_tensor(
            base + start * 2,
            self.elem,
            unit_elems=width,
            num_records_bytes=fx.Int32(self.kv_len * stride * 2),
        )

    def cast_p(self, p):
        return p.to(self.elem)

    def bind_qk(self, q_frag, zero, mfma, qk_steps):
        self.q, self.zero = q_frag, zero
        self.mfma, self.qk_steps = mfma, qk_steps

    def _score_block(self, b):
        s = self.zero
        row = self.lm + b * self.m
        for i, (o, w) in enumerate(self.qk_steps):
            n = self.m * w // WAVE
            col = self.column(o, n)
            off = ((col // self.vec) ^ self.k_swz) * self.vec + col % self.vec
            k = self.lds_load(self.k_lds, row * self.d + off, n)
            s = self.mfma[w](k, self.q[i], s)
        return s

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, acc_row):
        for dt in range(len(acc)):
            for c in range(len(p)):
                acc[dt] = mfma(self.read_v(dt, c, acc_row), p[c], acc[dt])
        return acc

    def maximum(self, a, b):
        return a.maximumf(b)


class RegisterPipelineGfx950(_VarlenPipeline):
    """CDNA4 stages K/V with asynchronous DMA and transposes V on LDS reads."""

    lane_k = 8

    def _configure(self, bn, kv_load):
        self.buffer = kv_load == "buffer"
        # For the long D256 buffer tile, rotate K's four bank bits right by one.
        self.k_rot = 3 if self.buffer and self.d == 256 else 1
        op = (
            fx.rocdl.cdna4.BufferLoadAsyncLDS128b()
            if self.buffer
            else fx.rocdl.cdna4.GlobalLoadAsyncLDS128b()
        )
        self.dma = fx.make_copy_atom(op, self.elem)
        self.tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), self.elem)

    def _prepare(self, wave):
        # FlyDSL has no typed wave-uniform cast for the LDS DMA destination.
        self.wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))
        # ds_read_b64_tr_b16: lane l16 reads row R+l16//4, columns
        # C+4*(l16%4)+[0..3] and receives column C+l16 of rows R+[0..3].
        l16 = self.tid % 16
        self.y = self.h * 4 + l16 // 4
        self.v_chunk = (self.lm // 16) * 2 + (l16 % 4) // 2
        self.v_half = (l16 % 4) % 2 * 4
        self.v_swz = self.swz(self.y % self.v_period, self.v_period)
        if self.buffer:
            self.k_base = self._buffer(
                self.k_base, self.k_head, self.k_stride, self.vec
            )
            self.v_base = self._buffer(
                self.v_base, self.v_head, self.v_stride, self.vec
            )

    def _destination(self, buf, i):
        off = (self.wave_u * WAVE + i * self.threads) * self.vec
        return fx.make_view(buf + fx.Int32(off), fx.make_layout(self.vec, 1))

    def copy_buffer(self, base, buf, i, r, stride, slot, kv0):
        src = fx.slice(base, (r * (stride // self.vec) + slot, None))
        fx.copy(
            self.dma, src, self._destination(buf, i), soffset=fx.Int32(kv0 * stride)
        )

    def copy_to_lds(self, src, buf, i):
        fx.copy_atom_call(self.dma, src, self._destination(buf, i))

    @staticmethod
    def mark():
        # FlyDSL has no typed completion groups for LDS DMA.
        rocdl.asyncmark()

    @staticmethod
    def _barrier():
        # gpu.barrier() would drain in-flight VMEM. Keep LDS reads below the wait.
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

    @staticmethod
    def prefetch_k(start, issue_k):
        issue_k(start)

    def begin_qk(self, kv0, issue_k, issue_v):
        rocdl.wait_asyncmark(0)
        self._barrier()
        issue_v(kv0)
        return self._score_block, None

    def begin_pv(self, v_regs, next_key, issue_k):
        # D256 needs the final ds_read_b128 waits before K can be overwritten.
        rocdl.s_waitcnt(lgkmcnt=0)
        self._barrier()
        issue_k(next_key)

    def read_v(self, dt, c, acc_row):
        values = []
        acc = self.m * self.m // WAVE
        for part in range(2):
            f = c * self.lane_k + part * 4
            kb = (f // acc) * self.m + acc_row(f % acc)
            # The XOR swizzle is linear and kb shares no low bits with y.
            chunk = (
                (self.v_chunk + dt * self.m // self.vec)
                ^ fx.Int32(self.swz(kb % self.v_period, self.v_period))
                ^ self.v_swz
            )
            off = (kb + self.y) * self.dv + chunk * self.vec + self.v_half
            frag = fx.make_rmem_tensor(4, self.elem)
            fx.copy(
                self.tr_atom,
                fx.make_view(self.v_lds + fx.Int32(off), fx.make_layout(4, 1)),
                frag,
            )
            vec = Vec(frag.load())
            values.extend(vec[i] for i in range(4))
        return Vec.from_elements(values, self.elem)

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, acc_row):
        # V(t) has landed. K(t+1) may still be in flight.
        rocdl.wait_asyncmark(1)
        self._barrier()
        return super().pv(kv0, next_key, k_regs, acc, p, mfma, acc_row)

    @staticmethod
    def finish():
        rocdl.wait_asyncmark(0)


class RegisterPipelineGfx942(_VarlenPipeline):
    """CDNA3 uses vector copies or paired register prefetch on packed tiles."""

    k_rot = 1
    lane_k = 4
    fp8_lane_k = 8
    prob_shift = 7.0  # E4M3 FNUZ tops out at 240, so scale P by 128.

    @staticmethod
    def lds_sizes(steps, d, dv, bn, kd, k_size, v_size):
        if not steps:
            return k_size, v_size
        k_step, v_step = steps
        assert d % k_step == bn % v_step == 0
        assert k_step % (2 * kd) == v_step % kd == 0
        # Split reductions alternate between two slots apiece.
        assert (k_step < d) == (v_step < bn)
        if k_step == d:
            # Whole-tile loads round up to a multiple of the workgroup size.
            return k_size, v_size
        return 2 * bn * k_step, 2 * v_step * dv

    def _configure(self, bn, kv_load):
        self.buffer = kv_load == "buffer"
        self.wide = kv_load == "global64"
        if self.buffer:
            assert self.steps and self.elem.width == 16
        if not self.steps:
            self.copy_atom = fx.make_copy_atom(fx.UniversalCopy(128), self.elem)
            return
        d, dv, threads = self.d, self.dv, self.threads
        k_step, v_step = self.steps
        self.blocks = bn // 32
        self.k_step, self.v_step = k_step, v_step
        self.k_parts, self.v_parts = d // k_step, bn // v_step
        self.k_slot, self.v_slot = bn * k_step, v_step * dv
        self.chunks = k_step // self.vec
        self.k_xor = (self.chunks & -self.chunks) - 1
        # Each thread transposes four rows at a time. For D80 padded to 96,
        # six columns per thread split into three pairs.
        cols = self.v_slot // (4 * threads)
        self.pack = min(self.vec, cols & -cols)
        assert self.k_parts == 1 or self.k_slot % (threads * self.vec) == 0
        assert (
            self.pack >= self.vec // 4 and self.v_slot % (4 * threads * self.pack) == 0
        )

    def _prepare(self, wave):
        if self.elem.width == 8:
            self.lane_k = self.fp8_lane_k
        if self.buffer:
            self.k_base = self._buffer(
                self.k_base, self.k_head, self.k_stride, self.vec
            )
            self.v_base = self._buffer(
                self.v_base, self.v_head, self.v_stride, self.pack
            )

    def cast_p(self, p):
        if not self.steps or self.elem != fx.BFloat16:
            return super().cast_p(p)
        # CDNA3 lowers a generic BF16 cast to a compare and select per
        # element in addition to rounding. Round the four exp2 weights to
        # nearest even directly and pack their upper halfwords for MFMA.
        bits = p.bitcast(fx.Uint32)
        rounded = bits + ((bits >> 16) & 1) + 0x7FFF
        halves = rounded.bitcast(fx.BFloat16)
        return halves.shuffle(halves, [1, 3, 5, 7])

    def copy_to_lds(self, src, buf, i):
        off = (self.tid + i * self.threads) * self.vec
        dst = fx.make_view(buf + fx.Int32(off), fx.make_layout(self.vec, 1))
        fx.copy(self.copy_atom, src, dst)

    @staticmethod
    def mark():
        """Vector copies need no asynchronous DMA group."""

    @staticmethod
    def finish():
        """All K/V writes are complete at the last PV barrier."""

    def maximum(self, a, b):
        return fx.maxnumf(a, b) if self.steps else a.maximumf(b)

    def read_v(self, dt, c, acc_row):
        col = self.lm + dt * self.m
        acc = self.m * self.m // WAVE
        values = []
        for f in range(c * self.lane_k, (c + 1) * self.lane_k, 4):
            row = (f // acc) * self.m + self.h * 4 + acc_row(f % acc)
            if self.steps:
                val = self._read_four(row, col)
                values.extend(val[i] for i in range(4))
            else:
                # CDNA3 has no transposing LDS load. Gather in MFMA key order.
                for i in range(4):
                    r = row + i
                    chunk = (col // self.vec) ^ self.swz(
                        r % self.v_period, self.v_period
                    )
                    off = r * self.dv + chunk * self.vec + col % self.vec
                    values.append(self.lds_load(self.v_lds, off, 1)[0])
        return Vec.from_elements(values, self.elem)

    @staticmethod
    def query_tile(count, position, masked, d, steps):
        tile = count - 1 - position
        if steps and masked and d in (128, 192):
            # Balance long and short causal tiles across the grid.
            half = count // 2
            tile = fx.Int32((position < half).select(tile, position - half))
        return tile

    def _load_kv(self, base, head, stride, row, col, width):
        if self.buffer:
            index = row * (stride // width) + col // width
            return buf_copy_load(base, index, self.elem, width)
        last = self.kv_len - 1
        key = fx.Int32((row < last).select(row, last))
        if self.wide:
            return self.gload(
                base, head + fx.Int64(key) * fx.Int64(stride) + fx.Int64(col), width
            )
        return self.gload(base, head + fx.Int64(key * stride + col), width)

    def column(self, o, n):
        if not self.steps:
            return super().column(o, n)
        # Adjacent MFMAs share a 128-bit Q load and a paired K read.
        kd = self.vec
        return self.h * (2 * n) + (o // (2 * kd)) * (2 * kd) + (o // kd % 2) * n

    @staticmethod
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

    def _fetch_k(self, kv0, part=0):
        regs = []
        width = self.threads * self.vec
        for i in range((self.k_slot + width - 1) // width):
            c = self.tid + i * self.threads
            r = c // self.chunks
            if (i + 1) * width > self.k_slot:
                # Extra lanes write only LDS padding. Keep their source in this tile.
                r = r % (self.k_slot // self.k_step)
            col = ((c % self.chunks) ^ (r & self.k_xor)) * self.vec + part * self.k_step
            regs.append(
                self._load_kv(
                    self.k_base, self.k_head, self.k_stride, kv0 + r, col, self.vec
                )
            )
        return regs

    def _write_k(self, regs, part=0):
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
            if self.d == 80:
                # The last 16 LDS columns are discarded by the output store.
                # Repeat an in-range vector instead of crossing the head boundary.
                col = fx.Int32((col < 80).select(col, 80 - self.pack))
            rows = []
            for j in range(4):
                rows.append(
                    self._load_kv(
                        self.v_base,
                        self.v_head,
                        self.v_stride,
                        kv0 + group * 4 + j,
                        col,
                        self.pack,
                    )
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
                    packed = self._transpose_fp8(rows, j, self.elem)
                else:
                    packed = Vec.from_elements(
                        [row[j * cols + x] for x in range(cols) for row in rows],
                        self.elem,
                    )
                offset = self._v_offset(group, col + j * cols)
                dst = self.v_lds + (part % 2) * self.v_slot + offset
                fx.make_view(dst, fx.make_layout(self.vec, 1)).store(packed)

    def _read_four(self, row, col):
        offset = self._v_offset((row % self.v_step) // 4, col)
        offset = offset + (row // self.v_step % 2) * self.v_slot
        return self.lds_load(self.v_lds, offset, 4)

    def prefetch_k(self, start, issue_k):
        if self.steps:
            self._write_k(self._fetch_k(start))

    def begin_qk(self, kv0, issue_k, issue_v):
        if not self.steps:
            gpu.barrier()
            issue_k(kv0)
            issue_v(kv0)
            gpu.barrier()
            return self._score_block, None
        scores = [self.zero] * self.blocks
        mfma = self.mfma[self.vec]
        # Both 32x32 MFMAs reduce one 128-bit vector per step.
        kd, n = self.vec, self.vec // 2
        steps = self.k_step // kd
        for part in range(self.k_parts):
            last = part + 1 == self.k_parts
            regs = self._fetch_v(kv0) if last else self._fetch_k(kv0, part + 1)
            gpu.barrier()
            for b in range(self.blocks):
                row = self.lm + b * 32
                for step in range(steps):
                    col = self.column(step * kd, n)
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
                    scores[b] = mfma(k, self.q[part * steps + step], scores[b])
            if not last:
                self._write_k(regs, part + 1)
        return lambda b: scores[b], regs

    def begin_pv(self, v_regs, next_key, issue_k):
        if not self.steps:
            return None
        # Split tiles defer the K prefetch until the last V fragment.
        k_regs = self._fetch_k(next_key) if self.v_parts == 1 else None
        self._write_v(v_regs)
        return k_regs

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, acc_row):
        if not self.steps:
            return super().pv(kv0, next_key, k_regs, acc, p, mfma, acc_row)
        steps = self.v_step // self.vec
        for part in range(self.v_parts):
            last = part + 1 == self.v_parts
            if not last:
                v_regs = self._fetch_v(kv0 + (part + 1) * self.v_step)
            elif self.v_parts > 1:
                k_regs = self._fetch_k(next_key)
            # This also protects the first K slot before the next QK tile.
            gpu.barrier()
            for dt in range(len(acc)):
                for j in range(steps):
                    c = part * steps + j
                    acc[dt] = mfma(self.read_v(dt, c, acc_row), p[c], acc[dt])
            if last:
                self._write_k(k_regs)
            else:
                self._write_v(v_regs, part + 1)
        return acc


PIPELINES = {
    "gfx942": RegisterPipelineGfx942,
    "gfx950": RegisterPipelineGfx950,
}
