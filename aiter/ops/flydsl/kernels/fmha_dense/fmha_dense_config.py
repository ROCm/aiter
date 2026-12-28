# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tile selection and trace-time specializations for dense attention."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, ptrtoint, rocdl
from flydsl.expr.typing import Vector as Vec

WAVE = 64

# Key: (input dtype, Dqk, Dv). Values: (block_n, QK reduction step, PV reduction step).
# Four waves each own 32 queries. Splitting both reductions at D256 lets two
# K and two V fragments fit in the CU's 64 KiB of LDS.
_REGISTER_TILES = {
    (torch.bfloat16, 64, 64): (64, 64, 64),
    (torch.bfloat16, 128, 64): (64, 128, 64),
    (torch.bfloat16, 128, 128): (64, 128, 64),
    (torch.bfloat16, 256, 256): (128, 64, 32),
    (torch.float8_e4m3fnuz, 128, 128): (64, 128, 64),
    (torch.float8_e4m3fnuz, 192, 128): (64, 192, 64),
}

GFX942_REBASE_MIN_K = 1024
GFX942_REBASE_DELTA = 6.0  # log2 units


def gfx942_small_tile(dtype, d, dv):
    """Forward and dropout replay must agree on the Philox layout."""
    # For 64 keys, each group of 16 FP32 columns uses 4 KiB, including
    # rounding to full 256-thread vector loads. Above 64 KiB, halve the
    # key tile and wave count to keep 16 dropout bytes per lane.
    if dtype == torch.float32 and (d + 15) // 16 + (dv + 15) // 16 > 16:
        return 64, 32, 2
    return 64, 64, 4


def gfx942_dense_tiles(q, k, v, dv, right, dropout, plain_bf16, allow_register):
    """Return (block_m, block_n, waves) and optional register pipeline steps."""
    _, sq, _, d = q.shape
    _, sk, hk, value_width = v.shape
    causal = right == 0
    fp8 = q.dtype == torch.float8_e4m3fnuz
    config = _REGISTER_TILES.get((q.dtype, d, value_width))
    # Paired loads assume full tiles and signed i32 offsets within each batch.
    # Short causal D64 grids need the extra workgroups of the 64-row tile.
    if (
        config
        and allow_register
        and sq == sk
        and sq >= 512
        and sq % 128 == 0
        and not (causal and d == 64 and sq < 1024)
        and sk * hk * max(d, value_width) < 2**31
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        bn, k_step, v_step = config
        return (128, bn, 4), (k_step, v_step)

    if (
        sq <= 128
        or min(d, dv) < 32
        or q.dtype == torch.float32
        or dropout
        or (plain_bf16 and d <= 64 and sq <= 2048)
    ):
        return gfx942_small_tile(q.dtype, d, value_width), None
    if fp8 and d == dv == 256 and min(sq, sk) >= 4096:
        return (256, 32, 8), None
    narrow = (fp8 and (d == 256 or (causal and d >= 128 and sk >= 1024))) or (
        plain_bf16 and causal and sk >= 2048 and value_width == 64
    )
    return (128, 32 if narrow else 64, 4), None


class _DmaPipeline:
    """Default K/V schedule shared by both architectures.

    Instances live for one kernel trace. All shape and architecture decisions
    are made in Python, outside the generated GPU loops.
    """

    def __init__(self, elem, m, d, dv, bn, threads, aligned_loads, wide_k_load, steps):
        self.elem, self.m, self.d, self.dv = elem, m, d, dv
        self.threads = threads
        self.fp8 = elem.width == 8
        self.vec = 128 // elem.width
        self.aligned_loads = aligned_loads
        self.steps = steps
        self._configure(bn, wide_k_load)

    def make_mfma(self, k, c_frag, widen=False):
        operand = fx.BFloat16 if widen else self.elem
        atom = fx.make_mma_atom(fx.rocdl.MFMA(self.m, self.m, k, operand))
        a_frag = fx.make_rmem_tensor(self.m * k // WAVE, operand)
        b_frag = fx.make_rmem_tensor(self.m * k // WAVE, operand)

        def call(a, b, c):
            a_frag.store(Vec(a))
            b_frag.store(Vec(b))
            c_frag.store(Vec(c))
            fx.gemm(atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        return call

    def column(self, o, n):
        # Redirect missing lanes to the start of the tail. The caller zeros Q.
        col = self.h * n + o
        if o + n * (WAVE // self.m) > self.d:
            col = (self.h * n) % (self.d - o) + o
        return col

    def load_q(self, gload, q_base, off, n):
        return gload(q_base, off, n, self.elem, self.aligned_loads)

    def load_k(self, row, o, n):
        col = self.column(o, n)
        return self.lds_load(self.k_lds, row * self.d + self.lds_col(row, col, True), n)

    def bind_kv(self, tid, wave, key, value, kv_heads, gload, lds_load, lds_col):
        self.tid = tid
        self.k_base, self.k_head, self.k_lds = key
        self.v_base, self.v_head, self.v_lds = value
        self.k_stride, self.v_stride = kv_heads * self.d, kv_heads * self.dv
        self.gload, self.lds_load = gload, lds_load
        self.lds_col = lds_col
        if self.dma_v:
            self.dma = fx.make_copy_atom(self.dma_op(), self.elem)
            # DMA requires wave-uniform m0, for which gpu has no typed API.
            self.wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))
        self._prepare_v()

    def load_coords(self, c, chunks, vec, is_key):
        r = c // chunks
        return r, self.lds_col(r, (c % chunks) * vec, is_key)

    def copy_to_lds(self, src, buf, i, vec, use_dma):
        if use_dma:
            dst = fx.make_view(
                buf + (self.wave_u * WAVE + i * self.threads) * vec,
                fx.make_layout(vec, 1),
            )
            fx.copy(self.dma, src, dst)
        else:
            off = (self.tid + i * self.threads) * vec
            fx.make_view(buf + off, fx.make_layout(vec, 1)).store(Vec(src.load()))

    @staticmethod
    def _dma_barrier():
        # gpu.barrier() may drain VMEM. Keep K(t+1) in flight during PV(t)
        # and prevent scheduling LDS reads across the partial wait.
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

    def _wait(self, use_dma, pending=0):
        if use_dma:
            rocdl.wait_asyncmark(pending)
            self._dma_barrier()
        else:
            gpu.barrier()

    def bind_qk(self, q_frag, zero, mfma, qk_steps):
        self.q, self.zero = q_frag, zero
        self.mfma, self.qk_steps = mfma, qk_steps

    def prefetch_k(self, start, issue_k):
        issue_k(start)

    def _score_block(self, block):
        s = self.zero
        for ks, (o, w) in enumerate(self.qk_steps):
            n = self.m * w // WAVE
            row = self.lm + block * self.m
            s = self.mfma[w](self.load_k(row, o, n), self.q[ks], s)
        return s

    def begin_qk(self, kv0, issue_v):
        self._wait(self.dma_k)
        issue_v(kv0)
        # Compute each score block lazily, interleaving it with masking.
        return self._score_block, None

    def finish_qk(self):
        if self.dma_v:
            # Finish reading K before overwriting it, without draining V DMA.
            rocdl.s_waitcnt(lgkmcnt=0)
            self._dma_barrier()
        else:
            gpu.barrier()

    def begin_pv(self, v_regs, next_key, issue_k):
        issue_k(next_key)

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, read_v):
        self._wait(self.dma_v, pending=1 if self.dma_k else 0)
        for dt in range(len(acc)):
            for c in range(len(p)):
                acc[dt] = mfma(read_v(dt, c), p[c], acc[dt])
        return acc

    def finish(self):
        if self.dma_v:
            rocdl.wait_asyncmark(0)

    def maximum(self, a, b):
        return a.maximumf(b)

    def rebase_max(self, previous, candidate, relaxed):
        return candidate, None


class RegisterPipelineGfx950(_DmaPipeline):
    """CDNA4 uses 128-bit DMA, LDS transpose reads and scaled FP8 MFMA."""

    @staticmethod
    def load_widths(elem, aligned_loads, wide_k_load):
        return 128 // elem.width, 128 // elem.width

    @staticmethod
    def lds_sizes(steps, d, dv, bn, kd, k_size, v_size):
        assert steps is None
        return k_size, v_size

    def _configure(self, bn, wide_k_load):
        self.dma_v = self.dma_k = True
        if self.elem.width != 32:
            self.tr_atom = fx.make_copy_atom(
                fx.rocdl.cdna4.LDSReadTrans(self.elem.width, 64), self.elem
            )
            self.tr_n = 8 if self.fp8 else 4

    @staticmethod
    def dma_op():
        return fx.rocdl.cdna4.GlobalLoadAsyncLDS128b()

    def make_mfma(self, k, c_frag, widen=False):
        if not self.fp8 or widen:
            return super().make_mfma(k, c_frag, widen)
        # The unscaled F8F6F4 instruction takes eight packed i32s per lane.
        atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(self.m, self.m, k, self.elem))
        a8 = fx.make_rmem_tensor(8, fx.Int32)
        b8 = fx.make_rmem_tensor(8, fx.Int32)

        def call_fp8(a, b, c):
            a8.store(Vec(a).bitcast(fx.Int32))
            b8.store(Vec(b).bitcast(fx.Int32))
            c_frag.store(Vec(c))
            fx.mma_atom_call(atom, c_frag, a8, b8, c_frag)
            return Vec(c_frag.load())

        return call_fp8

    def load_q(self, gload, q_base, off, n):
        if not self.fp8:
            return super().load_q(gload, q_base, off, n)
        parts = (gload(q_base, off, 16), gload(q_base, off + 16, 16))
        return Vec.from_elements([p[j] for p in parts for j in range(16)], self.elem)

    def load_k(self, row, o, n):
        if not self.fp8:
            return super().load_k(row, o, n)
        # Each 16-byte chunk has its own LDS swizzle.
        parts = [
            self.lds_load(
                self.k_lds,
                row * self.d + self.lds_col(row, self.column(o, n) + j * 16, True),
                16,
            )
            for j in range(2)
        ]
        return Vec.from_elements([p[j] for p in parts for j in range(16)], self.elem)

    def set_lane(self, lane, lm, h):
        self.lm, self.h = lm, h
        self.l16 = lane % 16

    def _prepare_v(self):
        if self.elem.width == 32:
            return
        lm, h, l16 = self.lm, self.h, self.l16
        tr_row = l16 // (16 // self.tr_n)
        self.y = h * 4 + (tr_row // 4) * (4 * (WAVE // self.m)) + tr_row % 4
        self.vc = (lm // 16) * 16 + (l16 % (16 // self.tr_n)) * self.tr_n

    def read_v(self, col, c, n, acc_row):
        parts = []
        acc = self.m * self.m // WAVE
        for part in range(n // self.tr_n):
            f = c * n + part * self.tr_n
            r = (f // acc) * self.m + acc_row(f % acc) + self.y
            off = r * self.dv + self.lds_col(r, self.vc + col, False)
            frag = fx.make_rmem_tensor(self.tr_n, self.elem)
            fx.copy(
                self.tr_atom,
                fx.make_view(self.v_lds + fx.Int32(off), fx.make_layout(self.tr_n, 1)),
                frag,
            )
            vec = Vec(frag.load())
            parts.extend(vec[i] for i in range(self.tr_n))
        return Vec.from_elements(parts, self.elem)

    @staticmethod
    @functools.lru_cache(maxsize=16)
    def build_fp8_qkv_cast(device_index: int):
        """Convert contiguous E4M3 Q, K and V into a single BF16 workspace."""

        @flyc.kernel(known_block_size=[256, 1, 1])
        def cast_fp8_qkv_kernel(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Out: fx.Pointer,
            nq: fx.Int32,
            nk: fx.Int32,
            total: fx.Int32,
        ):
            idx = fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)
            if idx < total:
                # Sizes are in eight-element vectors. The output has no padding.
                q = fx.Int64(ptrtoint(Q))
                k = fx.Int64(ptrtoint(K)) - fx.Int64(nq) * 8
                v = fx.Int64(ptrtoint(V)) - fx.Int64(nq + nk) * 8
                src = fx.Int64((idx < nq).select(q, (idx < nq + nk).select(k, v)))
                dst = fx.Int64(ptrtoint(Out))

                def view(base, ty, size):
                    pt = fx.PointerType.get(
                        ty.ir_type, address_space=fx.AddressSpace.Global, alignment=size
                    )
                    return fx.make_view(
                        fx.inttoptr(pt, base + fx.Int64(idx) * size),
                        fx.make_layout(8, 1),
                    )

                data = Vec(view(src, fx.Float8E4M3FN, 8).load())
                view(dst, fx.BFloat16, 16).store(data.to(fx.Float32).to(fx.BFloat16))

        @flyc.jit
        def launch(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            Out: fx.Pointer,
            nq: fx.Int32,
            nk: fx.Int32,
            total: fx.Int32,
            stream: fx.Stream,
        ):
            cast_fp8_qkv_kernel(Q, K, V, Out, nq, nk, total).launch(
                grid=((fx.Int64(total) + 255) // 256, 1, 1),
                block=(256, 1, 1),
                stream=stream,
            )

        return launch


class RegisterPipelineGfx942(_DmaPipeline):
    """CDNA3 uses dword DMA or paired register prefetch on aligned tiles."""

    @staticmethod
    def dma_op():
        return fx.rocdl.cdna4.GlobalLoadAsyncLDS32b()

    @staticmethod
    def load_widths(elem, aligned_loads, wide_k_load):
        vec = (32 if aligned_loads else 128) // elem.width
        return (128 // elem.width if wide_k_load else vec), vec

    @staticmethod
    def lds_sizes(steps, d, dv, bn, kd, k_size, v_size):
        if not steps:
            return k_size, v_size
        k_step, v_step = steps
        assert d % k_step == bn % v_step == 0
        assert k_step % (2 * kd) == 0 and v_step % kd == 0
        # When split, K and V alternate between two slots apiece.
        assert (k_step < d) == (v_step < bn)
        slots = 2 if k_step < d else 1
        return slots * bn * k_step, slots * v_step * dv

    def _configure(self, bn, wide_k_load):
        self.dma_v = self.aligned_loads and not self.steps
        self.dma_k = self.dma_v and not wide_k_load
        d, dv, steps, threads = self.d, self.dv, self.steps, self.threads
        if not steps:
            return
        self.blocks = bn // 32
        self.k_step, self.v_step = steps
        self.k_parts, self.v_parts = d // self.k_step, bn // self.v_step
        self.k_slot, self.v_slot = bn * self.k_step, self.v_step * dv
        self.chunks = self.k_step // self.vec
        self.k_xor = (self.chunks & -self.chunks) - 1
        self.pack = min(self.vec, self.v_slot // (4 * threads))
        assert self.k_slot % (threads * self.vec) == 0
        assert (
            self.pack >= self.vec // 4 and self.v_slot % (4 * threads * self.pack) == 0
        )

    def column(self, o, n):
        if not self.steps:
            return super().column(o, n)
        kd = self.vec
        # Adjacent MFMAs share a 128-bit Q load and a paired K read.
        return self.h * (2 * n) + (o // (2 * kd)) * (2 * kd) + (o // kd % 2) * n

    def load_coords(self, c, chunks, vec, is_key):
        if is_key or not self.dma_v or self.elem.width == 32:
            return super().load_coords(c, chunks, vec, is_key)
        # Store dwords for four consecutive keys together for vector reads.
        group = c // (self.v_words * 4)
        row = group * 4 + c % 4
        word = ((c // 4) % self.v_words) ^ (group & self.v_swizzle)
        return row, word * vec

    def set_lane(self, lane, lm, h):
        self.lm, self.h = lm, h

    def _prepare_v(self):
        # Each DMA word contains consecutive columns from one key.
        self.word = 32 // self.elem.width
        self.v_words = self.dv // self.word
        self.v_swizzle = min(self.v_words & -self.v_words, 16) - 1

    def read_v(self, col, c, n, acc_row):
        col = self.lm + col
        acc = self.m * self.m // WAVE
        if self.dma_v:
            shift = fx.Uint32((col % self.word) * self.elem.width)
            narrow = fx.Uint8 if self.fp8 else fx.Uint16
        values = []
        for part in range(n // 4):
            f = c * n + part * 4
            r = (f // acc) * self.m + self.h * 4 + acc_row(f % acc)
            if self.steps:
                val = self._read_four(r, col)
                values.extend(val[i] for i in range(4))
            elif self.dma_v:
                group = r // 4
                word = (col // self.word) ^ (group & self.v_swizzle)
                off = (group * self.v_words + word) * 4 * self.word
                packed = self.lds_load(self.v_lds, off, 4 * self.word).bitcast(
                    fx.Uint32
                )
                for i in range(4):
                    values.append((packed[i] >> shift).to(narrow).bitcast(self.elem))
            else:
                for i in range(4):
                    off = (r + i) * self.dv + self.lds_col(r + i, col, False)
                    values.append(self.lds_load(self.v_lds, off, 1)[0])
        return Vec.from_elements(values, self.elem)

    def maximum(self, a, b):
        return fx.maxnumf(a, b) if self.steps else a.maximumf(b)

    def rebase_max(self, previous, candidate, relaxed):
        if not relaxed:
            return candidate, None
        # FlyDSL 0.6 has no typed wave vote. Branching on the ballot lets
        # the entire wave skip the output rescale for small changes.
        changed = fx.as_ir_value(candidate - previous > GFX942_REBASE_DELTA)
        update = fx.Int64(rocdl.ballot(fx.Int64.ir_type, changed)) != fx.Int64(0)
        return fx.Float32(update.select(candidate, previous)), update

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
        for i in range(self.k_slot // (self.threads * self.vec)):
            c = self.tid + i * self.threads
            r = c // self.chunks
            col = ((c % self.chunks) ^ (r & self.k_xor)) * self.vec + part * self.k_step
            offset = (kv0 + r) * self.k_stride + col
            regs.append(
                self.gload(self.k_base, self.k_head + fx.Int64(offset), self.vec)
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
        else:
            issue_k(start)

    def begin_qk(self, kv0, issue_v):
        if not self.steps:
            return super().begin_qk(kv0, issue_v)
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
        # Expose the same block accessor as the DMA path.
        return scores.__getitem__, regs

    def finish_qk(self):
        if not self.steps:
            super().finish_qk()

    def begin_pv(self, v_regs, next_key, issue_k):
        if not self.steps:
            return super().begin_pv(v_regs, next_key, issue_k)
        # Split tiles defer the K prefetch until the last V fragment.
        k_regs = self._fetch_k(next_key) if self.v_parts == 1 else None
        self._write_v(v_regs)
        return k_regs

    def pv(self, kv0, next_key, k_regs, acc, p, mfma, read_v):
        if not self.steps:
            return super().pv(kv0, next_key, k_regs, acc, p, mfma, read_v)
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
                    acc[dt] = mfma(read_v(dt, c), p[c], acc[dt])
            if last:
                self._write_k(k_regs)
            else:
                self._write_v(v_regs, part + 1)
        return acc


# Pipeline, BF16 and FP8 MFMA elements per lane, log2 probability scale.
# E4M3 FNUZ tops out at 240, so scale by 128 instead of 256 on gfx942.
PIPELINES = {
    "gfx942": (RegisterPipelineGfx942, 4, 8, 7.0),
    "gfx950": (RegisterPipelineGfx950, 8, 32, 8.0),
}
