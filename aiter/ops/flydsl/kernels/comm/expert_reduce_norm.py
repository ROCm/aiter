# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: what a mixture of experts does behind its last GEMM, in one kernel: the sum of
the expert outputs of a token, its all-reduce over the ranks and the RMSNorm.

A block per token adds its expert outputs in fp32, in the order of the list and with one
rounding, and sends the sum to every rank, the own one too. Another block takes the sums
of all ranks out of the inbox, adds and normalizes them. The exchange is that of
``RowExchange`` with one hop: a sum is too short to pay for a second one.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from ..communication_ops_utils import load_i32_lds, store_i32_lds
from ..gemm_common_gfx1250 import prefetch_kernel_code
from ..gfx1250_ops import hold_vgprs, load_sgprs
from ..kernels_common import pin_i32
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .allreduce_attn_res import _anew, _f32, _fill
from .row_exchange import SLOT_BYTES, RowExchange, RowLayout, lds_barrier
from .transport import (
    _buffer_load,
    _buffer_ptr,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from .two_shot_allreduce import WAVE, _mark_sent

BURST_PACKS = 32  # packs of the experts a lane holds at once


def expert_inbox_bytes(world_size: int, max_rows: int) -> int:
    """Size of a rank's inbox: a slot per rank, row and bank."""
    return 3 * world_size * max_rows * SLOT_BYTES


class _ExpertExchange(RowExchange):
    """``RowExchange`` of rows that no memory holds: the sender adds them up, and the
    reader gets the own one out of the inbox like the others."""

    def __init__(self, layout, *, index_ptr, topk, **kwargs):
        super().__init__(layout, **kwargs)
        self.index_ptr = index_ptr
        self.topk = topk
        self.ranks = [*layout.peers, layout.rank]

    def _addend_offs(self):
        return [r * SLOT_BYTES // 4 for r in range(self.layout.world_size)]

    def load_own(self, row, here):
        return None

    def _sum_experts(self, row):
        """This wave's piece of the sum of the expert outputs of *row*."""
        lay, k = self.layout, self.topk
        index = self.index_ptr + fx.Int64(row) * fx.Int64(4 * k)
        index = load_sgprs([index + fx.Int64(4 * i) for i in range(k)])
        buf = _buffer_ptr(self.inp_ptr + fx.Int64(self.send_piece), T.i32, 16)
        offs = [i * fx.Int32(lay.row_bytes // 4) for i in index]
        sums = [_fill(0.0)] * lay.send_packs
        burst = BURST_PACKS // lay.send_packs
        for first in range(0, k, burst):
            packs = [
                [
                    _buffer_load(buf, self._pack_at(p) + off, 4, fx.Int32)
                    for p in range(lay.send_packs)
                ]
                for off in offs[first : first + burst]
            ]
            rocdl.sched_barrier(0)
            for vecs in packs:
                sums = [acc + atom_bf16_to_f32(v) for acc, v in zip(sums, vecs)]
                rocdl.sched_barrier(0)  # one expert at a time in fp32
            if first + burst < k:
                for acc in sums:
                    hold_vgprs([acc[e] for e in range(8)])
        return [atom_f32_to_bf16(acc) for acc in sums]

    @ASTRewriter.transform
    def _send(self):
        lay, row = self.layout, self.block
        begun = self._begin(self.send_calls_at + row, 1)
        sent = [_mark_sent(v) for v in self._sum_experts(row)]
        (call,), _, patience = self._begun(begun)
        slot = self._addends_at(self._addend_bank(call)[0], row) + fx.Int32(lay.rank)
        if patience > fx.Int32(0):
            bufs = [self._slot(r, slot, self.send_piece) for r in self.ranks]
            self._push(bufs, [sent] * len(bufs))
        lds_barrier()  # every wave has its call number
        self._next_call(self.send_calls_at + row, call)

    def receive(self, armed, owns):
        calls, failed, patience, slots, awaited = armed
        lay = self.layout
        got, patience = self._await(slots, patience, lay.packs, awaited)
        n = lay.world_size
        got = [self._sum_ranks(got[i * n : (i + 1) * n]) for i in range(len(owns))]
        return got, (calls, failed, patience)

    def _sum_ranks(self, got):
        """fp32 sum of the packs of every rank in rank order, one rounding."""
        out = []
        for packs in zip(*got):
            acc = _fill(0.0)
            for pack in packs:
                acc = acc + atom_bf16_to_f32(pack)
            out.append(atom_f32_to_bf16(acc))
        return out


def _serial_squares(vecs):
    # The HIP path adds the second load to the first accumulator.
    acc = vecs[0][0] * vecs[0][0]
    for j in range(1, 16):
        x = vecs[j // 8][j % 8]
        acc = acc + x * x
    return acc


def _hip_squares(addr, wave, lane, squares):
    # Two 256-element packs per wave. The eighth wave of the HIP kernel
    # reads zeros in this shape. Synthesize that leaf in registers.
    reduced = []
    for value in squares:
        for mask in (1, 2, 4, 8, 16):
            value = value + value.shuffle_xor(mask, WAVE)
        reduced.append(value)
    saved = reduced[0]
    if len(squares) == 2:
        saved = (lane >= fx.Int32(16)).select(reduced[1], reduced[0])

    def offset(w):
        return addr + fx.Int64((w * fx.Int32(WAVE) + lane) * fx.Int32(4))

    store_i32_lds(offset(wave), saved.bitcast(fx.Int32))
    lds_barrier()
    index = lane & fx.Int32(7)
    valid = index < fx.Int32(7)
    word = load_i32_lds(offset(valid.select(index, fx.Int32(0))))
    total = valid.select(word.bitcast(fx.Float32), fx.Float32(0.0))
    for mask in (1, 2, 4):
        total = total + total.shuffle_xor(mask, WAVE)
    return [
        fx.Float32(rocdl.readlane(T.f32, total.ir_value(), fx.Int32(j * 16).ir_value()))
        for j in range(len(squares))
    ]


def _hip_inv(sq, eps, hidden):
    # Runtime reciprocal and FP32 multiply, then the HIP double epsilon.
    width = pin_i32(fx.Int32(hidden)).to(fx.Float32)
    inv = fx.Float32(rocdl.rcp(T.f32, width.ir_value()))
    mean = (sq * inv).to(fx.Float64)
    arg = (mean + eps.bitcast(fx.Float64)).to(fx.Float32)
    return _fill(fx.Float32(rocdl.rsq(T.f32, arg.ir_value())))


def make_expert_reduce_norm_kernel(layout: RowLayout, *, topk: int):
    """*topk*: experts of a token."""
    if layout.two_hops:
        raise ValueError("the sums of the experts take one hop")
    if (
        layout.hidden != 3584
        or layout.packs != 2
        or layout.waves != 7
        or layout.rows_per_block not in (1, 2)
        or layout.world_size not in (4, 8)
        or topk != 16
    ):
        raise ValueError("stock RMSNorm order only implemented for 3584 and top-16")
    threads = layout.threads

    @fx.struct
    class Shared:
        sums: fx.Array[fx.Float32, threads]

    name = f"expert_reduce_hip_norm_{layout.tag}_k{topk}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def expert_reduce_norm(
        experts_ptr: fx.Int64,
        index_ptr: fx.Int64,
        state_ptr: fx.Int64,
        norm_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        limit: fx.Int32,
        eps: fx.Int64,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        out_ptr: fx.Int64,
    ):
        prefetch_kernel_code(layout.waves)
        ex = _ExpertExchange(
            layout,
            index_ptr=index_ptr,
            topk=topk,
            inp_ptr=experts_ptr,
            state_ptr=state_ptr,
            inboxes=[inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7],
            n_rows=n_rows,
            limit=limit,
        )
        lds = fx.SharedAllocator().allocate(Shared).peek()
        sums_addr = fx.Int64(fx.ptrtoint(lds.sums.ptr))

        def _read():
            rows, here = ex.rows()
            begun = ex.begin(rows)
            norm = ex.load(ex.row_buf(norm_ptr))
            armed = ex.arm(begun, rows, here)
            latents, received = ex.receive(armed, [None] * len(rows))
            squares = []
            for latent in latents:
                x = _f32(latent)
                squares.append(_serial_squares(x))
            squares = _hip_squares(sums_addr, ex.wave, ex.lane, squares)
            norm = _f32(norm)
            for row, there, latent, sq in zip(rows, here, latents, squares):
                rstd = _hip_inv(sq, eps, layout.hidden)
                x = _f32(_anew(latent))
                out = [
                    atom_f32_to_bf16((v * (w + _fill(0.0))) * rstd)
                    for v, w in zip(x, norm)
                ]
                ex.store(ex.row_buf(out_ptr, row, there), out)
            ex.end(received, rows, here)

        ex.send_and_sum()
        if ex.reader >= fx.Int32(0):
            _read()

    @flyc.jit
    def launch_expert_reduce_norm(
        experts_ptr: fx.Int64,
        index_ptr: fx.Int64,
        state_ptr: fx.Int64,
        norm_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        n_rows: fx.Int32,
        limit: fx.Int32,
        eps: fx.Int64,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        out_ptr: fx.Int64,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        expert_reduce_norm(
            experts_ptr,
            index_ptr,
            state_ptr,
            norm_ptr,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            n_rows,
            limit,
            eps,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
            out_ptr,
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_expert_reduce_norm.func.__name__ = f"launch_{name}"
    launch_expert_reduce_norm.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_expert_reduce_norm
