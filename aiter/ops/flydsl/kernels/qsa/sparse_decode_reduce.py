# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Merge the KV-split partials of the fused QSA sparse decode.

Partials, per (row, kv head, split, head-in-group): ``part_m`` is the split's
running max, ``part_l`` the softmax denominator at that max, and ``part_o`` the
split's unnormalized ``sum(exp * V)`` in fp32, from both the bf16 and the fp8
K/V attention, so no split output is rounded before the merge. One CTA merges
one (row, query head); lane ``l`` owns output dims ``4l..4l+3``. The merge
weight is ``exp2((m_split - m_max) * m_scale)``, where ``m_scale`` turns a
``part_m`` difference into log2 units: the fp8 kernel keeps ``part_m`` in the
unscaled, sign-normalized logit domain (``m_scale = |softmax_scale * log2(e)|``,
so a large common QK offset never quantizes a small split difference); the bf16
kernel keeps its maxima in the scaled log2 domain (``m_scale = 1``). The split
count and ``m_scale`` are compile-time constants, so every partial load and the
scale are issued up front instead of one dependent load per loop trip.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, range_constexpr

from .sparse_decode_attn import HEAD_DIM


@functools.cache
def build_sparse_decode_reduce(*, group_size: int, num_splits: int, m_scale: float):
    """Compile-time specialization of the split-merge kernel and its launcher."""
    G = group_size
    NS = num_splits
    LANES = HEAD_DIM // 4
    m_scale_f = fx.Float32(float(m_scale))

    def _gptr(base, elem_ty, align):
        ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
        return fx.recast_iter(ty, base)

    @flyc.kernel(known_block_size=(LANES, 1, 1))
    def sparse_decode_reduce_kernel(
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        num_kv_heads: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        q_head = fx.Int32(gpu.block_id("y"))
        kvh = q_head // G
        h = q_head % G
        part_m = _gptr(part_m_ptr, fx.Float32, 4)
        part_l = _gptr(part_l_ptr, fx.Float32, 4)
        part_o = _gptr(part_o_ptr, fx.Float32, 16)
        out = _gptr(out_ptr, fx.BFloat16, 8)
        first = (row * num_kv_heads + kvh) * (NS * G) + h
        neg_inf = fx.Float32(float("-inf"))
        zero_f = fx.Float32(0.0)
        d = lane * 4
        v4f = fx.Vector.make_type(4, fx.Float32)

        parts = [first + sp * G for sp in range_constexpr(NS)]
        m_split = [fx.ptr_load(fx.add_offset(part_m, p)) for p in parts]
        l_split = [fx.ptr_load(fx.add_offset(part_l, p)) for p in parts]
        o_split = [
            fx.ptr_load(
                fx.add_offset(part_o, fx.Int64(p) * HEAD_DIM + fx.Int64(d)),
                result_type=v4f,
            )
            for p in parts
        ]
        m_max = m_split[0]
        for sp in range_constexpr(1, NS):
            m_max = fx.maxnumf(m_max, m_split[sp])
        m_safe = (m_max > neg_inf).select(m_max, zero_f)
        o_sum = fx.Vector.filled(4, 0.0, fx.Float32)
        l_sum = zero_f
        for sp in range_constexpr(NS):
            # m_scale turns the part_m difference into log2 units (see above);
            # scale the difference, never the maxima.
            weight = (m_split[sp] > neg_inf).select(
                fx.exp2((m_split[sp] - m_safe) * m_scale_f, fastmath="fast"),
                zero_f,
            )
            o_sum = o_sum + o_split[sp] * weight
            l_sum = l_sum + l_split[sp] * weight
        inv = (l_sum > zero_f).select(fx.Float32(1.0) / l_sum, zero_f)
        o_vec = (o_sum * fx.full(4, inv, fx.Float32)).to(fx.BFloat16)
        num_q_heads = num_kv_heads * G
        fx.ptr_store(
            o_vec,
            fx.add_offset(out, (row * num_q_heads + q_head) * HEAD_DIM + d),
        )

    @flyc.jit
    def launch(
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        num_rows: fx.Int32,
        num_kv_heads: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            sparse_decode_reduce_kernel(
                part_m_ptr,
                part_l_ptr,
                part_o_ptr,
                out_ptr,
                num_kv_heads,
            ).launch(
                grid=(num_rows, num_kv_heads * G, 1),
                block=(LANES, 1, 1),
                stream=stream,
            )

    return launch
