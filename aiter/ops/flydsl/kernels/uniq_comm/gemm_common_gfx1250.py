# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Accepted instruction prefetch and pipelined SiLU for unique-comm GEMM."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import as_ir_value, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..gemm_common_gfx1250 import (
    batched_situv2,
    fclamp_f32,
    fmin_f32,
    fused_silu_swiglu_elem,
    fused_situv2_elem,
    make_lds_copy_ops,
    situv2_consts,
    workgroup_barrier,
)

__all__ = [
    "batched_situv2",
    "fused_silu_swiglu_elem",
    "fused_situv2_elem",
    "make_lds_copy_ops",
    "situv2_consts",
    "workgroup_barrier",
]

KERNEL_PREFETCH_MAX_BYTES = 56 * 1024
_PREFETCH_CHUNK_SHIFT = 12
_HWREG_MODE_SCALAR_PREFETCH_EN = 1 | (24 << 6)


def _kernel_code_span(func_index):
    """Return this call site's address and its span to the function end."""

    def asm(result_type, text):
        return llvm_dialect.InlineAsmOp(
            res=result_type,
            operands_=[],
            asm_string=text,
            constraints="=s",
            has_side_effects=True,
            is_align_stack=False,
        ).res

    # FlyDSL has no code-address/size query. LLVM's assembler provides the
    # function-end label, numbered by definition order within the GPU module.
    label = f".Lkprefetch{func_index}"
    pc = asm(T.i64, f"{label}:\ns_getpc_b64 $0")
    size = asm(T.i32, f"s_mov_b32 $0, .Lfunc_end{func_index}-{label}")
    return fx.Int64(pc) - 4, fx.Int32(size)


def prefetch_kernel_code(num_waves, func_index=0, prefetch_prologue=False):
    """Prefetch up to 56 KiB of code, distributing 4 KiB chunks over waves.

    Call once at a kernel entry, never inside a persistent task loop.
    ``func_index`` is the function's definition-order index in its GPU module.
    """
    assert num_waves > 0
    # FlyDSL has no s_setreg or instruction-prefetch wrapper. The intrinsics
    # implement PR #7827's explicit MODE.SCALAR_PREFETCH_EN and SQC-I$ prefetch.
    llvm_dialect.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [fx.Int32(_HWREG_MODE_SCALAR_PREFETCH_EN).ir_value(), fx.Int32(1).ir_value()],
        [],
        [],
    )
    if prefetch_prologue:
        # FlyDSL has no PC-relative instruction-prefetch wrapper. The caller
        # enables this only for large clustered GEMMs with more than 4 KiB
        # of code. Fetch their cold prologue before computing the full span.
        llvm_dialect.InlineAsmOp(
            res=None,
            operands_=[],
            asm_string="s_wait_xcnt 0\ns_prefetch_inst_pc_rel 0x0, null, 31",
            constraints="~{memory}",
            has_side_effects=True,
            is_align_stack=False,
        )
    start, size = _kernel_code_span(func_index)
    # S_PREFETCH_INST rounds its address down to 128 B. Include that prefix
    # in the span so an unaligned call site does not omit the final code line.
    size = size + fx.Int32(start & 127)
    start = start & -128
    cap = fx.Int32(KERNEL_PREFETCH_MAX_BYTES)
    span = (size < cap).select(size, cap)
    last_line = ((span - 1) >> 7) << 7
    wave = fx.Int32(rocdl.wave_id())
    chunks = KERNEL_PREFETCH_MAX_BYTES >> _PREFETCH_CHUNK_SHIFT
    for i in range_constexpr(-(-chunks // num_waves)):
        off = (fx.Int32(i * num_waves) + wave) << _PREFETCH_CHUNK_SHIFT
        off = (off < last_line).select(off, last_line)
        lines = (span - off + 127) >> 7
        lines = (lines < 32).select(lines, fx.Int32(32)) - 1
        ptr = llvm_dialect.IntToPtrOp(
            llvm_dialect.PointerType.get(address_space=1),
            (start + fx.Int64(off)).ir_value(),
        ).result
        # ISA 8.5 requires translated memory addresses before scalar prefetch.
        # FlyDSL has no s_wait_xcnt wrapper in the supported release.
        llvm_dialect.InlineAsmOp(
            res=None,
            operands_=[],
            asm_string="s_wait_xcnt 0",
            constraints="~{memory}",
            has_side_effects=True,
            is_align_stack=False,
        )
        llvm_dialect.call_intrinsic(
            None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
        )


def batched_silu_swiglu(
    pairs,
    *,
    swiglu,
    limit_f32,
    neg_limit_f32,
    range_constexpr,
    chunk=4,
    gate_fma=False,
    sigmoid_fma=False,
    clamp_chunk=0,
):
    """Batched silu/swiglu with pipelined tanh for better TRANS utilisation.

    Uses v_tanh_f32 (1 TRANS op) instead of exp2+rcp (2 TRANS ops):
        sigmoid(x) = 0.5*(1 + tanh(x/2))

    Tanh is issued in groups of CHUNK; after each group a sched_barrier
    lets the compiler interleave the previous group's VALU consumers
    (add-one, mul-half, final products) with the next group's TRANS
    latency, avoiding a long TRANS-only stall.

    Args:
        pairs: list of (gate, up) f32 value pairs.
        swiglu: True for swiglu, False for silu.
        limit_f32, neg_limit_f32: clamp bounds.
        range_constexpr: the FlyDSL ``range_constexpr`` helper.

    Returns:
        list of activated f32 values, same length as *pairs*.
    """
    if clamp_chunk and len(pairs) > clamp_chunk:
        return [
            value
            for begin in range_constexpr(0, len(pairs), clamp_chunk)
            for value in batched_silu_swiglu(
                pairs[begin : begin + clamp_chunk],
                swiglu=swiglu,
                limit_f32=limit_f32,
                neg_limit_f32=neg_limit_f32,
                range_constexpr=range_constexpr,
                chunk=chunk,
                gate_fma=gate_fma,
                sigmoid_fma=sigmoid_fma,
            )
        ]
    _one = fx.Float32(1.0)
    _half = fx.Float32(0.5)
    _half_scale = fx.Float32((1.702 * 0.5) if swiglu else 0.5)
    N = len(pairs)
    assert not gate_fma or not swiglu
    CHUNK = chunk
    # Stage 1: clamp all pairs
    gs, us = [], []
    for i in range_constexpr(N):
        g = fmin_f32(pairs[i][0], limit_f32)
        if gate_fma:
            g = g * _half
        u = fclamp_f32(pairs[i][1], neg_limit_f32, limit_f32)
        gs.append(g)
        us.append(u)
    rocdl.sched_barrier(0)
    # Stage 2+3 interleaved: issue CHUNK tanh, then consume previous CHUNK.
    tanh_vals = [None] * N
    results = [None] * N
    n_chunks = (N + CHUNK - 1) // CHUNK
    for c in range_constexpr(n_chunks):
        lo = c * CHUNK
        hi = min(lo + CHUNK, N)
        for i in range_constexpr(lo, hi):
            tanh_vals[i] = fx.Float32(
                rocdl.tanh(
                    T.f32, as_ir_value(gs[i] if gate_fma else gs[i] * _half_scale)
                )
            )
        rocdl.sched_barrier(0)
        prev_lo = (c - 1) * CHUNK if c > 0 else None
        prev_hi = lo if c > 0 else None
        if prev_lo is not None:
            for i in range_constexpr(prev_lo, prev_hi):
                sig = (
                    fx.Float32(fx.fma(_half, tanh_vals[i], _half))
                    if sigmoid_fma
                    else _half * (_one + tanh_vals[i])
                )
                if gate_fma:
                    results[i] = fx.Float32(fx.fma(gs[i], tanh_vals[i], gs[i])) * us[i]
                elif swiglu:
                    results[i] = gs[i] * sig * (us[i] + _one)
                else:
                    results[i] = gs[i] * sig * us[i]
    # Drain last chunk's VALU
    drain_lo = (n_chunks - 1) * CHUNK
    for i in range_constexpr(drain_lo, N):
        sig = (
            fx.Float32(fx.fma(_half, tanh_vals[i], _half))
            if sigmoid_fma
            else _half * (_one + tanh_vals[i])
        )
        if gate_fma:
            results[i] = fx.Float32(fx.fma(gs[i], tanh_vals[i], gs[i])) * us[i]
        elif swiglu:
            results[i] = gs[i] * sig * (us[i] + _one)
        else:
            results[i] = gs[i] * sig * us[i]
    return results
