# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Engram post-projection gate and residual update (DeepSeek-V4.1, gfx1250).

For a residual ``hidden [N, HC, D]`` and the Engram wkv projection
``kv [N, (HC + 1) * D]`` (``HC`` branch keys, then the shared value), each
(token, branch) row computes, in fp32::

    rstd = rsqrt(mean(r^2) + eps) * rsqrt(mean(key^2) + eps)
    dot  = sum(r * w * key) * rstd / sqrt(D)
    gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))     # 0 for masked tokens
    out  = r + gate * value                                     # cast to hidden's dtype

The elementwise operation order of ATOM's ``_engram_post_wkv_kernel`` (Triton):
the products are ``(r * w) * key``, ``r + gate * value`` is a multiply then an
add, and rsqrt / sqrt / max are the same hardware ops. Only the reduction tree
differs (8-wide per thread, wave butterfly, wave partials), so outputs are equal
or one output ulp apart. One block handles one (token, branch) row, as there.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, ReductionOp, T

from .mega_moe_tp.common import bld, bst, lds_ld, lds_st, rsrc

_WAVE = 32
_VEC = 8  # 8 16-bit values = one 128-bit load/store.
_LOG2E = 1.4426950408889634
_FEW_ROWS = 256  # (token, branch) rows below which latency dominates
MAX_VECTORS_PER_THREAD = 8  # register budget: 20 VGPRs a vector step
MAX_DIM = _VEC * 1024 * MAX_VECTORS_PER_THREAD
_SUMS = 3  # sum r^2, sum key^2, sum r * w * key
_DTYPES = {"bf16": fx.BFloat16, "f16": fx.Float16}


def _hw(x, name):
    # Raw intrinsic: Triton lowers tl.rsqrt / tl.sqrt to the single hardware
    # v_rsq_f32 / v_sqrt_f32; the fx math ops expand to the IEEE-accurate
    # sequences, whose results differ in the last bit (and add latency).
    return fx.Float32(llvm.call_intrinsic(T.f32, name, [x.ir_value()], [], []))


def default_threads(dim: int, rows: int) -> int:
    """Threads of a block (whole waves, whole 16-byte vectors per thread).

    Few rows (decode) are latency bound: 2 vectors a thread. Many rows are
    bandwidth bound: ~5 vectors a thread, so more blocks are resident and the
    block reduction is cheaper. (gfx1250, D = 5120: 320 / 128 threads.)
    """
    vectors = dim // _VEC
    order = (2, 3, 4, 5, 6, 8) if rows <= _FEW_ROWS else (5, 4, 6, 3, 8, 2)
    for vpt in order:
        threads = vectors // vpt
        if vectors % vpt == 0 and threads % _WAVE == 0 and threads <= 1024:
            return threads
    # Ragged: ~4 vectors a thread, the tail masked.
    return min(1024, -(-vectors // (4 * _WAVE)) * _WAVE)


@functools.cache
def build_engram_post_wkv_gfx1250(
    dim: int,
    hc: int,
    hidden_dtype: str = "bf16",
    kv_dtype: str = "bf16",
    has_mask: bool = False,
    threads: int = 128,
):
    """Build the gate for ``hc`` branches of width ``dim`` (fp32 gate weight),
    one ``threads``-thread block a (token, branch) row."""
    if dim <= 0 or dim % _VEC:
        raise ValueError(f"dim must be a positive multiple of {_VEC}, got {dim}")
    if hidden_dtype not in _DTYPES or kv_dtype not in _DTYPES:
        raise ValueError(f"dtypes must be in {sorted(_DTYPES)}")
    if threads % _WAVE or not 0 < threads <= 1024:
        raise ValueError(f"threads must be a multiple of {_WAVE} up to 1024")
    if -(-dim // _VEC // threads) > MAX_VECTORS_PER_THREAD:
        raise ValueError(
            f"dim {dim} needs more than {MAX_VECTORS_PER_THREAD} vectors a thread"
        )
    h_ty, kv_ty = _DTYPES[hidden_dtype], _DTYPES[kv_dtype]
    vectors = dim // _VEC
    waves = threads // _WAVE
    vpt = -(-vectors // threads)
    full = vpt * threads == vectors  # no ragged tail
    row_bytes = dim * 2
    kv_row_bytes = (hc + 1) * dim * 2
    inv_sqrt_dim = float(dim) ** -0.5

    def unpack(raw, ty):
        return fx.Vector(raw).bitcast(ty).to(fx.Float32)

    @flyc.kernel(
        name=f"engram_post_wkv_d{dim}_hc{hc}_{hidden_dtype}_{kv_dtype}"
        f"{'_mask' if has_mask else ''}_t{threads}_gfx1250",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        hidden_addr: Int64,
        kv_addr: Int64,
        weight_addr: Int64,
        mask_addr: Int64,
        output_addr: Int64,
        epsilon: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid // fx.Int32(_WAVE)
        row = fx.Int32(gpu.block_id("x"))  # token * hc + branch
        token = row // fx.Int32(hc)
        branch = row % fx.Int32(hc)

        row_off = fx.Int64(row) * fx.Int64(row_bytes)
        kv_row = kv_addr + fx.Int64(token) * fx.Int64(kv_row_bytes)
        hidden_rs = rsrc(hidden_addr + row_off, row_bytes)
        output_rs = rsrc(output_addr + row_off, row_bytes)
        key_rs = rsrc(kv_row + fx.Int64(branch) * fx.Int64(row_bytes), row_bytes)
        value_rs = rsrc(kv_row + fx.Int64(hc * row_bytes), row_bytes)
        weight_rs = rsrc(weight_addr + fx.Int64(branch) * fx.Int64(dim * 4), dim * 4)

        # Issue every load first; the value is only needed after the reduction.
        res, key, val, wgt, live = [], [], [], [], []
        for step in range_constexpr(vpt):
            idx = tid + fx.Int32(step * threads)
            ok = idx < fx.Int32(vectors)
            byte = ok.select(idx, fx.Int32(0)) * fx.Int32(_VEC * 2)
            live.append(ok)
            res.append(bld(hidden_rs, byte, 0, T.vec(4, T.i32)))
            key.append(bld(key_rs, byte, 0, T.vec(4, T.i32)))
            wgt.append(
                [
                    bld(
                        weight_rs,
                        byte * fx.Int32(2) + fx.Int32(16 * h),
                        0,
                        T.vec(4, T.f32),
                    )
                    for h in range_constexpr(2)
                ]
            )
            val.append(bld(value_rs, byte, 0, T.vec(4, T.i32)))
        # The scheduler otherwise sinks the value loads past the reduction's
        # waits, adding a second memory round trip (the latency of small T).
        rocdl.sched_barrier(0)

        zero = fx.Float32(0.0)
        sums = [zero] * _SUMS
        resf = []
        for step in range_constexpr(vpt):
            r = unpack(res[step], h_ty)
            k = unpack(key[step], kv_ty)
            w = fx.Vector.from_elements(
                [fx.Vector(wgt[step][i // 4])[i % 4] for i in range_constexpr(_VEC)],
                fx.Float32,
            )
            parts = [r * r, k * k, (r * w) * k]
            for s in range_constexpr(_SUMS):
                part = parts[s].reduce(ReductionOp.ADD, zero)
                if const_expr(not full):
                    part = live[step].select(part, zero)
                sums[s] = sums[s] + part
            resf.append(r)

        for offset in (16, 8, 4, 2, 1):
            sums = [v + v.shuffle_xor(offset, _WAVE) for v in sums]
        shared = fx.SharedAllocator(static=False).allocate(waves * _SUMS * 4)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))
        # After the butterfly every lane holds the wave sums: all store (no branch).
        for s in range_constexpr(_SUMS):
            lds_st(lds, (wave * fx.Int32(_SUMS) + fx.Int32(s)) * fx.Int32(4), sums[s])
        gpu.barrier()
        # Every thread sums the wave partials in the same order (LDS broadcast).
        tot = [zero] * _SUMS
        for wv in range_constexpr(waves):
            for s in range_constexpr(_SUMS):
                tot[s] = tot[s] + fx.Float32(lds_ld(lds, (wv * _SUMS + s) * 4, T.f32))

        rstd = _hw(tot[0] / fx.Float32(dim) + epsilon, "llvm.amdgcn.rsq.f32")
        rstd = rstd * _hw(tot[1] / fx.Float32(dim) + epsilon, "llvm.amdgcn.rsq.f32")
        dot = tot[2] * rstd * fx.Float32(inv_sqrt_dim)
        # maxnum like tl.maximum: a NaN dot (inf key) clamps to 1e-6, as in Triton.
        clamped = fx.arith.maxnumf(fmath.absf(dot), fx.Float32(1e-6))
        magnitude = _hw(clamped, "llvm.amdgcn.sqrt.f32")
        signed = fmath.copysign(magnitude, dot)  # keeps -0.0 like the Triton bit trick
        # sigmoid as tl.sigmoid: 1 / (1 + exp2(-x * log2(e)))
        neg = fmath.exp2(-signed * fx.Float32(_LOG2E))
        gate = fx.Float32(1.0) / (fx.Float32(1.0) + neg)
        if const_expr(has_mask):
            flag = fx.Int8(bld(rsrc(mask_addr), token, 0, T.i8))
            gate = (flag != fx.Int8(0)).select(gate, zero)

        for step in range_constexpr(vpt):
            v = unpack(val[step], kv_ty)
            out = (resf[step] + v * gate).to(h_ty).bitcast(fx.Int32)
            byte = (tid + fx.Int32(step * threads)) * fx.Int32(_VEC * 2)
            if const_expr(full):
                bst(out, output_rs, byte, 0)
            else:
                if live[step]:
                    bst(out, output_rs, byte, 0)

    @flyc.jit
    def launch(
        hidden_addr: Int64,
        kv_addr: Int64,
        weight_addr: Int64,
        mask_addr: Int64,
        output_addr: Int64,
        rows: Int32,
        epsilon: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            hidden_addr, kv_addr, weight_addr, mask_addr, output_addr, epsilon
        ).launch(
            grid=(fx.Int64(rows), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
