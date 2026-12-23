# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Row-level split-KV reduce + fused gate epilogue for the Muse D64 fp8_extend
# kernel (aiter/ops/flydsl/kernels/fp8_extend_muse.py).
"""FlyDSL row reduce for split-KV Muse fp8_extend: merge segment partials
(O, m, l) with exp2 weights, divide by row sum, multiply v_descale, and
optionally apply the head-RMSNorm x sigmoid output gate (bf16 rounding first,
fp32 math, XOR 8/4/2/1 reduction tree, one bf16 store)."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import arith
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    _to_raw,
    buf_base_i64,
    buf_copy_store,
    current_raw_stream,
    ptr_buf_tensor,
)

GATE_HEAD_DIM = 64
NO_REF = -1.0e30


def _f32(v):
    return arith.constant(float(v), type=T.f32)


def _i32c(v):
    return arith.constant(int(v), type=T.i32)


def _aot_cache():
    # Same cache object as the main extend launcher (cache names are unique per
    # creating module); main 16-key and reduce 2-key entries share it.
    from aiter.ops.flydsl.kernels.fp8_extend_muse import _muse_aot_cache

    return _muse_aot_cache()


@functools.lru_cache(maxsize=4)
def _launcher(has_gate):
    from aiter.aot.flydsl.aot_launch import bind_aot

    @flyc.kernel(name="muse_extend_reduce")
    def reduce_kernel(
        parts_o: fx.Tensor,
        parts_m: fx.Tensor,
        parts_l: fx.Tensor,
        vd: fx.Tensor,
        out: fx.Tensor,
        gate: fx.Tensor,
        num_heads: fx.Int32,
        out_s0: fx.Int32,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
        segments: fx.Int32,
        p_segs: fx.Int32,
    ):
        tok = fx.block_idx.x
        head = fx.block_idx.y
        d = fx.Int32(fx.thread_idx.x)
        vd_r = buffer_ops.create_buffer_resource(vd, max_size=True)
        v_descale = arith.bitcast(
            T.f32,
            _to_raw(
                buffer_ops.buffer_load(
                    vd_r, 0, vec_width=1, dtype=T.i32, is_scalar=True
                )
            ),
        )

        po = ptr_buf_tensor(buf_base_i64(parts_o), fx.Float32)
        pm = ptr_buf_tensor(buf_base_i64(parts_m), fx.Float32)
        pl = ptr_buf_tensor(buf_base_i64(parts_l), fx.Float32)
        base = (fx.Int32(tok) * num_heads + fx.Int32(head)) * p_segs

        gmax0 = _to_raw(_f32(NO_REF))
        # Two-element state avoids a single loop-carried scalar value in FlyDSL
        # range loops; both entries hold the running max.
        for ii, st in range(0, segments, 1, init=[gmax0, gmax0]):
            idx = base + fx.Int32(ii)
            m_raw = _to_raw(pm[idx])
            l_raw = _to_raw(pl[idx])
            pos = arith.cmpf(arith.CmpFPredicate.OGT, l_raw, _f32(0.0))
            m_eff = arith.select(pos, m_raw, _f32(NO_REF))
            new_m = arith.maximumf(_to_raw(fx.Float32(st[0])), m_eff)
            fin_m = yield [new_m, new_m]
        gmax = fin_m[0] if isinstance(fin_m, (list, tuple)) else _to_raw(fin_m)

        o_init = _to_raw(_f32(0.0))
        l_init = _to_raw(_f32(0.0))
        for ii, st in range(0, segments, 1, init=[o_init, l_init]):
            idx = base + fx.Int32(ii)
            m_raw = _to_raw(pm[idx])
            l_raw = _to_raw(pl[idx])
            o_raw = _to_raw(po[idx * 64 + d])
            pos = arith.cmpf(arith.CmpFPredicate.OGT, l_raw, _f32(0.0))
            w = arith.select(
                pos, fx.rocdl.exp2(T.f32, arith.subf(m_raw, gmax)), _f32(0.0)
            )
            new_o = arith.addf(_to_raw(fx.Float32(st[0])), arith.mulf(w, o_raw))
            new_l = arith.addf(_to_raw(fx.Float32(st[1])), arith.mulf(w, l_raw))
            fin_acc = yield [new_o, new_l]
        acc_o, acc_l = fin_acc[0], fin_acc[1]

        valid_l = arith.cmpf(arith.CmpFPredicate.OGT, acc_l, _f32(0.0))
        safe_l = arith.select(valid_l, acc_l, _f32(1.0))
        # Reduce forms v_descale * (acc_o / l); the non-split store forms
        # inv = v_descale / l then o_acc * inv. Algebraically equal, with a
        # 1-ulp fp32 rounding-order difference only.
        val = arith.select(
            valid_l,
            arith.mulf(v_descale, arith.divf(acc_o, safe_l)),
            _f32(0.0),
        )
        out_pos = tok * out_s0 + head * GATE_HEAD_DIM + d
        ov = ptr_buf_tensor(buf_base_i64(out), fx.BFloat16)
        if fx.const_expr(not has_gate):
            buf_copy_store(ov, out_pos, fx.Float32(val).to(fx.BFloat16), fx.BFloat16)
        else:
            x = fx.Float32(val).to(fx.BFloat16).to(fx.Float32)
            sq = x * x
            t = sq + fx.gpu.shuffle_xor(sq, 1, 64)
            b0 = fx.gpu.shuffle_xor(sq, 32, 64)
            b1 = fx.gpu.shuffle_xor(sq, 33, 64)
            ss = (t + b0) + b1
            ss = ss + fx.gpu.shuffle_xor(ss, 16, 64)
            ss = ss + fx.gpu.shuffle_xor(ss, 8, 64)
            ss = ss + fx.gpu.shuffle_xor(ss, 4, 64)
            ss = ss + fx.gpu.shuffle_xor(ss, 2, 64)
            ss_i = arith.bitcast(T.i32, _to_raw(ss))
            ss0 = fx.Float32(
                arith.bitcast(T.f32, _rocdl.readlane(T.i32, ss_i, _i32c(0)))
            )
            inv_nrm = fmath.rsqrt(ss0 * fx.Float32(1.0 / GATE_HEAD_DIM) + gate_eps)
            gv = ptr_buf_tensor(buf_base_i64(gate), fx.BFloat16)
            g_val = fx.Float32(gv[tok * gate_s0 + head * GATE_HEAD_DIM + d])
            sig = fx.Float32(1.0) / (
                fx.Float32(1.0) + fmath.exp(fx.Float32(0.0) - g_val)
            )
            res = (x * inv_nrm) * sig
            buf_copy_store(ov, out_pos, res.to(fx.BFloat16), fx.BFloat16)

    @flyc.jit
    def launch(
        parts_o: fx.Tensor,
        parts_m: fx.Tensor,
        parts_l: fx.Tensor,
        vd: fx.Tensor,
        out: fx.Tensor,
        gate: fx.Tensor,
        num_heads: fx.Int32,
        out_s0: fx.Int32,
        gate_s0: fx.Int32,
        gate_eps: fx.Float32,
        segments: fx.Int32,
        p_segs: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream,
    ):
        reduce_kernel(
            parts_o,
            parts_m,
            parts_l,
            vd,
            out,
            gate,
            num_heads,
            out_s0,
            gate_s0,
            gate_eps,
            segments,
            p_segs,
        ).launch(
            grid=(fx.Int64(grid_x), fx.Int64(grid_y), 1),
            block=(64, 1, 1),
            stream=stream,
        )

    bind_aot(launch, _aot_cache(), (GATE_HEAD_DIM, bool(has_gate)))
    return launch


def muse_extend_reduce(
    out,
    v_descale,
    partials,
    segments,
    num_heads,
    output_gate=None,
    output_gate_norm_eps=None,
):
    if partials is None or not isinstance(partials, tuple) or len(partials) != 4:
        raise ValueError("partials must be (O, M, L, max_segments)")
    parts_o, parts_m, parts_l, p_segs = partials
    if (
        isinstance(segments, bool)
        or not isinstance(segments, int)
        or segments < 2
        or segments > 8
    ):
        raise ValueError("reduce requires segments in [2, 8]")
    if (
        isinstance(p_segs, bool)
        or not isinstance(p_segs, int)
        or p_segs < segments
        or p_segs > 8
    ):
        raise ValueError("partials max_segments must be an integer in [segments, 8]")
    if (
        not isinstance(out, torch.Tensor)
        or out.dtype != torch.bfloat16
        or out.dim() != 3
        or out.shape[2] != GATE_HEAD_DIM
        or out.stride(2) != 1
        or out.stride(1) != GATE_HEAD_DIM
    ):
        raise ValueError("out must be bf16 [tokens, heads, 64] with head stride 64")
    if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads <= 0:
        raise ValueError("num_heads must be a positive integer")
    if int(num_heads) != int(out.shape[1]):
        raise ValueError("num_heads must match out.shape[1]")
    if (
        not isinstance(v_descale, torch.Tensor)
        or v_descale.dtype != torch.float32
        or v_descale.numel() != 1
    ):
        raise ValueError("v_descale must be f32[1]")
    if v_descale.ndim == 0:
        v_descale = v_descale.reshape(1)
    if v_descale.device != out.device:
        raise ValueError("v_descale must be on out device")
    has_gate = output_gate is not None
    if has_gate != (output_gate_norm_eps is not None):
        raise ValueError("output_gate and output_gate_norm_eps must be given together")
    gate = output_gate if has_gate else out
    gate_s0 = int(output_gate.stride(0)) if has_gate else 0
    gate_eps = float(output_gate_norm_eps) if has_gate else 0.0
    if has_gate and (
        not isinstance(output_gate, torch.Tensor)
        or output_gate.dtype != torch.bfloat16
        or output_gate.dim() != 2
        or output_gate.stride(1) != 1
        or int(output_gate.stride(0)) < int(output_gate.shape[1])
        or tuple(output_gate.shape) != (out.shape[0], out.shape[1] * out.shape[2])
        or output_gate.device != out.device
    ):
        raise ValueError("output_gate must be bf16 [tokens, heads*64]")
    if not math.isfinite(gate_eps) or (has_gate and gate_eps <= 0.0):
        raise ValueError("output_gate_norm_eps must be positive and finite")
    total_tokens = int(out.shape[0])
    for t, name in ((parts_o, "O"), (parts_m, "M"), (parts_l, "L")):
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.float32
            or t.dim() != 1
            or t.device != out.device
        ):
            raise ValueError(f"partials {name} must be flat f32 on out device")
    need_o = total_tokens * int(num_heads) * p_segs * GATE_HEAD_DIM
    need_ml = total_tokens * int(num_heads) * p_segs
    if (
        parts_o.numel() < need_o
        or parts_m.numel() < need_ml
        or parts_l.numel() < need_ml
    ):
        raise ValueError(
            "partials tensors are too small for tokens * num_heads * max_segments"
        )
    dev_idx = out.device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream = current_raw_stream(dev_idx)
    _run_compiled(
        _launcher(bool(has_gate)),
        parts_o,
        parts_m,
        parts_l,
        v_descale,
        out,
        gate,
        int(num_heads),
        int(out.stride(0)),
        int(gate_s0),
        float(gate_eps),
        int(segments),
        int(p_segs),
        int(total_tokens),
        int(num_heads),
        fx.Stream(stream),
    )
