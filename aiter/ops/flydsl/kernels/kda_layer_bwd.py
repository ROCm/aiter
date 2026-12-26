# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Element-wise and row-wise kernels of the Kimi Delta Attention layer.

Launch wrappers are in ``../kda_layer_bwd.py``. Every tensor is contiguous
fp32 and addressed through a flat unit-stride view; the wrapper guarantees
both.

* ``l2norm_bwd``: one wave per row, rows of ``K`` (a multiple of 64).
* ``proj_epilogue``: the KDA decay gate (forward / backward) and the output
  gate sigmoid, applied in place to an fp32 projection GEMM result.

Factories take the device index only as a cache key: a compiled handle does not
launch on another device.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

_DEFAULT_STREAM = fx.Stream(None)
WAVE = 64

# ``proj_epilogue`` modes. aux / out2 are fp32 [M, N]. The KDA gate modes read
# an fp32 parameter vector P = [A_log (H) | lower_bound (1) | dt_bias (N)] with
# H = N // group, and use z = x + dt_bias[col], a = exp(A_log[col // group]):
EPI_KDA_GATE = 1  # x = -a * softplus(z)
EPI_KDA_GATE_BWD = 2  # x = dz = aux * -a * sigmoid(z); out2 = aux * -a * softplus(z)
EPI_SIGMOID = 3  # x = sigmoid(x)
EPI_SIGMOID_MUL = 4  # x = sigmoid(x) * aux
EPI_KDA_SAFE_GATE = 5  # x = lower_bound * sigmoid(a * z)
EPI_KDA_SAFE_GATE_BWD = 6  # x = dz = aux * d gate / dz; out2 = dz * z
EPI_KDA_MODES = (
    EPI_KDA_GATE,
    EPI_KDA_GATE_BWD,
    EPI_KDA_SAFE_GATE,
    EPI_KDA_SAFE_GATE_BWD,
)
EPI_AUX_MODES = (EPI_KDA_GATE_BWD, EPI_KDA_SAFE_GATE_BWD, EPI_SIGMOID_MUL)
EPI_BWD_MODES = (EPI_KDA_GATE_BWD, EPI_KDA_SAFE_GATE_BWD)
EPI_BLOCK = 256


def _flat(t, span):
    return fx.Tensor(fx.make_view(fx.get_iter(t), fx.make_layout(span, 1)))


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.exp(-x))


def _wave_sum(v):
    for sh in [32, 16, 8, 4, 2, 1]:
        v = v + v.shuffle_xor(fx.Int32(sh), fx.Int32(WAVE))
    return v


@functools.lru_cache(maxsize=32)
def create_l2norm_bwd_kernel(
    dim: int, eps: float, waves: int, device: int | None = None
):
    """x, dy, dx: [rows, dim]. y = x / max(||x||, eps)."""
    E = dim // WAVE
    block = waves * WAVE

    @flyc.kernel(known_block_size=[block, 1, 1])
    def l2norm_bwd_kernel(
        x: fx.Tensor, dy: fx.Tensor, dx: fx.Tensor, rows: fx.Int64, span: fx.Int64
    ):
        x = _flat(x, span)
        dy = _flat(dy, span)
        dx = _flat(dx, span)
        tid = fx.Int64(fx.thread_idx.x)
        row = fx.Int64(fx.block_idx.x) * waves + tid // WAVE
        lane = tid % WAVE
        safe = (row < rows).select(row, fx.Int64(0))
        offs = [safe * dim + lane + e * WAVE for e in range_constexpr(E)]
        xv = [fx.Float32(x[o]) for o in offs]
        gv = [fx.Float32(dy[o]) for o in offs]
        ss = fx.Float32(0.0)
        dot = fx.Float32(0.0)
        for e in range_constexpr(E):
            ss = ss + xv[e] * xv[e]
            dot = dot + xv[e] * gv[e]
        ss = _wave_sum(ss)
        dot = _wave_sum(dot)
        norm = fx.sqrt(ss)
        clamped = norm < fx.Float32(eps)
        inv = fx.Float32(1.0) / clamped.select(fx.Float32(eps), norm)
        # below eps the norm is a constant, so the projection term vanishes
        proj = clamped.select(fx.Float32(0.0), dot * inv * inv * inv)
        if row < rows:
            for e in range_constexpr(E):
                dx[offs[e]] = gv[e] * inv - xv[e] * proj

    @flyc.jit
    def launch(
        x: fx.Tensor,
        dy: fx.Tensor,
        dx: fx.Tensor,
        rows: fx.Int64,
        span: fx.Int64,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        l2norm_bwd_kernel(x, dy, dx, rows, span).launch(
            grid=((rows + waves - 1) // waves, 1, 1), block=(block, 1, 1), stream=stream
        )

    return launch


@functools.lru_cache(maxsize=32)
def create_proj_epilogue_kernel(
    mode: int, n: int, group: int = 1, device: int | None = None
):
    """x: [rows, n], transformed in place by ``mode`` (an ``EPI_*``); p: the
    KDA gate parameter vector (gate modes); aux / out2: [rows, n]. One
    element per thread."""
    if mode not in range(EPI_KDA_GATE, EPI_KDA_SAFE_GATE_BWD + 1):
        raise ValueError(f"unsupported epilogue mode {mode}")
    if group <= 0 or n % group:
        raise ValueError(f"group {group} must divide n = {n}")
    kda = mode in EPI_KDA_MODES
    bwd = mode in EPI_BWD_MODES
    safe = mode in (EPI_KDA_SAFE_GATE, EPI_KDA_SAFE_GATE_BWD)
    heads = n // group

    @flyc.kernel(known_block_size=[EPI_BLOCK, 1, 1])
    def proj_epilogue_kernel(
        x: fx.Tensor, p: fx.Tensor, aux: fx.Tensor, out2: fx.Tensor, span: fx.Int64
    ):
        x = _flat(x, span)
        aux = _flat(aux, span)
        out2 = _flat(out2, span)
        p = _flat(p, heads + 1 + n)
        i = fx.Int64(fx.block_idx.x) * EPI_BLOCK + fx.Int64(fx.thread_idx.x)
        if i < span:
            col = i % n
            one = fx.Float32(1.0)
            v = fx.Float32(x[i])
            a = one
            lb = one
            if const_expr(kda):
                a = fx.exp(fx.Float32(p[col // group]))
                lb = fx.Float32(p[heads])
                v = v + fx.Float32(p[heads + 1 + col])
            av = v
            if const_expr(mode in EPI_AUX_MODES):
                av = fx.Float32(aux[i])
            res2 = v
            if const_expr(mode == EPI_SIGMOID):
                res = one / (one + fx.exp(-v))
            elif const_expr(mode == EPI_SIGMOID_MUL):
                res = av / (one + fx.exp(-v))
            elif const_expr(safe):
                s_ = one / (one + fx.exp(-(a * v)))
                if const_expr(bwd):
                    res = av * lb * s_ * (one - s_) * a
                    res2 = res * v
                else:
                    res = lb * s_
            else:
                sig = one / (one + fx.exp(-v))
                # softplus(v) = max(v, 0) + log(1 + exp(-|v|))
                sp = fx.max(v, fx.Float32(0.0)) + fx.log(one + fx.exp(-fx.max(v, -v)))
                if const_expr(bwd):
                    res = -av * a * sig
                    res2 = -av * a * sp
                else:
                    res = -a * sp
            x[i] = res
            if const_expr(bwd):
                out2[i] = res2

    @flyc.jit
    def launch(
        x: fx.Tensor,
        p: fx.Tensor,
        aux: fx.Tensor,
        out2: fx.Tensor,
        span: fx.Int64,
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        proj_epilogue_kernel(x, p, aux, out2, span).launch(
            grid=((span + EPI_BLOCK - 1) // EPI_BLOCK, 1, 1),
            block=(EPI_BLOCK, 1, 1),
            stream=stream,
        )

    return launch
