# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Shared device-side gate/up activation helpers for FlyDSL MoE kernels.

Elementwise f32-register helpers (exp2/rcp-based sigmoid, sign-restored tanh, and the
gate*up batch forms) usable by any FlyDSL gemm1 fused gate+up epilog, plus
:func:`gate_up_act`, which picks between them so kernels carry no ``act`` branch.
"""

from collections import namedtuple
from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import as_ir_value, const_expr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw


def sigmoid_batch(xs, *, alpha=1.0):
    """Emit all exponentials before their reciprocals to preserve batch scheduling."""
    e = [fx.exp2(x * fx.Float32(-alpha * LOG2E), fastmath="afn") for x in xs]
    return [fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ei))) for ei in e]


def sigmoid_f32(g, *, alpha=1.0):
    return sigmoid_batch([g], alpha=alpha)[0]


GELU_C = 0.7978845608028654  # sqrt(2 / pi)
GELU_CUBIC = 0.044715  # the cubic term's coefficient in the tanh approximation


def gelu_tanh(values):
    """GELU, tanh approximation, on FP32 values, as x * sigmoid(2u): 0.5 x (1 + tanh(u)) =
    x / (1 + exp(-2u)), u = sqrt(2 / pi) (x + 0.044715 x^3). One exp2 and one reciprocal per
    value (the sign-restored tanh takes more)."""
    inner = [
        x * (fx.Float32(GELU_C) + fx.Float32(GELU_C * GELU_CUBIC) * x * x)
        for x in values
    ]
    s = sigmoid_batch(inner, alpha=2.0)
    return [x * s[i] for i, x in enumerate(values)]


def clamp_gate_up(g, u, neg_limit):
    """Upper-bound the gate and symmetrically clamp the up value."""
    return -fx.max(-g, neg_limit), fx.max(-fx.max(-u, neg_limit), neg_limit)


def silu_mul_batch(gs, us):
    sig = sigmoid_batch(gs)
    return [gs[i] * sig[i] * us[i] for i in range(len(gs))]


def silu_clamped_mul_batch(gates, ups, neg_clamp_limit):
    """Clamped SiLU with unit sigmoid slope and no offset on the up branch."""
    clamped = [clamp_gate_up(gate, up, neg_clamp_limit) for gate, up in zip(gates, ups)]
    return silu_mul_batch([gate for gate, _ in clamped], [up for _, up in clamped])


def swiglu_mul_batch(gs, us, neg_clamp_limit):
    out = []
    for i in range(len(gs)):
        gate, up = clamp_gate_up(gs[i], us[i], neg_clamp_limit)
        out.append(
            gate * sigmoid_f32(fx.Float32(1.702) * gate) * (up + fx.Float32(1.0))
        )
    return out


def tanh_batch(xs):
    """Sign-restored tanh with exp2 and reciprocal operations grouped by stage."""
    neg_two_log2e = fx.Float32(-2.0 * LOG2E)
    es = []
    for x in xs:
        abs_x = fx.max(x, -x)
        es.append(fx.exp2(abs_x * neg_two_log2e, fastmath="afn"))
    recips = [fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + e))) for e in es]
    zero = fx.Float32(0.0)
    out = []
    for i, x in enumerate(xs):
        tanh_abs = (fx.Float32(1.0) - es[i]) * recips[i]
        out.append((x > zero).select(tanh_abs, -tanh_abs))
    return out


def tanh_f32(x):
    return tanh_batch([x])[0]


def tanh_via_sigmoid_f32(x):
    """Tanh identity used by split-K activation, preserving its rounding order."""
    two = fx.Float32(2.0)
    return two * sigmoid_f32(two * x) - fx.Float32(1.0)


def situ_mul(g, u, beta, beta_rcp, lbeta, lbeta_rcp, *, tanh=tanh_f32):
    gate = beta * tanh(g * beta_rcp) * sigmoid_f32(g)
    up = lbeta * tanh(u * lbeta_rcp)
    return gate * up


def situ_mul_batch(gs, us, beta, beta_rcp, lbeta, lbeta_rcp, neg_clamp_limit):
    """SiTUv2 activation (aiter mixed_moe situ_mul_vec4):
        situ(g)    = beta * tanh(g / beta) * sigmoid(g)
        situ_up(u) = linear_beta * tanh(u / linear_beta)
        out        = situ(clamp_gate(g)) * situ_up(clamp_lin(u))
    clamp_gate: g <= +limit (upper only); clamp_lin: u in [-limit, +limit].

    beta/beta_rcp/lbeta/lbeta_rcp and neg_clamp_limit are runtime fx.Float32
    scalars (nothing baked; one kernel serves any beta/limit). neg_clamp_limit is
    -swiglu_limit (host-negated), so the clamp matches the a8w4/mixed_moe situv2
    path exactly: a +inf limit -> -inf -> maximumf no-op = no clamp; a finite
    limit clamps. Do NOT drop the clamp -- at large linear_beta the model expects
    the clamp and no-clamp diverges badly (a16w4 must match a8w4).
    """
    out = []
    for i in range(len(gs)):
        # clamp_gate: g <= +lim (upper only); clamp_lin: u in [-lim, +lim].
        g, u = clamp_gate_up(gs[i], us[i], neg_clamp_limit)
        out.append(situ_mul(g, u, beta, beta_rcp, lbeta, lbeta_rcp))
    return out


class SituParams(NamedTuple):
    """Runtime SiTUv2 scalars, as :func:`situ_mul_batch` wants them.

    Built by :func:`situ_params` so the ``-swiglu_limit`` negation happens once, next
    to the reason for it, instead of inside every caller's epilogue loop.
    """

    beta: object
    beta_rcp: object
    linear_beta: object
    linear_beta_rcp: object
    neg_clamp_limit: object


def situ_params(beta, beta_rcp, linear_beta, linear_beta_rcp, swiglu_limit):
    """Bundle the five runtime SiTUv2 f32 scalars (all fx.Float32, nothing baked)."""
    return SituParams(beta, beta_rcp, linear_beta, linear_beta_rcp, -swiglu_limit)


def gate_up_act(act, gs, us, situ=None):
    """Fused gate+up epilogue activation: ``act(gate) * up``.

    ``act`` is "silu", "silu_clamped", "swiglu", or "situv2";
    ``situ`` carries runtime parameters for every mode except plain "silu".
    """
    if const_expr(act == "silu_clamped"):
        return silu_clamped_mul_batch(gs, us, situ.neg_clamp_limit)
    if const_expr(act == "situv2"):
        return situ_mul_batch(gs, us, *situ)
    if const_expr(act == "swiglu"):
        return swiglu_mul_batch(gs, us, situ.neg_clamp_limit)
    return silu_mul_batch(gs, us)


def fmin_f32(a, b):
    """Scalar f32 min (maps to v_min_num_f32)."""
    return fx.minnumf(fx.Float32(a), fx.Float32(b))


def fclamp_f32(x, lo, hi):
    """Scalar f32 clamp via v_med3_num_f32."""
    return fx.Float32(
        rocdl.fmed3(T.f32, as_ir_value(x), as_ir_value(lo), as_ir_value(hi))
    )


def _tanh_f32(x, tanh_mul):
    """tanh(x) via the sigmoid identity tanh(z) = 2*sigmoid(2z) - 1.

    ``tanh_mul`` is the caller-hoisted ``-2*log2(e)/beta`` multiplier, so this
    evaluates ``2*rcp(1 + exp2(x * tanh_mul)) - 1`` for ``tanh(x/beta)`` in one
    exp2 + one rcp. Saturating rather than branchy: a large positive argument
    drives exp2 to +inf and rcp(+inf) to 0 (-> -1), a large negative one drives
    exp2 to 0 (-> +1), so no |x| fixup or sign select is needed.
    """
    _one = fx.Float32(1.0)
    _two = fx.Float32(2.0)
    exp_val = fx.Float32(rocdl.exp2(T.f32, as_ir_value(x * tanh_mul)))
    rcp_val = fx.Float32(rocdl.rcp(T.f32, _one + exp_val))
    return _two * rcp_val - _one


# Loop-invariant f32 multipliers for the SiTUv2 epilogue, hoisted out of the
# per-element math by situv2_consts().
SituV2Consts = namedtuple("SituV2Consts", "beta gate_tanh_mul linear_beta up_tanh_mul")


def situv2_consts(beta, linear_beta):
    """Fold the SiTUv2 betas into the per-element multipliers, once per kernel.

    The two reciprocals are taken here with v_rcp_f32 rather than passed in from
    the host: both are uniform across the tile, so this is two extra VALU ops per
    kernel, hoisted out of the inner loop, in exchange for two fewer kernel args
    and no way for a caller to hand in a beta and a reciprocal that disagree.
    v_rcp_f32's ~1 ulp sits far below the MXFP4 quantisation this feeds.

    Hoisting keeps the inner loop at 3 exp2 + 3 rcp per element.
    """
    neg_two_log2e = fx.Float32(-2.0 * LOG2E)
    return SituV2Consts(
        beta=beta,
        gate_tanh_mul=neg_two_log2e * fx.Float32(rocdl.rcp(T.f32, as_ir_value(beta))),
        linear_beta=linear_beta,
        up_tanh_mul=neg_two_log2e
        * fx.Float32(rocdl.rcp(T.f32, as_ir_value(linear_beta))),
    )


def fused_situv2_elem(g, u, *, consts):
    """One (gate, up) pair -> SiTUv2 (Kimi-K3 hidden_act="situ").

        beta * tanh(g/beta) * sigmoid(g) * linear_beta * tanh(u/linear_beta)

    ``consts`` comes from situv2_consts(). No clamp: SiTUv2 is bounded by
    construction, so the swiglu limit does not apply.
    """
    sig = sigmoid_f32(g)
    gate_act = consts.beta * _tanh_f32(g, consts.gate_tanh_mul) * sig
    up_act = consts.linear_beta * _tanh_f32(u, consts.up_tanh_mul)
    return gate_act * up_act


def batched_situv2(pairs, *, consts, range_constexpr):
    """Batched SiTUv2 with pipelined exp2/rcp for better TRANS utilisation.

    Same staging idea as batched_silu_swiglu, over the three transcendental
    pairs SiTUv2 needs per element: sigmoid(gate), tanh(gate/beta) and
    tanh(up/linear_beta). Grouping all exp2s, then all rcps, keeps the TRANS
    unit busy instead of stalling on each dependent pair in turn.

    Args:
        pairs: list of (gate, up) f32 value pairs.
        consts: SituV2Consts from situv2_consts().
        range_constexpr: the FlyDSL ``range_constexpr`` helper.

    Returns:
        list of activated f32 values, same length as *pairs*.
    """
    _one = fx.Float32(1.0)
    _two = fx.Float32(2.0)
    nlog2e = fx.Float32(-LOG2E)
    N = len(pairs)
    # Stage 1: all exp2 arguments, then all exp2.
    args = []
    for i in range_constexpr(N):
        g, u = pairs[i]
        args.append(g * nlog2e)  # sigmoid(gate)
        args.append(g * consts.gate_tanh_mul)  # tanh(gate/beta)
        args.append(u * consts.up_tanh_mul)  # tanh(up/linear_beta)
    rocdl.sched_barrier(0)
    exp_vals = []
    for i in range_constexpr(3 * N):
        exp_vals.append(fx.Float32(rocdl.exp2(T.f32, as_ir_value(args[i]))))
    # Stage 2a: 1 + exp
    rocdl.sched_barrier(0)
    sum_vals = []
    for i in range_constexpr(3 * N):
        sum_vals.append(_one + exp_vals[i])
    # Stage 2b: rcp
    rocdl.sched_barrier(0)
    rcp_vals = []
    for i in range_constexpr(3 * N):
        rcp_vals.append(fx.Float32(rocdl.rcp(T.f32, sum_vals[i])))
    # Stage 3: sigmoid / tanh assembly and the final product.
    rocdl.sched_barrier(0)
    results = []
    for i in range_constexpr(N):
        sig = rcp_vals[3 * i]
        gate_tanh = _two * rcp_vals[3 * i + 1] - _one
        up_tanh = _two * rcp_vals[3 * i + 2] - _one
        gate_act = consts.beta * gate_tanh * sig
        results.append(gate_act * (consts.linear_beta * up_tanh))
    return results
