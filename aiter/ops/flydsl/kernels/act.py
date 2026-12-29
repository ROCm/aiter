# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Shared device-side gate/up activation helpers for FlyDSL MoE kernels.

Elementwise f32-register helpers (exp2/rcp-based sigmoid, sign-restored tanh, and the
gate*up batch forms) usable by any FlyDSL gemm1 fused gate+up epilog, plus
:func:`gate_up_act`, which picks between them so kernels carry no ``act`` branch.
"""

from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw


def rcp_rn(d, r):
    """``1 / d`` rounded to nearest, an IEEE division's, from ``r`` a few ulp off it (``v_rcp_f32``): two Newton
    steps, each an exact residual and one rounding."""
    for _ in range(2):
        e = fx.Float32(fmath.fma(-d, r, fx.Float32(1.0)))
        r = fx.Float32(fmath.fma(e, r, r))
    return r


def sigmoid_batch(xs, *, alpha=1.0, exact=False):
    """Emit all exponentials before their reciprocals to preserve batch scheduling.
    ``exact``: the reciprocal rounded to nearest, so the bytes are those of ``1 / (1 + exp2(..))`` with an IEEE
    division (Triton's ``tl.sigmoid``); ``v_rcp_f32`` alone may be an ulp off."""
    e = [fx.exp2(x * fx.Float32(-alpha * LOG2E), fastmath="afn") for x in xs]
    if exact:  # the last one with a normal reciprocal: 1 / inf has no Newton step
        e = [fx.minnumf(ei, fx.Float32(2.0**126)) for ei in e]
    d = [fx.Float32(1.0) + ei for ei in e]
    r = [fx.Float32(rocdl.rcp(T.f32, _raw(di))) for di in d]
    return [rcp_rn(di, ri) for di, ri in zip(d, r)] if exact else r


def sigmoid_f32(g, *, alpha=1.0):
    return sigmoid_batch([g], alpha=alpha)[0]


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


def swiglu_mul_batch(gs, us, neg_clamp_limit, *, exact=False):
    out = []
    for i in range(len(gs)):
        gate, up = clamp_gate_up(gs[i], us[i], neg_clamp_limit)
        sig = sigmoid_batch([fx.Float32(1.702) * gate], exact=exact)[0]
        out.append(gate * sig * (up + fx.Float32(1.0)))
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
