# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One acceptance rule for a tuned candidate: a bound on every output element.

A tuner calls ``accept(out, ref, mag, u_out=..., acc=...)`` and gets back
``(passed, max_z, reason)``. No tuner calls it yet.

The bound for element i is ``b_i = u_out*|ref_i| + acc*mag_i + 2**-24*max|ref|``.
The unit of ``b_i`` is the unit of the output element. It is an absolute error,
not a fraction of the tensor. The error is ``e_i = out_i - ref_i`` and
``z_i = |e_i| / b_i``.

The terms of the bound:

* ``ref`` is the reference in fp32 before its last rounding. It must not be
  rounded to the output dtype first. A reference that is already rounded needs
  ``2*u_out``. A reference that sums in fp32 has its own error, so give it
  ``2*acc``. A reference that sums in fp64 needs no extra term.
* ``mag`` is the same reference run on the absolute values of its inputs. For a
  GEMM it is ``|A| @ |B|.T``. For stage 2 of fused MoE it is ``sum(|w|*|y|)``.
* ``u_out`` is the largest relative half ulp of the output dtype. ``U_OUT``
  holds it for fp32, fp16 and bf16. It is ``2**-(mantissa bits + 1)``. It holds
  in the normal range. An fp16 output with ``|ref|`` below 6.1e-5 is subnormal,
  and its error can exceed ``u_out*|ref|``. fp8 and fp4 outputs are not judged
  by this helper. ``u_out_for`` raises for them.
* ``acc`` is the accumulation error of the recipe. The caller passes it as a
  relative number. ``accumulation_error`` builds it from three plain values:
  the accumulation depth, ``bf16_roundings`` and ``acc_floor``.
* The last term is a floor. It keeps the bound above zero for a zero ref.

The helper does not know any kernel. The kernel, or the code that picks the
kernel, declares ``bf16_roundings`` and ``acc_floor`` and the tuner passes them
in. A declaration names the evidence for its value. Fail loudly on a kernel
that has no measured value. Do not pass a guess. The FlyDSL A16W16 declaration
is ``aiter.ops.flydsl.acceptance_terms.hgemm_bf16_roundings``. It raises
``ValueError`` for a kernel that nobody measured.

Where each term comes from. The status is theory (derived, no fit), fitted
(a constant measured on gfx950 rows, plus a margin), chosen (a value picked
between a measured value and a fault size) or margin (a safety factor that no
data sets). Measurements: one gfx950 (MI355X) run of the shipped BF16 and MXFP8
tuned rows, 2026-12. The same rows set the fitted and chosen constants, so
"0 rejected" on them does not test those constants.

* ``u_out*|ref|``: theory. A correct rounding is at most half an ulp. Correct
  kernels reach z = 0.99, and none goes above 1.
* ``depth * 2**-24 * mag``: theory. It is the worst-case error of an fp32
  accumulator. It is needed: without it 231 of 617 sampled rows fail. It is loose
  at large K (the real fp32 error at K = 7168 is 2500 times smaller).
* ``bf16_roundings * 2**-8 * mag``: theory for the count, taken from the kernel
  source. Each rounding of a partial sum to bf16 costs at most ``2**-8`` of the
  partial. The absolute partials sum to at most ``mag``, so rounding all of
  them costs one rounding. The last bf16 add is the output rounding, and the
  ``u_out`` term holds it. The other ``k_waves - 2`` adds cost one rounding
  each. That gives ``k_waves - 1`` for slice-K. The need on gfx950 is 0.07 to
  0.28 of one rounding, so the count is 14 to 25 times the need. For split-K the
  count is ``2 * split_k`` and stage 2 uses ``2 * topk``. Those two are margin:
  the measured need for split-K is at most 0.24 of one rounding, and stage 2
  passes with one rounding in total.
* ``acc_floor * mag``: fitted. It is the error of a multiply-accumulate unit
  that is worse than fp32. The MXFP8 floor is ``2**-13``. The measured error is
  ``2**-16`` to ``2**-14.2``, so the margin is 2.3 times.
* ``2**-24 * max|ref|``: margin. It guards a zero ``mag``. No sampled row
  depends on it.

A candidate is accepted when all three checks hold:

1. Every element of ``out``, ``ref`` and ``mag`` is finite. NaN and inf reject at once.
2. ``max z <= 1``. No element may exceed its bound.
3. ``|sum(e*ref) / sum(ref*ref)| <= slope_cap``. This finds a scale error that
   stays inside every per-element bound. The check is theory: a scale error ``c``
   gives a slope of ``c``, and noise gives a slope near 0. The default cap is
   ``1e-3``. That value is chosen. On gfx950 shipped rows with 748 or more
   outputs the largest slope of a correct kernel is 5.3e-4 (A16W16) and 1.7e-4
   (MX), so the cap is 1.9 times the largest. A 0.5% scale error gives 5.6e-3.
   A tiny output has a noisy slope. The spread
   of the slope is ``u_out/sqrt(numel)``, which is theory. The default cap is
   never below ``7`` times that spread. The factor 7 is margin: measured spreads
   are 0.75 to 1.46 times the theory value and the worst of 900 draws is 6.2.
   At 32 elements and bf16 the cap is ``4.8e-3``. From about 750 elements on, the
   cap is ``1e-3``.

The RMS of z is reported by ``bound_stats`` and is not a check. A cap on it
would need data for each recipe, and none exists yet. A NaN slope never passes.

How a caller passes depth and magnitude, for a GEMM with an fp32 accumulator,
bf16 output, and split-K partials rounded to bf16 in ``n`` steps::

    ref = a.float() @ b.float().T
    mag = a.float().abs() @ b.float().abs().T
    acc = accumulation_error(k, bf16_roundings=n)
    passed, max_z, reason = accept(out, ref, mag, u_out=U_OUT[torch.bfloat16], acc=acc)

For stage 2 with a bf16 atomic add over ``topk`` routes, pass
``bf16_roundings=2 * topk``.

This helper does not judge fp8 or fp4 outputs. Quantized stage 1 outputs need
their own check (half a step of the block scale).
"""

import math
from typing import NamedTuple

import torch

FLOOR = 2.0**-24
SLOPE_CAP = 1e-3
SLOPE_NOISE = 7.0
_ACC_FP32_ULP = 2.0**-24
_ACC_BF16_ULP = 2.0**-8

# 2**-(mantissa bits + 1) for each output dtype. The normal range only (see the module docstring).
_U_OUT_BY_NAME = {
    "float32": 2.0**-24,
    "float16": 2.0**-11,
    "bfloat16": 2.0**-8,
}
U_OUT = {getattr(torch, n): u for n, u in _U_OUT_BY_NAME.items() if hasattr(torch, n)}


class Verdict(NamedTuple):
    passed: bool
    max_z: float
    reason: str  # "ok", "nonfinite", "bound" or "slope"


class BoundStats(NamedTuple):
    max_z: float
    rms_z: float
    slope: float


def u_out_for(dtype) -> float:
    if dtype not in U_OUT:
        raise ValueError(f"no u_out for dtype {dtype}; pass u_out as a number")
    return U_OUT[dtype]


def accumulation_error(
    depth: int, bf16_roundings: int = 0, acc_floor: float = 0.0
) -> float:
    """Relative accumulation error of a recipe.

    ``depth * 2**-24`` is the fp32 accumulator. ``bf16_roundings`` counts the
    extra roundings of a partial or a sum to bf16, each ``2**-8``. ``acc_floor``
    is a fitted relative error of the multiply-accumulate unit. The kernel
    declares the last two. Negative values raise ``ValueError``.
    """
    if depth < 0 or bf16_roundings < 0 or acc_floor < 0:
        raise ValueError(
            f"negative term: depth={depth}, bf16_roundings={bf16_roundings}, "
            f"acc_floor={acc_floor}"
        )
    return depth * _ACC_FP32_ULP + bf16_roundings * _ACC_BF16_ULP + acc_floor


def element_bound(ref, mag, u_out: float, acc: float):
    ref = ref.float()
    return u_out * ref.abs() + acc * mag.float() + FLOOR * ref.abs().amax()


def bound_stats(out, ref, mag, u_out: float, acc: float) -> BoundStats:
    """max z, RMS of z and the slope of the error on the reference.

    Call ``accept`` first for a verdict: this function does not look for NaN.
    """
    if not (out.shape == ref.shape == mag.shape):
        raise ValueError(f"shape mismatch: {out.shape}, {ref.shape}, {mag.shape}")
    if ref.numel() == 0:
        raise ValueError("empty tensors have no verdict")
    if bool((mag < 0).any()):
        raise ValueError("mag must not be negative")
    ref = ref.float()
    err = out.float() - ref
    bound = element_bound(ref, mag, u_out, acc).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    z = err.abs() / bound
    # fp64 products: an fp32 product underflows below 1e-19 and overflows above 1e19.
    ref_d = ref.double()
    energy = (ref_d * ref_d).sum().item()
    slope = (err.double() * ref_d).sum().item() / energy if energy else 0.0
    return BoundStats(z.amax().item(), z.square().mean().sqrt().item(), slope)


def default_slope_cap(u_out: float, numel: int) -> float:
    return max(SLOPE_CAP, SLOPE_NOISE * u_out / math.sqrt(max(numel, 1)))


def accept(
    out, ref, mag, *, u_out: float, acc: float, slope_cap: float | None = None
) -> Verdict:
    """Accept or reject ``out`` against the bound. NaN and inf are a verdict, not an error."""
    out, ref, mag = out.float(), ref.float(), mag.float()
    if not all(torch.isfinite(t).all() for t in (out, ref, mag)):
        return Verdict(False, float("inf"), "nonfinite")
    stats = bound_stats(out, ref, mag, u_out, acc)
    if not stats.max_z <= 1.0:
        return Verdict(False, stats.max_z, "bound")
    if slope_cap is None:
        slope_cap = default_slope_cap(u_out, ref.numel())
    if not abs(stats.slope) <= slope_cap:
        return Verdict(False, stats.max_z, "slope")
    return Verdict(True, stats.max_z, "ok")
