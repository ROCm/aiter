# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One acceptance rule for a tuned candidate: a bound on every output element.

``accept(out, ref, scale, u_out=..., depth=...)`` returns a ``Verdict``. No tuner
calls it yet. ``python -m aiter.utility.acceptance_check`` runs it on faults.

The bound for element i is ``b_i = u_out*|ref_i| + acc*scale_i``. It is an
absolute error in the unit of the output. The candidate passes when
``|out_i - ref_i| <= b_i`` for every element. One element outside the bound
rejects the candidate. A fraction of elements is never tolerated.

* ``ref`` is the reference in fp32 or fp64 before its last rounding. Do not round
  it to the output dtype first. ``accept`` raises ``ValueError`` for any other
  dtype, because a rounded reference cannot get its lost bits back. An fp32
  reference has its own error, so use fp64 for the reference when you can.
* ``scale`` is the sum of the absolute terms of ``ref``. For a GEMM it is
  ``|A| @ |B|.T``. A number or a tensor that broadcasts to ``out`` is valid.
  The tensor-wide maximum of ``|A| @ |B|.T`` is enough when the row magnitudes
  of the inputs differ by less than 1e3: all six faults of
  ``acceptance_check`` are rejected up to K = 28672. Pass the per-element
  tensor when they differ more. At a spread of 1e5 a zeroed row of the
  smallest rows passes with the maximum.
* ``u_out`` is ``2**-8`` for bf16 and ``2**-24`` for fp32 (``U_OUT``). fp16,
  fp8 and fp4 outputs have no entry. ``u_out_for`` raises for them.
* ``acc = sqrt(depth)*2**-24 + bf16_roundings*2**-8 + acc_floor``.

Where each term comes from. The status is theory (derived), fitted (a constant
measured on gfx950 rows, plus a margin) or tolerated (a property of one kernel
family that the code declares).

* ``u_out*|ref|``: theory. A correct rounding is at most half an ulp.
* ``sqrt(depth)*2**-24*scale``: theory. The rounding errors of an fp32
  accumulator are independent, so their sum grows with ``sqrt(depth)``. The
  worst case is ``depth*2**-24``. It is too loose: at K = 28672 it lets a 2%
  scale error and a 10% element error pass. At K = 43008 it lets a dropped K
  slice pass.
* ``bf16_roundings*2**-8*scale``: tolerated. Zero for every kernel that keeps
  fp32 partials. A kernel that rounds partial sums to bf16 declares its count
  (see ``aiter.ops.flydsl.acceptance_terms``). The count lets a bf16
  accumulator over K pass. That is the limit of the exception. The exception
  drops to 0 when the kernel keeps fp32 partials.
* ``acc_floor*scale``: fitted. It is the error of a multiply-accumulate unit
  that is worse than fp32. Only the MX scaled MFMA has one.

A tuner that needs one number maps the verdict with ``Verdict.err_ratio``: 0.0
for a pass and 1.0 for a reject. Any ``--errRatio`` below 1.0 then rejects. The
fraction of elements outside the bound is not a result of this rule.
``checkAllclose`` is not used here: it takes a scalar ``atol``, and its return
value is a fraction of elements, so one wrong element passes ``--errRatio 0.05``.

An unmeasured kernel raises ``UnmeasuredAcceptanceTerms``. Do not catch it and
skip the candidate without a record.
"""

import math
from typing import NamedTuple

import torch

U_OUT = {torch.float32: 2.0**-24, torch.bfloat16: 2.0**-8}
_REF_DTYPES = (torch.float32, torch.float64)
_FP32_ULP = 2.0**-24
_BF16_ULP = 2.0**-8


class UnmeasuredAcceptanceTerms(Exception):
    """A kernel or dtype has no declared acceptance terms. Declare them, do not guess."""

    def __init__(self, kernel: str, missing: str):
        super().__init__(f"no acceptance terms for {kernel}: {missing}")
        self.kernel = kernel
        self.missing = missing


class Verdict(NamedTuple):
    passed: bool
    max_z: float
    reason: str  # "ok", "nonfinite" or "bound"
    worst_index: (
        tuple | None
    )  # index of the largest z, or of the first non-finite element
    n_over: int  # elements outside the bound, or non-finite elements
    terms: dict  # the numbers the bound used

    @property
    def err_ratio(self) -> float:
        return 0.0 if self.passed else 1.0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "max_z": self.max_z if math.isfinite(self.max_z) else None,
            "worst_index": list(self.worst_index) if self.worst_index else None,
            "n_over": self.n_over,
            "terms": self.terms,
        }


def u_out_for(dtype) -> float:
    if dtype not in U_OUT:
        raise UnmeasuredAcceptanceTerms(str(dtype), "no u_out for this output dtype")
    return U_OUT[dtype]


def _unravel(flat: int, shape) -> tuple:
    idx = []
    for size in reversed(shape):
        idx.append(flat % size)
        flat //= size
    return tuple(reversed(idx))


def accept(
    out,
    ref,
    scale,
    *,
    u_out: float,
    depth: int,
    bf16_roundings: int = 0,
    acc_floor: float = 0.0,
) -> Verdict:
    """Accept or reject ``out``. NaN and inf are a verdict, not an error."""
    if depth < 0 or bf16_roundings < 0 or acc_floor < 0:
        raise ValueError(
            f"negative term: depth={depth}, bf16_roundings={bf16_roundings}, "
            f"acc_floor={acc_floor}"
        )
    if out.shape != ref.shape:
        raise ValueError(f"shape mismatch: {tuple(out.shape)}, {tuple(ref.shape)}")
    if ref.numel() == 0:
        raise ValueError("empty tensors have no verdict")
    if ref.dtype not in _REF_DTYPES:
        raise ValueError(
            f"ref must be float32 or float64, got {ref.dtype}. Pass the reference "
            "from before its rounding to the output dtype: a rounded reference "
            "makes a correct kernel fail by up to one output ulp."
        )
    out, ref = out.float(), ref.float()
    scale = torch.as_tensor(scale, dtype=torch.float32, device=out.device)
    if bool((scale < 0).any()):
        raise ValueError("scale must not be negative")
    acc = math.sqrt(depth) * _FP32_ULP + bf16_roundings * _BF16_ULP + acc_floor
    terms = {
        "u_out": u_out,
        "depth": depth,
        "bf16_roundings": bf16_roundings,
        "acc_floor": acc_floor,
        "acc": acc,
        "scale_max": scale.max().item(),
    }
    finite = torch.isfinite(out) & torch.isfinite(ref) & torch.isfinite(scale)
    finite = finite.broadcast_to(out.shape)
    if not bool(finite.all()):
        first = int((~finite).flatten().nonzero()[0])
        return Verdict(
            False,
            float("inf"),
            "nonfinite",
            _unravel(first, out.shape),
            int((~finite).sum()),
            terms,
        )
    bound = u_out * ref.abs() + acc * scale
    err = (out - ref).abs()
    z = err / bound.clamp_min(torch.finfo(torch.float32).tiny)
    worst = int(z.argmax())
    n_over = int((err > bound).sum())
    terms["bound_at_worst"] = bound.flatten()[worst].item()
    return Verdict(
        n_over == 0,
        z.flatten()[worst].item(),
        "ok" if n_over == 0 else "bound",
        _unravel(worst, out.shape),
        n_over,
        terms,
    )
