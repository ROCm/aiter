# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Acceptance terms that the FlyDSL kernels declare.

``aiter.utility.acceptance`` takes ``bf16_roundings`` and ``acc_floor`` as plain
numbers. Every kernel uses 0 for both, except the tolerated kernel properties
below. A tolerated property is a fact about one kernel family. It is not a
fitted allowance. Each exception drops to 0 when the kernel keeps fp32 partials.

* Slice-K (``ft``, bf16 output, ``k_waves > 1``). Each wave rounds its fp32
  partial to bf16 in LDS and the waves add in bf16 (``gemm_a16w16_gfx950.py``,
  the ``frag_C_out`` store and the ``c_val + peer`` loop). The partials sum to
  at most ``scale``, so rounding all of them costs one rounding. The last add
  is the output rounding, which the ``u_out`` term holds. The other
  ``k_waves - 2`` adds cost one rounding each. The count is ``k_waves - 1``.
* Split-K (``ft``, ``ht``, ``hti``, bf16 output, ``split_k > 1``). Each split
  adds its bf16 partial to the output with a packed atomic. The count is
  ``split_k - 1`` by the same argument.
* MX scaled MFMA. The accumulation error does not grow with K and has no bf16
  intermediate. ``MX_SCALED_MFMA_ACC_FLOOR`` is fitted (see its comment).

The limit of an exception. The count is a bf16 rounding of ``scale`` per unit.
A fault of that size passes. For a count of 1 on gfx950, a bf16 accumulator
over K, a 2% scale error and one element x1.1 pass. A dropped K slice also
passes at K above 28672. A larger count lets more through. Keep fp32 partials
to get count 0. ``python -m aiter.utility.acceptance_check flydsl NAME M N K``
lists what a given kernel lets through.

A kernel that nobody measured raises ``UnmeasuredAcceptanceTerms``. The caller
must record that candidate as "no acceptance terms". It must not skip it
silently. ``test_acceptance.py`` fails when a FlyDSL policy is in neither
``COUNT_ZERO_POLICIES`` nor ``ROUNDING_POLICIES``.

Importing this file runs ``aiter/ops/flydsl/__init__.py``, which needs the
``flydsl`` wheel.

The evidence is one gfx950 (MI355X) run of the shipped BF16 and MXFP8 tuned
rows and a sweep of tile configs, 2026-12.
"""

from aiter.utility.acceptance import UnmeasuredAcceptanceTerms

# The scaled MFMA of the MXFP8 kernels (bmm, mxpsh, 8w) and hipBLASLt both show
# an accumulation error of 1.4e-5 to 5.4e-5 of scale (largest at K = 128). That
# is 2**-16 to 2**-14.2. 2**-13 is a 2.3x margin on the largest value. FITTED to
# 1,485 shipped rows and 6 hipBLASLt shapes. K does not scale it.
MX_SCALED_MFMA_ACC_FLOOR = 2.0**-13

# Policies that keep every partial in fp32 until the one output rounding.
# `sk` sums its k_waves fp32 partials in LDS. `rk` sums its fp32 split partials
# in split order. `bs` and `rg` have no split. The `tdm` family runs on gfx1250
# only, where split-K reduces fp32 partials. Count 0.
COUNT_ZERO_POLICIES = ("sk", "bs", "rg", "rk", "tdm", "tdmi", "tdma", "tdmia")

# Policies that round partial sums to bf16: the tolerated exceptions.
ROUNDING_POLICIES = ("ft", "ht", "hti")

# Slice-K widths of the `ft` kernel that were run on gfx950. 3 never passes the
# kernel validator. The tuner generates 1 and 2 only. 4 and 8 pass the validator
# when block_k allows them, so a hand-written tuned row can select them.
_FT_MEASURED_K_WAVES = (1, 2, 4, 8)

_MEASURED_GFX = "gfx950"


def mx_acc_floor(
    scale_block: str, out_dtype: str, target_gfx: str, a_dtype: str = "mxfp8"
) -> float:
    """``acc_floor`` of a FlyDSL MX GEMM, for the one case that was measured.

    The measured rows are mxfp8 with 1x32 scales and bf16 output on gfx950.
    Any other case raises. Do not reuse the constant for mxfp4 or for a kernel
    that is not FlyDSL.
    """
    measured = ("mxfp8", "1x32", "bf16", _MEASURED_GFX)
    got = (a_dtype, scale_block, out_dtype, target_gfx)
    if got != measured:
        raise UnmeasuredAcceptanceTerms(
            "flydsl mx gemm", f"measured {measured}, got {got}"
        )
    return MX_SCALED_MFMA_ACC_FLOOR


def hgemm_bf16_roundings(params: dict) -> int:
    """``bf16_roundings`` of a FlyDSL A16W16 kernel, from its parsed name.

    ``params`` is the result of ``get_flydsl_hgemm_kernel_params``. Only gfx950
    kernels with bf16 input were measured. Any other GPU raises, because
    ``gemm_a16w16_gfx1250.py`` is another kernel file. An fp32 output has no
    16-bit rounding (``gemm_a16w16_gfx950.py``, "fp32 output is never rounded
    to 16 bits"), so the count is 0.
    """
    name = f"flydsl hgemm policy {params['policy']!r}"
    if params["target_gfx"] != _MEASURED_GFX:
        raise UnmeasuredAcceptanceTerms(
            name, f"measured {_MEASURED_GFX}, got {params['target_gfx']}"
        )
    if params["dtype"] != "bf16":
        raise UnmeasuredAcceptanceTerms(name, f"input dtype {params['dtype']}")
    policy, k_waves, split_k = params["policy"], params["k_waves"], params["split_k"]
    if params["out_dtype"] == "fp32":
        return 0
    if params["out_dtype"] != "bf16":
        raise UnmeasuredAcceptanceTerms(name, f"output dtype {params['out_dtype']}")
    if policy in COUNT_ZERO_POLICIES:
        return 0
    if policy not in ROUNDING_POLICIES:
        raise UnmeasuredAcceptanceTerms(name, "policy is in no table")
    if policy == "ft":
        if k_waves not in _FT_MEASURED_K_WAVES:
            raise UnmeasuredAcceptanceTerms(name, f"k_waves={k_waves}")
        slice_k = k_waves - 1
    else:
        if k_waves != 1:
            raise UnmeasuredAcceptanceTerms(name, f"slice-K k_waves={k_waves}")
        slice_k = 0
    return slice_k + (split_k - 1)
