# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Acceptance terms that the FlyDSL kernels declare.

``aiter.utility.acceptance`` takes ``bf16_roundings`` and ``acc_floor`` as plain
numbers. This module is where the FlyDSL kernels declare them. A tuner calls
the function for its kernel and passes the result to ``accumulation_error``.

A kernel that is not listed raises ``ValueError``. Add a measured value for it.
Do not guess one. The evidence is a gfx950 run (MI355X, 2026-12) of the shipped
rows of the BF16 and MXFP8 tuned CSVs and of a sweep of tile configs. Each value
below says what was measured.
"""

# The scaled MFMA of the MXFP8 kernels (bmm, mxpsh, 8w) and hipBLASLt both show
# an accumulation error of 1.4e-5 to 5.4e-5 of mag (largest at K = 128). That is
# 2**-16 to 2**-14.2. 2**-13 is a 2.3x margin on the largest value. FITTED to
# 1,485 shipped rows and 6 hipBLASLt shapes. K does not scale it.
MX_SCALED_MFMA_ACC_FLOOR = 2.0**-13

# Slice-K widths of the `ft` kernel that were run on gfx950. 3 never passes the
# kernel validator. The tuner generates 1 and 2 only. 4 and 8 pass the validator
# when block_k allows them, so a hand-written tuned row can select them.
_FT_MEASURED_K_WAVES = (1, 2, 4, 8)

# Policies that keep every partial in fp32 until the one output rounding.
# `sk` sums its k_waves fp32 partials in LDS (71 shipped rows, 64 swept configs).
# `rk` sums its fp32 split partials in split order (kernel docstring, 10 shipped
# rows). `bs` has 21 shipped rows. `rg` has 5.
_NO_PARTIAL_ROUNDING = ("sk", "bs", "rg", "rk")


def hgemm_bf16_roundings(params: dict) -> int:
    """Extra bf16 roundings of a FlyDSL A16W16 kernel, from its parsed name.

    ``params`` is the result of ``get_flydsl_hgemm_kernel_params``. An fp32
    output has no 16-bit rounding (``gemm_a16w16_gfx950.py``, "fp32 output is
    never rounded to 16 bits"), so the count is 0. That holds for the 12 shipped
    fp32 rows, 3 of them with k_waves above 1. Other output dtypes are not
    measured. For bf16 output and ``ft``:

    * Slice-K. Each wave rounds its fp32 partial to bf16 in LDS and the waves
      add in bf16 (``gemm_a16w16_gfx950.py``, the ``frag_C_out`` store and the
      ``c_val + peer`` loop). The partials sum to at most ``mag``, so the count
      is ``k_waves - 1``. The count comes from theory and the source. The kernel
      equals a slice-K emulation in at least 99.98% of elements at k_waves 2, 4
      and 8.
    * Split-K. Each split adds its bf16 partial with an atomic. The count is
      ``2 * split_k``. That is a worst case with a margin: the measured need is
      at most 0.28 of one rounding and ``2 * split_k`` gave max z 0.05.
    """
    policy, k_waves, split_k = params["policy"], params["k_waves"], params["split_k"]
    if params["out_dtype"] == "fp32":
        return 0
    if params["out_dtype"] != "bf16":
        raise ValueError(
            f"no measured acceptance terms for out dtype {params['out_dtype']}"
        )
    if policy in _NO_PARTIAL_ROUNDING:
        return 0
    if policy not in ("ft", "ht", "hti"):
        raise ValueError(f"no measured acceptance terms for policy {policy!r}")
    if policy == "ft":
        if k_waves not in _FT_MEASURED_K_WAVES:
            raise ValueError(f"no measured acceptance terms for ft k_waves={k_waves}")
        slice_k = k_waves - 1
    else:
        if k_waves != 1:
            raise ValueError(f"policy {policy!r} has no slice-K, got k_waves={k_waves}")
        slice_k = 0
    return slice_k + (2 * split_k if split_k > 1 else 0)
