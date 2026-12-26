# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU checks of the tuner's shape classes (aiter/ops/triton/utils/_triton/tuning)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).parents[3] / "aiter/ops/triton/utils/_triton/tuning")
)

import kernels
import space


@pytest.mark.parametrize(
    "kernel_name, bound",
    [
        # The same HBM bytes: an fp4 dot has 4x the peak of a bf16 dot.
        ("gemm_a16wfp4", "memory"),
        ("gemm_a16w4", "compute"),
        ("gemm_afp4wfp4_pre_quant_atomic", "memory"),
        ("gemm_afp4wfp4", "near compute"),
        ("gemm_a16w16", "compute"),
    ],
)
def test_bound_class_uses_dot_width(kernel_name, bound):
    shape = {"M": 1024, "N": 1024, "K": 8192}
    assert space.bound_class(kernels.KERNELS[kernel_name], shape, "gfx950") == bound


def test_every_kernel_has_a_class():
    shape = {"B": 1, "M": 1024, "N": 1024, "K": 8192}
    unclassified = [
        name
        for name, spec in kernels.KERNELS.items()
        if space.bound_class(spec, shape, "gfx950") is None
    ]
    assert unclassified == ["gemm_a16w32"]
