# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Group-quant epilogues of the fused all-reduce + RMSNorm.

A group quant writes the normed output as ``quant_dtype`` values with one scale
per ``group_size`` consecutive values of a row: row-major scales of shape
``(tokens, hidden // group_size)`` and dtype ``scale_dtype``. Each is named by a
trace-safe key. The public API reduces its ``(quant_type, quant_dtype)`` pair to
the key (``communication_op._canonical_fused_ar_rms_quant_type``); the
torch.compile op, its fake and the communicator's routes look the spec up by it.

A new group quant is one entry here, one in the public API's
``_FUSED_AR_RMS_QUANTS``, and the kernels the communicator routes it to.
"""

from typing import NamedTuple

import torch

from aiter.utility.dtypes import fp8, fp8_e8m0


class ArRmsGroupQuant(NamedTuple):
    group_size: int
    quant_dtype: torch.dtype
    scale_dtype: torch.dtype


AR_RMS_GROUP_QUANTS = {
    # OCP MXFP8: E4M3 values, one E8M0 scale per 32 (per_1x32_mx_quant_hip's).
    "mxfp8": ArRmsGroupQuant(32, fp8, fp8_e8m0),
}


def group_quant_scale_shape(quant: ArRmsGroupQuant, shape) -> tuple:
    """The scales of an output of ``shape``: one per group of the last dim."""
    return tuple(shape[:-1]) + (shape[-1] // quant.group_size,)


def check_group_quant_input(name: str, quant: ArRmsGroupQuant, x: torch.Tensor):
    if x.dim() != 2 or x.shape[-1] % quant.group_size:
        raise ValueError(
            f"{name} takes a 2-D input with hidden divisible by {quant.group_size}"
        )
