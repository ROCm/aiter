# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT launch wrapper for the supported gfx1250 BF16 RMSNorm shapes."""

from functools import cache

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import replayed_entry

from .kernels.tensor_shim import _run_compiled, current_stream_arg


@aot_factory("standard_rmsnorm")
@cache
def _rmsnorm_launcher(device, width, row_stride, threads, rows_per_block):
    from .kernels.standard_rmsnorm import build_rmsnorm

    return build_rmsnorm(device.index, width, row_stride, threads, rows_per_block)


@replayed_entry("standard_rmsnorm", tokens=("input", "out"), archs=("gfx1250",))
def standard_rmsnorm(out, input, weight, epsilon):
    """Launch on the input device and stream; constexprs belong to the factory."""
    rows, width = input.shape
    rows_per_block = 4 if width <= 512 and rows % 4 == 0 else 1
    threads = 32 if width <= 512 else 256
    if width >= 4096 and rows <= 128:
        threads = 512
    _run_compiled(
        _rmsnorm_launcher.lazy(
            input.device, width, input.stride(0), threads, rows_per_block
        ),
        input,
        weight,
        out,
        float(epsilon),
        rows,
        current_stream_arg(input.device),
    )
