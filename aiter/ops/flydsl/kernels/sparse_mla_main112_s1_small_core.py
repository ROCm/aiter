# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete unsplit primary API launcher with the natural main GPU structure."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx

from .sparse_mla_n02_small_api import build_primary_api
from .sparse_mla_primary_args import pack_primary


@cache
def build_sparse_mla_main112_s1(device, width=512, heads=64, has_sink=True):
    if (width, heads) != (512, 64):
        raise ValueError("The unsplit primary API supports H64/D512")
    primary = build_primary_api(device, False, has_sink)

    @flyc.jit
    def launch(
        query: fx.Pointer,
        prefix: fx.Pointer,
        extend: fx.Pointer,
        sink: fx.Pointer,
        output: fx.Pointer,
        prefix_ptr: fx.Pointer,
        prefix_ids: fx.Pointer,
        extend_ptr: fx.Pointer,
        extend_ids: fx.Pointer,
        tokens: fx.Int32,
        runtime_heads: fx.Int32,
        runtime_width: fx.Int32,
        prefix_rows: fx.Int32,
        extend_rows: fx.Int32,
        qo_n: fx.Int32,
        qo_h: fx.Int32,
        kv_stride: fx.Int32,
        scale: fx.Float32,
        stream: fx.Stream,
    ):
        arguments = pack_primary(
            (
                query,
                prefix,
                extend,
                sink,
                output,
                prefix_ptr,
                prefix_ids,
                extend_ptr,
                extend_ids,
            ),
            (
                tokens,
                runtime_heads,
                runtime_width,
                prefix_rows,
                extend_rows,
                qo_n,
                qo_h,
                kv_stride,
                scale,
            ),
        )
        primary(
            arguments,
            value_attrs={
                "llvm.passthrough": [["amdgpu-expert-scheduling-mode", "true"]]
            },
        ).launch(grid=(tokens, 1, 1), block=(128, 1, 1), stream=stream)

    return launch
