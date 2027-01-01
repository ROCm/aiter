# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete unsplit primary API launcher with the natural main GPU structure."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx

from .sparse_mla_main112_s1_pipeline import build_primary_api
from .sparse_mla_primary_args import pack_primary


@cache
def _build_sparse_mla_main112_s1(
    device,
    width,
    heads,
    has_sink,
    tail_fastpath,
    pair_preload=False,
    ring_slots=2,
    gather_ahead2=False,
    qk_n16_major=False,
    pv_next_preload=False,
    lagged_pipeline=False,
):
    if (width, heads) != (512, 64):
        raise ValueError("The unsplit primary API supports H64/D512")
    primary = build_primary_api(
        device,
        False,
        has_sink,
        s1_tail_fastpath=tail_fastpath,
        s1_qk_pair_preload=pair_preload,
        s1_ring_slots=ring_slots,
        s1_gather_ahead2=gather_ahead2,
        s1_qk_n16_major=qk_n16_major,
        s1_pv_next_preload=pv_next_preload,
        s1_lagged_pipeline=lagged_pipeline,
    )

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
        primary(arguments).launch(grid=(tokens, 1, 1), block=(128, 1, 1), stream=stream)

    return launch


@cache
def build_sparse_mla_main112_s1(device, width=512, heads=64, has_sink=True):
    launch = _build_sparse_mla_main112_s1(
        device, width, heads, has_sink, True, True, 4, True, True, True, True
    )
    # Match the native dependency mode using the backend's hazard-aware pass.
    # LLVM owns software waits for the relaxed VA_VDST/VM_VSRC dependencies.
    # This hint is part of the normal factory and the JIT cache identity;
    # independent raw and split launchers keep their existing configuration.
    return flyc.compile[
        {
            "llvm_options": {
                "amdgpu-expert-scheduling-mode": True,
                "vectorize-slp": False,
            }
        }
    ](launch)
