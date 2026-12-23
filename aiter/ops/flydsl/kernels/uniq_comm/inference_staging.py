# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stage routed-only inference inputs into the private shared-expert ABI."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
    buf_copy_store as store,
    ptr_buf_tensor as view,
)


def build_inference_staging(*, hidden, experts, route_k, rank):
    """One wave per row; runtime width never specializes the compiled handle."""
    if hidden % 256 or experts <= 0 or not 1 <= route_k <= 32 or not 0 <= rank < 4:
        raise ValueError("Unsupported four-stage inference staging geometry")

    @flyc.kernel(
        name=f"uniq_inference_metadata_h{hidden}_e{experts}_k{route_k}_r{rank}",
        known_block_size=(256, 1, 1),
    )
    def kernel(x: fx.Pointer, weights: fx.Pointer, ids: fx.Pointer,
               staged_x: fx.Pointer, staged_weights: fx.Pointer, staged_ids: fx.Pointer,
               execution_tokens: fx.Int32):
        lane, wave = fx.thread_idx.x % 32, fx.thread_idx.x // 32
        row = fx.block_idx.x * 8 + wave
        if row < execution_tokens:
            gid = fx.Int32(-1)
            if lane < route_k:
                gid = fx.Int32(load(view(ids, fx.Int32), row * route_k + lane))
                mapped = (gid >= 0).select(gid + gid // experts, fx.Int32(-1))
                store(view(staged_ids, fx.Int32), row * (route_k + 1) + lane, mapped)
                weight = load(view(weights, fx.Float32), row * route_k + lane, fx.Float32)
                store(view(staged_weights, fx.Float32), row * (route_k + 1) + lane, weight, fx.Float32)
            present = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, (lane < route_k) & (gid >= 0)))
            if lane == 0:
                shared_id = (present != 0).select(rank * (experts + 1) + experts, -1)
                shared_weight = (present != 0).select(fx.Float32(1), fx.Float32(0))
                store(view(staged_ids, fx.Int32), row * (route_k + 1) + route_k, shared_id)
                store(view(staged_weights, fx.Float32), row * (route_k + 1) + route_k, shared_weight, fx.Float32)

    @flyc.jit
    def run(x: fx.Pointer, weights: fx.Pointer, ids: fx.Pointer,
            staged_x: fx.Pointer, staged_weights: fx.Pointer, staged_ids: fx.Pointer,
            execution_tokens: fx.Int32, stream: fx.Stream):
        if execution_tokens > 0:
            kernel(x, weights, ids, staged_x, staged_weights, staged_ids, execution_tokens).launch(
                grid=((execution_tokens + 7) // 8,), block=(256,), stream=stream)

    return run
