# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave-per-token FP32 reduction with direct SYS-scoped BF16 P2P stores."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load, buf_copy_store as store, ptr_buf_tensor as view,
)


def build_wave_reduce_scatter(*, rank, world, tokens, hidden, route_k,
                             partial_offset, source_rows, tile_m=4, workers=1024,
                             h_unroll=4, interleave_origins=False):
    """Keep independent waves and remote stores in flight across token tasks.

    Each wave owns one token. The live-slot walk retains original route order,
    including GEMM2's BF16 rounding before the FP32 sum. Direct buffer stores
    use SYS/NT and retire before the caller's existing scatter-ready kernel.
    No LDS staging, intra-WG barrier, or Tensor dependency counter is needed.
    """
    if (tile_m not in (1, 2, 4, 8) or tokens % tile_m or not 0 < route_k <= 32
            or h_unroll not in (1, 4) or hidden % (256 * h_unroll)):
        raise ValueError("wave reduce requires aligned M rows, H256/H1024 and topk <= 32")
    if source_rows <= 0 or source_rows * hidden * 2 > 0xFFFFFFFF:
        raise ValueError("wave reduction requires a positive BF16 source extent below 4 GiB")
    tasks = world * tokens // tile_m
    grid = workers or tasks
    if not 0 < grid <= tasks or grid % world:
        raise ValueError("wave workers must be a positive world-multiple within the task count")
    threads = tile_m * 32
    name = f"uniq_wave_reduce_scatter_m{tile_m}w{grid}u{h_unroll}i{int(interleave_origins)}"

    @flyc.kernel(name=name, known_block_size=(threads, 1, 1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer):
        wave, lane = fx.thread_idx.x // 32, fx.thread_idx.x % 32
        route_map = view(routes)
        source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1,
                      num_records_bytes=source_rows * hidden * 2)
        window = cco.Window(arena)
        for task in range(fx.block_idx.x, tasks, grid):
            if const_expr(interleave_origins):
                first_row = (task % world) * tokens + (task // world) * tile_m
            else:
                first_row = task * tile_m
            row = first_row + wave
            mapped_lane = fx.Int32(-1)
            if lane < route_k:
                mapped_lane = fx.Int32(load(route_map, row * route_k + lane))
            # FlyDSL 0.5 has no higher-level wave ballot. ROCDL's public ballot
            # provides the same wave-uniform live mask as the validated sparse
            # TDM path; cttz consumes it in increasing original slot order.
            live_mask = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0))
            live_count = fx.Int32(fx.ctpop(live_mask))
            dst = fx.Int64(window.lsa_ptr(row // tokens, partial_offset))
            dst = dst + fx.Int64(rank * tokens + row % tokens) * hidden * 2
            partial = view(dst, fx.BFloat16, unit_elems=8, unit_stride=1)
            for segment in range(hidden // (256 * h_unroll)):
                for part in range_constexpr(h_unroll):
                    col = (segment * h_unroll + part) * 256 + lane * 8
                    initial = fx.Vector.filled(8, 0.0, fx.Float32)
                    for _, state in range(fx.Int32(0), live_count, fx.Int32(1),
                                          init=[live_mask, initial]):
                        rest, accumulator = state
                        slot = fx.Int32(fx.cttz(rest))
                        mapped = fx.gpu.shuffle_idx(mapped_lane, slot, 32)
                        values = load(source, fx.Int64(mapped) * hidden + col,
                                      fx.BFloat16, 8)
                        reduced = yield [rest & (rest - fx.Int32(1)),
                                         accumulator + values.to(fx.Float32)]
                    # CDNA5 ISA sections 4.1.1 and 9.1: CPOL=25 is SYS/NT;
                    # STOREcnt decrements only after acknowledgement at SYS.
                    store(partial, col, reduced[1].to(fx.BFloat16), fx.BFloat16,
                          8, cache_modifier=(3 << 3) | 1)
        # FlyDSL exposes the gfx1250 buffer-store completion fence via ROCDL.
        # This is the same narrow fence as communication_ops_utils.waitcnt_stores.
        fx.rocdl.s_wait_storecnt(0)

    @flyc.jit
    def run(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, stream: fx.Stream):
        kernel(grouped, routes, arena, counters).launch(
            grid=(grid,), block=(threads,), stream=stream)

    return run
