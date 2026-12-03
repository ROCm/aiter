# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two MoE GEMMs with cluster-local scheduling and no global ready flags."""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl import cluster

from .. import communication_ops_utils as comm
from ..mxfp4_preshuffle_gfx1250_tdm import (
    build_gemm_a8w4_tdm_task,
    launch_gemm_a8w4_tdm,
)
from .config import OneStageMoeConfig


@functools.lru_cache(maxsize=128)
def make_one_stage_moe(config: OneStageMoeConfig):
    """Return a cached launcher for independent clusters of four or eight TGs."""
    cluster_size = config.cluster_size
    tile_m = config.stage1.tile_m
    n_tiles1, n_tiles2 = config.n_tiles

    @flyc.jit
    def launch(
        out: fx.Pointer,
        a1: fx.Pointer,
        w1: fx.Pointer,
        w2: fx.Pointer,
        a1_scale: fx.Pointer,
        w1_scale: fx.Pointer,
        w2_scale: fx.Pointer,
        a2: fx.Pointer,
        a2_scale: fx.Pointer,
        psum: fx.Pointer,
        bias1: fx.Pointer,
        bias2: fx.Pointer,
        capacity: fx.Int32,
        swiglu_limit: fx.Float32,
        situ_beta: fx.Float32,
        situ_linear_beta: fx.Float32,
        stream: fx.Stream,
    ):
        lds_holder = [None]
        meta_holder = [None]

        def build_task(tile, *, first):
            reduction = config.hidden if first else config.intermediate
            return build_gemm_a8w4_tdm_task(
                K=reduction,
                tile_m=tile.tile_m,
                tile_n=tile.tile_n,
                tile_k=tile.tile_k,
                m_warp=tile.m_warp,
                n_warp=tile.n_warp,
                out_is_f16=int(config.out_is_f16),
                num_buffers=min(
                    tile.num_buffers, (reduction + tile.tile_k - 1) // tile.tile_k
                ),
                a_is_fp4=int(config.a_is_fp4),
                n_experts=config.experts,
                stage1_act=config.activation if first else 0,
                has_bias=config.bias1_mode if first else config.bias2_mode,
                stage1_quant_out=int(first),
                quant_wmma_rep=config.stage2.wmma_rep,
                # Physical clustering belongs to the outer kernel. The tile
                # body must never multicast: peers can have different N tails.
                cluster_n=1,
                cluster_m=1,
                next_stage_prefetch=int(config.next_stage_prefetch),
                num_waves_per_tensor_tdm=tile.waves_per_tensor,
                tdm_as_in_prologue=0,
                tdm_b_th=config.tdm_b_th,
                enable_ep_scatter=0,
                ep_arena_handle=0,
                ep_combine_input_offset=0,
                ep_slot_stride_bytes=0,
                ep_destination_stride=0,
                ep_world_size=0,
                ep_quant_bits=0,
                row_major_ascale=0,
                a_row_stride_bytes=0,
                a_scale_row_stride_bytes=0,
                lds_soa_load_interleave=int(config.lds_soa_load_interleave),
                persistent_workers=1,
                rolled_drain=int(config.rolled_drain),
                a_preshuffled=int(config.a_preshuffled),
                m_align=0,
                explicit_tile=1,
                lds_base=lds_holder,
                tile_meta=meta_holder,
                defer_c_wait=0,
                tdm_snop=1,
                device_scope_io=1,
            )

        gemm1, block, name1, _, layout1 = build_task(config.stage1, first=True)
        gemm2, block2, name2, _, layout2 = build_task(config.stage2, first=False)
        assert block == block2
        arena_bytes = max(layout1["arena"], layout2["arena"])
        kernel_name = (
            f"one_stage_moe_c{cluster_size}_p{config.persistent_clusters}"
            f"_H{config.hidden}_I{config.intermediate}_{name1}_{name2}"
        )

        @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
        def kernel(
            out: fx.Pointer,
            a1: fx.Pointer,
            w1: fx.Pointer,
            w2: fx.Pointer,
            a1_scale: fx.Pointer,
            w1_scale: fx.Pointer,
            w2_scale: fx.Pointer,
            a2: fx.Pointer,
            a2_scale: fx.Pointer,
            psum: fx.Pointer,
            bias1: fx.Pointer,
            bias2: fx.Pointer,
            capacity: fx.Int32,
            swiglu_limit: fx.Float32,
            situ_beta: fx.Float32,
            situ_linear_beta: fx.Float32,
        ):
            smem = fx.SharedAllocator(static=False)
            lds_holder[0] = smem.allocate(arena_bytes, 128)._ptr
            block_id = fx.Int32(fx.block_idx.x)
            cluster_id = block_id // cluster_size
            rank = block_id % cluster_size
            ends = fx.recast_iter(fx.Int32, psum)
            live_tiles = (ends[config.experts - 1] + tile_m - 1) // tile_m
            stride = (
                config.persistent_clusters
                if config.persistent_clusters
                else (capacity + tile_m - 1) // tile_m
            )

            # All peers choose the same M tile and expert. No ready flags,
            # work queue atomics, or host readback of routing counts is needed.
            for m_tile in range(cluster_id, live_tiles, stride):
                row = m_tile * tile_m
                lo = fx.Int32(0)
                hi = fx.Int32(config.experts)
                for _ in range_constexpr(
                    max(1, math.ceil(math.log2(max(2, config.experts))) + 1)
                ):
                    mid = (lo + hi) >> 1
                    idx = (mid < config.experts - 1).select(mid, config.experts - 1)
                    right = ends[idx] <= row
                    lo = right.select(mid + 1, lo)
                    hi = right.select(hi, mid)
                rows = ends[lo] - row
                rows = (rows < tile_m).select(rows, tile_m)
                meta_holder[0] = (lo, rows)

                for n_tile in range(rank, n_tiles1, cluster_size):
                    gemm1(
                        a2,
                        a1,
                        w1,
                        a1_scale,
                        w1_scale,
                        psum,
                        bias1,
                        a2_scale,
                        out,
                        capacity,
                        fx.Int32(2 * config.intermediate),
                        swiglu_limit,
                        situ_beta,
                        situ_linear_beta,
                        m_tile,
                        n_tile,
                    )

                # Even a TG with no N tile takes this path. Every writer wave
                # drains both engines before the TG/cluster rendezvous.
                tdm_ops.tensor_wait(0)
                rocdl.s_wait_storecnt(0)
                comm.fence_agent_release()
                cluster.cluster_barrier()
                comm.fence_agent_acquire()

                for n_tile in range(rank, n_tiles2, cluster_size):
                    gemm2(
                        out,
                        a2,
                        w2,
                        a2_scale,
                        w2_scale,
                        psum,
                        bias2,
                        a2_scale,
                        out,
                        capacity,
                        fx.Int32(config.hidden),
                        swiglu_limit,
                        situ_beta,
                        situ_linear_beta,
                        m_tile,
                        n_tile,
                    )

                if const_expr(config.persistent_clusters > 0):
                    # Keep the pool's cluster phase aligned before advancing
                    # to another M tile. The full intermediate buffer is not
                    # reused across M tiles or across concurrent invocations.
                    cluster.cluster_barrier()

        clusters = (
            config.persistent_clusters
            if config.persistent_clusters
            else (capacity + tile_m - 1) // tile_m
        )
        kernel(
            out,
            a1,
            w1,
            w2,
            a1_scale,
            w1_scale,
            w2_scale,
            a2,
            a2_scale,
            psum,
            bias1,
            bias2,
            capacity,
            swiglu_limit,
            situ_beta,
            situ_linear_beta,
            value_attrs={"rocdl.cluster_dims": f"{cluster_size},1,1"},
        ).launch(
            grid=(clusters * cluster_size, 1, 1),
            block=(block, 1, 1),
            cluster=(cluster_size, 1, 1),
            stream=stream,
        )

    launch.compile_hints.update(launch_gemm_a8w4_tdm.compile_hints)
    return launch
