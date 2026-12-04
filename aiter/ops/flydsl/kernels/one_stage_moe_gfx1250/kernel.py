# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two MoE GEMMs with independent tasks and single-writer completion bytes."""

import functools
import hashlib
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl, tdm_ops

from ..gemm_common_gfx1250 import workgroup_barrier
from ..mxfp4_preshuffle_gfx1250_tdm import (
    build_gemm_a8w4_tdm_task,
    launch_gemm_a8w4_tdm,
)
from ..tensor_shim import buf_base_i64
from .config import OneStageMoeConfig


@functools.lru_cache(maxsize=128)
def make_one_stage_moe(config: OneStageMoeConfig, ep=None):
    """Return a cached launcher for a persistent pool of independent TGs."""
    # FlyDSL 0.4.1 fingerprints scalar/tuple closures, not dataclass instances.
    # Include every specialization field, especially rank and arena pointers:
    # reusing another process's embedded transport address is a memory fault.
    specialization = hashlib.sha256(repr((config, ep)).encode()).hexdigest()[:16]
    tile_m = config.stage1.tile_m
    n_tiles1, n_tiles2 = config.n_tiles
    shared_mainloop = (
        ep is None
        and config.stage1 == config.stage2
        # Full-reduction scale loads currently require a static K per body.
        and not config.tdm_as_in_prologue
        and not config.row_major_ascale
        and config.hidden % config.stage1.tile_k == 0
        and config.intermediate % config.stage1.tile_k == 0
        and min(config.hidden, config.intermediate) // config.stage1.tile_k
        >= config.stage1.num_buffers
    )

    def completion_ptr(workspace, m_tile, n_tile):
        # Each producer owns one byte; no read/modify/write is needed.
        offset = fx.Int64(m_tile) * config.completion_stride_bytes + fx.Int64(n_tile)
        pointer_type = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)
        return fx.inttoptr(pointer_type, buf_base_i64(workspace) + offset)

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
        workspace: fx.Pointer,
        workers: fx.Int32,
        capacity: fx.Int32,
        swiglu_limit: fx.Float32,
        situ_beta: fx.Float32,
        situ_linear_beta: fx.Float32,
        ep_rowmap: fx.Pointer,
        ep_flags: fx.Pointer,
        combine_input: fx.Pointer,
        combined: fx.Pointer,
        phase_ptr: fx.Pointer,
        shared_a: fx.Pointer,
        shared_w1: fx.Pointer,
        shared_w2: fx.Pointer,
        shared_sa: fx.Pointer,
        shared_sb1: fx.Pointer,
        shared_sb2: fx.Pointer,
        shared_a2: fx.Pointer,
        shared_sa2: fx.Pointer,
        shared_out: fx.Pointer,
        stream: fx.Stream,
    ):
        lds_holder = [None]
        meta_holder = [None]
        stage_holder = [None]
        before_issue_holder = [None]

        def set_before_issue(callback):
            before_issue_holder[0] = callback

        def set_tile_meta(expert, rows):
            # Bind tracing-time SSA values without carrying a Python list in loops.
            meta_holder[0] = (expert, rows)

        def set_stage_meta(first, reduction):
            stage_holder[0] = (first, reduction, config.bias2_mode)

        def build_task(tile, *, first, shared=False):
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
                # Tasks have independent coordinates and need no multicast.
                cluster_n=1,
                cluster_m=1,
                next_stage_prefetch=int(config.next_stage_prefetch),
                num_waves_per_tensor_tdm=tile.waves_per_tensor,
                tdm_as_in_prologue=int(config.tdm_as_in_prologue),
                tdm_b_th=config.tdm_b_th,
                enable_ep_scatter=int(ep is not None and not first),
                ep_arena_handle=ep.arena_handle if ep else 0,
                ep_combine_input_offset=ep.combine_input_offset if ep else 0,
                ep_slot_stride_bytes=ep.slot_stride_bytes if ep else 0,
                ep_destination_stride=ep.destination_stride if ep else 0,
                ep_world_size=ep.world_size if ep else 0,
                ep_quant_bits=0,
                row_major_ascale=int(first and config.row_major_ascale),
                a_row_stride_bytes=config.a_row_stride_bytes if first else 0,
                a_scale_row_stride_bytes=(
                    config.a_scale_row_stride_bytes if first else 0
                ),
                lds_soa_load_interleave=int(config.lds_soa_load_interleave),
                persistent_workers=1,
                rolled_drain=int(config.rolled_drain),
                a_preshuffled=int(config.a_preshuffled),
                m_align=0,
                explicit_tile=1,
                lds_base=lds_holder,
                tile_meta=meta_holder,
                defer_c_wait=int(config.overlap_output_store),
                before_issue=(
                    before_issue_holder if config.overlap_output_store else None
                ),
                tdm_snop=1,
                device_scope_io=1,
                shared_stage=stage_holder if shared else None,
            )

        gemm1, block, name1, _, layout1 = build_task(
            config.stage1, first=True, shared=shared_mainloop
        )
        gemm2, block2, name2, _, layout2 = (
            (gemm1, block, name1, 1, layout1)
            if shared_mainloop
            else build_task(config.stage2, first=False)
        )
        assert block == block2
        arena_bytes = max(layout1["arena"], layout2["arena"])
        epilogue = None
        if ep is not None:
            from .epilogue import build_epilogue

            epilogue, ep_arena = build_epilogue(config, ep, lds_holder)
            arena_bytes = max(arena_bytes, ep_arena)
        kernel_name = (
            ("one_stage_moe_ep" if ep else "one_stage_moe_static_bytemap")
            + f"_H{config.hidden}_I{config.intermediate}_{name1}_{name2}_{specialization}"
        )

        def select_ptr(first, producer, consumer):
            pointer_type = fx.PointerType.get(
                fx.Int32.ir_type, fx.AddressSpace.Global, 4
            )
            return fx.inttoptr(
                pointer_type,
                first.select(buf_base_i64(producer), buf_base_i64(consumer)),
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
            workspace: fx.Pointer,
            workers: fx.Int32,
            capacity: fx.Int32,
            swiglu_limit: fx.Float32,
            situ_beta: fx.Float32,
            situ_linear_beta: fx.Float32,
            ep_rowmap: fx.Pointer,
            ep_flags: fx.Pointer,
            combine_input: fx.Pointer,
            combined: fx.Pointer,
            phase_ptr: fx.Pointer,
            shared_a: fx.Pointer,
            shared_w1: fx.Pointer,
            shared_w2: fx.Pointer,
            shared_sa: fx.Pointer,
            shared_sb1: fx.Pointer,
            shared_sb2: fx.Pointer,
            shared_a2: fx.Pointer,
            shared_sa2: fx.Pointer,
            shared_out: fx.Pointer,
        ):
            smem = fx.SharedAllocator(static=False)
            lds_holder[0] = smem.allocate(arena_bytes, 128)._ptr
            tid = fx.Int32(fx.thread_idx.x)
            ends = fx.recast_iter(fx.Int32, psum)
            live_tiles = (ends[config.experts - 1] + tile_m - 1) // tile_m
            producer_tasks = live_tiles * n_tiles1
            total_tasks = producer_tasks + live_tiles * n_tiles2

            def finish_task(completed_ticket):
                # Every writer must finish before thread zero publishes readiness.
                rocdl.s_wait_storecnt(0)
                tdm_ops.tensor_wait(0)
                workgroup_barrier()
                if completed_ticket < producer_tasks:  # noqa: SIM102
                    if tid == 0:
                        fx.generic_store(
                            completion_ptr(
                                workspace,
                                completed_ticket // n_tiles1,
                                completed_ticket % n_tiles1,
                            ),
                            fx.Int8(1),
                            memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope=rocdl.SyncScope.Agent,
                        )

            def prepare_task(ticket, m_tile):
                if const_expr(config.overlap_output_store):  # noqa: SIM102
                    if ticket >= workers:
                        finish_task(ticket - workers)
                if ticket >= producer_tasks:
                    # The first wave checks the row's bytes in parallel.
                    # The TG rendezvous hands readiness to the other waves;
                    # GEMM2 reads intermediate data with device scope.
                    if tid < 32:
                        for offset in range_constexpr(0, n_tiles1, 32):
                            producer_n = offset + tid
                            if producer_n < n_tiles1:
                                ready = fx.Int32(0)
                                while ready == 0:
                                    ready = fx.Int32(
                                        fx.generic_load(
                                            completion_ptr(
                                                workspace, m_tile, producer_n
                                            ),
                                            dtype=fx.Int8,
                                            memory_order=fx.AtomicOrdering.Monotonic,
                                            syncscope=rocdl.SyncScope.Agent,
                                            volatile=True,
                                        )
                                    )
                                    if ready == 0:
                                        rocdl.s_sleep(1)
                    workgroup_barrier()

            completed_ticket = fx.Int32(-1)
            # Every worker visits its producers before any of its consumers.
            # The host bounds the pool by compiled residency; an oversized pool
            # could leave a needed producer behind resident waiting consumers.
            for ticket in range(fx.block_idx.x, total_tasks, workers):
                first = ticket < producer_tasks
                consumer_ticket = ticket - producer_tasks
                # Keep divisors constant so ticket decoding needs no
                # general integer division in the generated scheduler.
                m_tile = first.select(ticket // n_tiles1, consumer_ticket // n_tiles2)
                n_tile = first.select(ticket % n_tiles1, consumer_ticket % n_tiles2)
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
                set_tile_meta(lo, rows)

                if const_expr(config.overlap_output_store):
                    # The callback is invoked while tracing this loop body.
                    set_before_issue(lambda: prepare_task(ticket, m_tile))  # noqa: B023
                else:
                    prepare_task(ticket, m_tile)
                if const_expr(shared_mainloop):
                    # Select descriptors once; both stages execute the same K loop.
                    set_stage_meta(
                        first,
                        first.select(
                            fx.Int32(config.hidden), fx.Int32(config.intermediate)
                        ),
                    )
                    gemm1(
                        select_ptr(first, a2, out),
                        select_ptr(first, a1, a2),
                        select_ptr(first, w1, w2),
                        select_ptr(first, a1_scale, a2_scale),
                        select_ptr(first, w1_scale, w2_scale),
                        psum,
                        select_ptr(first, bias1, bias2),
                        a2_scale,
                        out,
                        capacity,
                        first.select(
                            fx.Int32(2 * config.intermediate), fx.Int32(config.hidden)
                        ),
                        swiglu_limit,
                        situ_beta,
                        situ_linear_beta,
                        m_tile,
                        n_tile,
                    )
                else:
                    if first:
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
                    else:
                        gemm2(
                            out,
                            a2,
                            w2,
                            a2_scale,
                            w2_scale,
                            psum,
                            bias2,
                            a2_scale,
                            ep_rowmap,
                            capacity,
                            fx.Int32(config.hidden),
                            swiglu_limit,
                            situ_beta,
                            situ_linear_beta,
                            m_tile,
                            n_tile,
                        )
                if const_expr(not config.overlap_output_store):  # noqa: SIM102
                    if first:  # noqa: SIM102 - keep publication wave-uniform
                        # With defer_c_wait=0, the GEMM body drains device-scope
                        # payload/scale stores and rendezvous all writer waves
                        # before returning. Publish only after that hand-off.
                        if tid == 0:
                            fx.generic_store(
                                completion_ptr(workspace, m_tile, n_tile),
                                fx.Int8(1),
                                memory_order=fx.AtomicOrdering.Monotonic,
                                syncscope=rocdl.SyncScope.Agent,
                            )

                if const_expr(config.overlap_output_store):
                    completed_ticket = ticket

            if const_expr(config.overlap_output_store):  # noqa: SIM102
                if completed_ticket >= 0:
                    finish_task(completed_ticket)

            if const_expr(ep is not None):
                epilogue(
                    ep_flags,
                    workers,
                    combine_input,
                    combined,
                    phase_ptr,
                    shared_a,
                    shared_w1,
                    shared_w2,
                    shared_sa,
                    shared_sb1,
                    shared_sb2,
                    shared_a2,
                    shared_sa2,
                    shared_out,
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
            workspace,
            workers,
            capacity,
            swiglu_limit,
            situ_beta,
            situ_linear_beta,
            ep_rowmap,
            ep_flags,
            combine_input,
            combined,
            phase_ptr,
            shared_a,
            shared_w1,
            shared_w2,
            shared_sa,
            shared_sb1,
            shared_sb2,
            shared_a2,
            shared_sa2,
            shared_out,
        ).launch(
            grid=(workers, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_single(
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
        workspace: fx.Pointer,
        workers: fx.Int32,
        capacity: fx.Int32,
        swiglu_limit: fx.Float32,
        situ_beta: fx.Float32,
        situ_linear_beta: fx.Float32,
        stream: fx.Stream,
    ):
        launch(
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
            workspace,
            workers,
            capacity,
            swiglu_limit,
            situ_beta,
            situ_linear_beta,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            out,
            stream,
        )

    if ep is None:
        launch_single.compile_hints.update(launch_gemm_a8w4_tdm.compile_hints)
        return launch_single
    launch.compile_hints.update(launch_gemm_a8w4_tdm.compile_hints)
    return launch
