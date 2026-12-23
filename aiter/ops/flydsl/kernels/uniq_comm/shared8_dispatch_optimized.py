# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native-copy MXFP8 FFN with 192 shared and 64 dispatch workgroups.

The extra shared_done allocation contains monotonic local completion counters.
It is independent of dispatch ready reset and of the SDMA/source-lifetime epoch.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl import __version__ as _flydsl_version
from flydsl.expr import const_expr
from flydsl.expr.rocdl import cluster

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_base_i64,
)

from .shared8_native_pipeline_task import build_native_shared8_task
from .shared_dispatch_communication import build_communication


def _shared8_schedule(tokens, tile_m, cluster_m, cluster_n, shared_clusters):
    # Match the native FFN and host buffers. A final cluster member can have
    # zero valid rows; the copied GEMM's descriptors and scale stores guard it.
    padded = max(256, (tokens + 255) // 256 * 256)
    row_groups = (padded + tile_m * cluster_m - 1) // (tile_m * cluster_m)
    parts, remainder = divmod(shared_clusters, row_groups)
    if cluster_n == 2 and parts == 3 and remainder >= row_groups - remainder:
        stage_order = "row_balanced"
    elif parts >= 4:
        stage_order = "row"
    else:
        # Spread both GEMMs over the resident pool when row ownership would
        # leave a long tail, or when there are more M groups than clusters.
        stage_order = "global"
    return padded, row_groups, stage_order


def build_shared8_dispatch_optimized(
    *,
    rank,
    world,
    tokens,
    hidden,
    inter,
    experts,
    route_k,
    offsets,
    role_mask=3,
    swiglu_limit=0.0,
    token_capacity=None,
    local_tokens=None,
    runtime_extent=False,
):
    if local_tokens is not None and local_tokens != tokens:
        raise ValueError("Shared token counts are runtime launch arguments, not factory configuration")
    dispatch_tokens = tokens
    tdm_transport = runtime_extent and hidden == 5120
    if not 0 <= tokens <= dispatch_tokens:
        raise ValueError("Shared width exceeds the EP execution width")
    generic_tokens = 4096 <= tokens <= 32768 and tokens not in (4096, 6144, 8192, 16384)
    shared_workers, tile_m, num_buffers = 240, 256, 2
    metadata_assist = not tdm_transport and generic_tokens and (5632 <= tokens < 6144 or 6912 < tokens < 16384)
    if generic_tokens:
        if 5632 <= tokens < 6144 or 8192 < tokens < 16384:
            shared_workers = 240
        elif 6912 < tokens < 7680:
            shared_workers = 252
    if 8192 < tokens < 16384:
        shared_workers = 248
    # TDM uses a fixed issuing pool, independently of the SDMA tuning.
    if tdm_transport:
        shared_workers = 192
    schedule, counter_mode, pause = "strided", "cluster", 1
    cluster_m = cluster_n = m_warp = n_warp = 2
    task_order, strategy, drain_mode = "mn", "max-ilp", "full"
    profile_stages, k_pair, scale_panel = False, 0, 0
    code_prefetch, collective = "both", "legacy"
    if (
        (world, hidden, inter, experts, route_k) != (4, 5120, 2304, 96, 6)
        or dispatch_tokens < 4096
        or not 0 <= rank < world
        or role_mask not in (1, 2, 3)
    ):
        raise ValueError("Native-copy shared requires the H5120 EP4 profile")
    cm, cn = cluster_m, cluster_n
    use_cluster = cm * cn > 1
    assert shared_workers % (cm * cn) == (256 - shared_workers) % (cm * cn) == 0
    tile_n = 256
    dispatch_workers = 256 - shared_workers
    shared_clusters = shared_workers // (cm * cn)
    padded, row_groups, stage_order = _shared8_schedule(
        tokens, tile_m, cm, cn, shared_clusters
    )
    if not runtime_extent and tokens not in (4096, 6144, 8192, 16384) and stage_order == "global" and shared_clusters // row_groups == 3:
        stage_order = "row"
    if runtime_extent:
        # Bucket-stable algorithms support every exact count within the bucket.
        # Row-balanced borrowing requires an exact three/four-owner split, so
        # the bounded runtime profile uses row or global complete handoffs.
        stage_order = "row" if dispatch_tokens < 8192 else "global"
    if stage_order in ("row", "row_balanced") and shared_clusters < row_groups:
        raise ValueError("Row handoff needs at least one resident cluster per M block")
    retained_tuning, retained_reuse = True, "ab"
    # Cross-codegen with identical frontend IR isolates the 0.5.0 backend:
    # two wave-parity steady bodies spill, while one body per GEMM does not.
    # Preserve M256/N256/K128/b2 and the accepted 0.5.5 instruction stream.
    single_steady = _flydsl_version in ("0.5.0", "0.5.3")
    steady_owners = ((1, 1) if generic_tokens and 6144 < tokens <= 6912 else (0, 1)) if single_steady else (None, None)
    g1, block1, lds1 = build_native_shared8_task(
        first=True,
        tile_m=tile_m,
        num_buffers=num_buffers,
        use_cluster=use_cluster,
        k_tiles_class=0,
        cluster_n=cn,
        m_warp=m_warp,
        n_warp=n_warp,
        k_pair=k_pair,
        scale_panel=scale_panel,
        amax_tree=retained_tuning,
        reuse_operands=retained_reuse,
        freeze_mma_order=retained_tuning,
        steady_owner=steady_owners[0],
        swiglu_limit=swiglu_limit,
    )
    g2, block2, lds2 = build_native_shared8_task(
        first=False,
        tile_m=tile_m,
        num_buffers=num_buffers,
        use_cluster=use_cluster,
        cluster_n=cn,
        m_warp=m_warp,
        n_warp=n_warp,
        k_pair=k_pair,
        scale_panel=scale_panel,
        amax_tree=retained_tuning,
        reuse_operands=retained_reuse,
        freeze_mma_order=retained_tuning,
        steady_owner=steady_owners[1],
    )
    assert block1 == block2 == 128
    task_lds_bytes = max(lds1, lds2)
    lds_bytes = (task_lds_bytes + 255) // 256 * 256 + 256
    assert lds_bytes <= 320 * 1024
    communication_builder = build_communication
    if tdm_transport:
        from .shared_dispatch_tdm import build_tdm_communication
        assert task_lds_bytes >= 163840
        communication_builder = build_tdm_communication
    sdma, chunks = communication_builder(
        rank=rank,
        world=world,
        tokens=dispatch_tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        offsets=offsets,
        dispatch_workers=dispatch_workers,
        prepacked_dispatch=8192 < dispatch_tokens < 16384,
        metadata_workers=256 if metadata_assist else None,
        token_capacity=token_capacity, local_tokens=tokens, runtime_extent=runtime_extent,
    )
    n1 = (2 * inter) // (tile_n * cn)
    n2 = hidden // (tile_n * cn)
    assert (2 * inter) % (tile_n * cn) == hidden % (tile_n * cn) == 0
    if stage_order == "row_balanced":
        assert n1 == 9 and n2 == 10
        assert shared_clusters // row_groups == 3
        assert shared_clusters % row_groups >= row_groups - shared_clusters % row_groups
        assert counter_mode == "cluster"
    selected_roles = role_mask
    grid_workers = (
        256
        if role_mask == 3 or (metadata_assist and role_mask == 2)
        else (shared_workers if role_mask == 1 else dispatch_workers)
    )
    name = (
        f"uniq_shared8_optimized_m{tile_m}n256k128_b{num_buffers}_d{dispatch_workers}"
        f"_s{shared_workers}_{schedule}_{stage_order}_{counter_mode}_p{pause}"
        f"_cm{cm}cn{cn}_{task_order}_{strategy.replace('-', '_')}_w{m_warp}x{n_warp}_{drain_mode}"
        f"_kp{k_pair}_sa{scale_panel}_ipf{code_prefetch}_bar{collective}_reuse{retained_reuse}_ord{int(retained_tuning)}_xdl{int(retained_tuning)}_tree{int(retained_tuning)}_diag{int(profile_stages)}_t{tokens}_r{rank}_roles{role_mask}"
    )
    if tdm_transport:
        name += "_exact_SYS_TDM64"
    if single_steady:
        name += "_steady01"
    if swiglu_limit:
        name += "_limit" + str(float(swiglu_limit)).replace(".", "p")
    if selected_roles & 1:
        name += "_ownedpf"
    attrs = {"rocdl.cluster_dims": f"{cm},{cn},1"}
    counter_entries = row_groups if stage_order in ("row", "row_balanced") else 1

    @flyc.jit
    def prefetch_phase(first: fx.Constexpr[bool]):
        # No typed code-span API exists in the supported FlyDSL versions.
        # An automatic .Lfunc_end index can name the linked SDMA helper instead
        # of this shader. Use owned phase labels and the original 56-KiB cap.
        # CDNA5 ISA 8.5/8.5.2 requires s_wait_xcnt 0 and 128-B request bounds.
        from flydsl._mlir.dialects import llvm as llvm_dialect
        from flydsl.expr import range_constexpr

        llvm_dialect.call_intrinsic(
            None,
            "llvm.amdgcn.s.setreg",
            [fx.Int32(1 | (24 << 6)).ir_value(), fx.Int32(1).ir_value()],
            [],
            [],
        )
        label = ".Luniq_shared8_sg1" if const_expr(first) else ".Luniq_shared8_sg2"
        end_label = ".Luniq_shared8_sg2" if const_expr(first) else ".Luniq_shared8_sg2_end"
        address = (
            fx.Int64(
                llvm_dialect.InlineAsmOp(
                    res=fx.Int64.ir_type,
                    operands_=[],
                    asm_string=label + ":\ns_getpc_b64 $0",
                    constraints="=s",
                    has_side_effects=True,
                    is_align_stack=False,
                ).res
            )
            - 4
        )
        size = fx.Int32(
            llvm_dialect.InlineAsmOp(
                res=fx.Int32.ir_type,
                operands_=[],
                asm_string="s_mov_b32 $0, " + end_label + "-" + label,
                constraints="=s",
                has_side_effects=True,
                is_align_stack=False,
            ).res
        )
        size = size + fx.Int32(address & 127)
        address = address & -128
        span = fx.max(fx.Int32(0), fx.min(size, fx.Int32(56 * 1024)))
        last = ((span - 1) >> 7) << 7
        wave = fx.Int32(fx.rocdl.wave_id())
        for i in range_constexpr(4):
            offset = (fx.Int32(i * 4) + wave) << 12
            offset = fx.min(offset, last)
            lines = fx.min((span - offset + 127) >> 7, fx.Int32(32)) - 1
            pointer = llvm_dialect.IntToPtrOp(
                llvm_dialect.PointerType.get(address_space=1),
                (address + fx.Int64(offset)).ir_value(),
            ).result
            if span > 0:
                # FlyDSL 0.5.0 lacks a typed s_wait_xcnt wrapper.
                llvm_dialect.InlineAsmOp(
                    res=None, operands_=[], asm_string="s_wait_xcnt 0",
                    constraints="~{memory}", has_side_effects=True, is_align_stack=False,
                )
                llvm_dialect.call_intrinsic(
                    None,
                    "llvm.amdgcn.s.prefetch.inst.p1",
                    [pointer, lines.ir_value()],
                    [],
                    [],
                )

    @flyc.jit
    def phase_barrier():
        # Preserve the accepted WG-then-cluster completion before reusing LDS.
        fx.gpu.barrier()
        cluster.cluster_barrier()

    @flyc.jit
    def drain():
        # A subsequent task can multicast into any member's reused LDS.
        fx.rocdl.s_wait_tensorcnt(0)
        fx.rocdl.s_wait_storecnt(0)
        fx.rocdl.s_wait_dscnt(0)
        phase_barrier()

    @flyc.jit
    def begin_ticket(
        done: fx.Pointer, slot: fx.Int32, expected: fx.Int32, ticket_lds: fx.Pointer
    ):
        if fx.thread_idx.x == 0:
            observed = comm.load_i64_acquire(buf_base_i64(done) + fx.Int64(slot) * 8)
            ticket = (observed // fx.Int64(expected) + 1) * fx.Int64(expected)
            fx.ptr_store(fx.Vector.from_elements([ticket], fx.Int64), ticket_lds)

    @flyc.jit
    def await_stage(
        done: fx.Pointer, slot: fx.Int32, ticket_lds: fx.Pointer, leader: fx.Boolean
    ):
        # All waves finish their own stores before the collective publication.
        fx.rocdl.s_wait_storecnt(0)
        comm.fence_agent_release()
        phase_barrier()
        if fx.thread_idx.x == 0:
            if leader:
                counter = fx.inttoptr(
                    fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                    buf_base_i64(done) + fx.Int64(slot) * 8,
                )
                fx.atomic_add(
                    counter,
                    fx.Int64(1),
                    ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.AgentOneAs,
                )
            target = fx.Int64(fx.ptr_load(ticket_lds, result_type=fx.Int64.ir_type))
            while (
                comm.load_i64_acquire(buf_base_i64(done) + fx.Int64(slot) * 8) < target
            ):
                fx.rocdl.s_sleep(pause)
        fx.gpu.barrier()
        comm.fence_agent_acquire()

    @flyc.jit
    def await_row(
        done: fx.Pointer, slot: fx.Int32, expected_own: fx.Int32, ticket_lds: fx.Pointer
    ):
        if fx.thread_idx.x == 0:
            own = fx.Int64(fx.ptr_load(ticket_lds, result_type=fx.Int64.ir_type))
            phase = own // fx.Int64(expected_own)
            parts = shared_clusters // row_groups + fx.Int32(
                slot < shared_clusters % row_groups
            )
            target = phase * fx.Int64(
                parts * (1 if counter_mode == "cluster" else cm * cn)
            )
            while (
                comm.load_i64_acquire(buf_base_i64(done) + fx.Int64(slot) * 8) < target
            ):
                fx.rocdl.s_sleep(pause)
        fx.gpu.barrier()
        comm.fence_agent_acquire()

    @flyc.kernel(name=name, known_block_size=(128, 1, 1))
    def kernel(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        ends: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        shared_done: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        live_padded = (fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256)
                       if const_expr(runtime_extent) else fx.Int32(padded))
        live_groups = (live_padded + tile_m * cm - 1) // (tile_m * cm)
        # Typed SCHED_MODE bit2 API; Shader Guide 4.3.7.4.2.
        # Keep compiler dependency waits and all completion barriers.
        fx.rocdl.disable_xdl_arb_stall()
        raw = fx.SharedAllocator(static=True).allocate(lds_bytes)._ptr
        base = fx.inttoptr(
            fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16),
            fx.Int32(fx.ptrtoint(raw)),
        )
        ticket_lds = fx.recast_iter(
            fx.Int64, fx.add_offset(base, (task_lds_bytes + 255) // 256 * 256)
        )
        bx = fx.block_idx.x + (dispatch_workers // cn if selected_roles == 1 else 0)
        by = fx.block_idx.y
        if bx < dispatch_workers // cn:
            if selected_roles & 2:
                sdma(
                    ids,
                    weights,
                    arena,
                    counters,
                    ready,
                    dev_comm,
                    sdma_epoch,
                    state,
                    bx * cn + by,
                    fx.recast_iter(fx.Int64, base), execution_tokens,
                )
        else:
            if const_expr(metadata_assist and selected_roles & 2):
                sdma(
                    ids, weights, arena, counters, ready, dev_comm,
                    sdma_epoch, state, bx * cn + by,
                    fx.recast_iter(fx.Int64, base), execution_tokens,
                )
                if const_expr(selected_roles & 1):
                    # Complete this physical cluster's metadata role
                    # before any member reuses LDS for multicast.
                    phase_barrier()
            if selected_roles & 1:
                sx = bx - dispatch_workers // cn
                cluster_id = sx // cm
                local_m = sx % cm
                slot = fx.Int32(0)
                expected = fx.Int32(
                    shared_clusters if counter_mode == "cluster" else shared_workers
                )
                leader = (
                    (local_m == 0) & (by == 0)
                    if counter_mode == "cluster"
                    else fx.Boolean(True)
                )
                if const_expr(stage_order in ("row", "row_balanced")):
                    slot = cluster_id % live_groups
                    parts = shared_clusters // live_groups + fx.Int32(
                        slot < shared_clusters % live_groups
                    )
                    expected = parts * (1 if counter_mode == "cluster" else cm * cn)
                prefetch_phase(True)
                begin_ticket(shared_done, slot, expected, ticket_lds)
                if const_expr(stage_order == "global"):
                    first1, step1, limit1 = cluster_id, shared_clusters, live_groups * n1
                    for task in range(first1, limit1, step1):
                        m_tile = task // n1 * cm + local_m
                        panel = task % n1
                        g1(
                            a2,
                            a1,
                            w1,
                            fx.recast_iter(fx.Int8, s1),
                            fx.recast_iter(fx.Int8, ws1),
                            live_padded,
                            fx.Int32(2 * inter),
                            fx.Int32(hidden),
                            fx.Int32(hidden // 32),
                            fx.Int32(hidden),
                            fx.Int32(inter),
                            fx.recast_iter(fx.Int8, s2),
                            fx.Int32(cm),
                            m_tile,
                            panel * cn + by,
                            base,
                        )
                        drain()
                else:
                    m_tile = slot * cm + local_m
                    part = cluster_id // live_groups
                    for panel in range(part, n1, parts):
                        g1(
                            a2,
                            a1,
                            w1,
                            fx.recast_iter(fx.Int8, s1),
                            fx.recast_iter(fx.Int8, ws1),
                            live_padded,
                            fx.Int32(2 * inter),
                            fx.Int32(hidden),
                            fx.Int32(hidden // 32),
                            fx.Int32(hidden),
                            fx.Int32(inter),
                            fx.recast_iter(fx.Int8, s2),
                            fx.Int32(cm),
                            m_tile,
                            panel * cn + by,
                            base,
                        )
                        drain()
                await_stage(shared_done, slot, ticket_lds, leader)
                prefetch_phase(False)
                if const_expr(stage_order == "global"):
                    first2, step2, limit2 = cluster_id, shared_clusters, live_groups * n2
                    for task in range(first2, limit2, step2):
                        m_tile = task // n2 * cm + local_m
                        panel = task % n2
                        g2(
                            output,
                            a2,
                            w2,
                            fx.recast_iter(fx.Int8, s2),
                            fx.recast_iter(fx.Int8, ws2),
                            live_padded,
                            fx.Int32(hidden),
                            fx.Int32(inter),
                            fx.Int32(inter // 32),
                            fx.Int32(inter),
                            fx.Int32(hidden),
                            fx.recast_iter(fx.Int8, s2),
                            fx.Int32(cm),
                            m_tile,
                            panel * cn + by,
                            base,
                        )
                        drain()
                elif const_expr(stage_order == "row_balanced"):
                    # SG1's three-task part receives only two local SG2 tasks.
                    # Three-cluster rows give their tenth panel to a light part
                    # of a four-cluster row, preserving row-ready publication.
                    first2 = (parts == 4).select((part + 2) % parts, part)
                    limit2 = fx.min(parts * 3, fx.Int32(n2))
                    full_rows = shared_clusters % live_groups
                    extra = (part == 1) & (slot < live_groups - full_rows)
                    local_tasks = (limit2 - first2 + parts - 1) // parts
                    # Use one SG2 body for local tasks and the borrowed tail;
                    # duplicating this large body would increase the code footprint.
                    for item in range(local_tasks + fx.Int32(extra)):
                        borrowed = item == local_tasks
                        row = borrowed.select(slot + full_rows, slot)
                        panel = borrowed.select(fx.Int32(n2 - 1), first2 + item * parts)
                        if borrowed:
                            await_row(shared_done, row, expected, ticket_lds)
                        m_tile = row * cm + local_m
                        g2(
                            output,
                            a2,
                            w2,
                            fx.recast_iter(fx.Int8, s2),
                            fx.recast_iter(fx.Int8, ws2),
                            live_padded,
                            fx.Int32(hidden),
                            fx.Int32(inter),
                            fx.Int32(inter // 32),
                            fx.Int32(inter),
                            fx.Int32(hidden),
                            fx.recast_iter(fx.Int8, s2),
                            fx.Int32(cm),
                            m_tile,
                            panel * cn + by,
                            base,
                        )
                        drain()
                else:
                    # Shift SG2's longer parts away from SG1's longer parts.
                    # This is a permutation of the complete N-panel set.
                    first2 = (part + fx.Int32(n2) % parts) % parts
                    for panel in range(first2, n2, parts):
                        g2(
                            output,
                            a2,
                            w2,
                            fx.recast_iter(fx.Int8, s2),
                            fx.recast_iter(fx.Int8, ws2),
                            live_padded,
                            fx.Int32(hidden),
                            fx.Int32(inter),
                            fx.Int32(inter // 32),
                            fx.Int32(inter),
                            fx.Int32(hidden),
                            fx.recast_iter(fx.Int8, s2),
                            fx.Int32(cm),
                            m_tile,
                            panel * cn + by,
                            base,
                        )
                        drain()

                # Keep the SG2 prefetch inside the owned shader body.
                from flydsl._mlir.dialects import llvm as llvm_dialect
                llvm_dialect.InlineAsmOp(
                    res=None, operands_=[], asm_string=".Luniq_shared8_sg2_end:\ns_nop 0",
                    constraints="", has_side_effects=True, is_align_stack=False,
                )

    @flyc.jit
    def run(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        ends: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        shared_done: fx.Pointer,
        stream: fx.Stream,
    ):
        kernel(
            a1,
            s1,
            w1,
            ws1,
            a2,
            s2,
            w2,
            ws2,
            output,
            ends,
            q,
            scales,
            ids,
            weights,
            arena,
            counters,
            state,
            ready,
            dev_comm,
            sdma_epoch,
            shared_done, fx.Int32(tokens),
            value_attrs=attrs,
        ).launch(
            grid=(grid_workers // cn, cn), block=(128,), stream=stream,
        )


    @flyc.jit
    def run_runtime(
        a1: fx.Pointer,
        s1: fx.Pointer,
        w1: fx.Pointer,
        ws1: fx.Pointer,
        a2: fx.Pointer,
        s2: fx.Pointer,
        w2: fx.Pointer,
        ws2: fx.Pointer,
        output: fx.Pointer,
        ends: fx.Pointer,
        q: fx.Pointer,
        scales: fx.Pointer,
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        shared_done: fx.Pointer,
        execution_tokens: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            a1,
            s1,
            w1,
            ws1,
            a2,
            s2,
            w2,
            ws2,
            output,
            ends,
            q,
            scales,
            ids,
            weights,
            arena,
            counters,
            state,
            ready,
            dev_comm,
            sdma_epoch,
            shared_done, execution_tokens,
            value_attrs=attrs,
        ).launch(
            grid=(grid_workers // cn, cn), block=(128,), stream=stream,
        )

    run = run_runtime if runtime_extent else run

    run.compile_hints.update(
        {
            "llvm_options": {
                "amdgpu-expert-scheduling-mode": True,
                "amdgpu-sched-strategy": strategy,
                "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
                "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
            }
        }
    )
    run.fused_info = {
        "cooperative": False,
        "name": name,
        "role_mask": role_mask,
        "launches": 1,
        "shared_wg": shared_workers if role_mask & 1 else 0,
        "dispatch_wg": dispatch_workers if role_mask & 2 else 0,
        "grid_wg": grid_workers,
        "metadata_wg": (256 - (world - 1)) if metadata_assist and role_mask & 2 else 0,
        "metadata_helper_wg": shared_workers if metadata_assist and role_mask & 2 else 0,
        "full_grid_wg": 256,
        "shared_clusters": shared_clusters,
        "cluster": [cm, cn, 1],
        "shared_tile": [tile_m, tile_n, 128],
        "buffers": num_buffers,
        "stage_order": stage_order,
        "counter_mode": counter_mode,
        "schedule": schedule,
        "lds_bytes": lds_bytes,
        "shared_done_entries": counter_entries,
        "token_capacity": token_capacity or dispatch_tokens,
        "execution_tokens": dispatch_tokens,
        "shared_tokens": tokens,
        "row_groups": row_groups,
        "shared_counter_entries": counter_entries,
        "profile_stages": profile_stages,
        "task_order": task_order,
        "strategy": strategy,
        "drain_mode": drain_mode,
        "waves": [m_warp, n_warp],
        "k_pair": k_pair,
        "scale_panel": scale_panel,
        "reuse_operands": retained_reuse,
        "freeze_mma_order": retained_tuning,
        "steady_owners": list(steady_owners),
        "xdl_arb_stall": retained_tuning,
        "amax_tree": retained_tuning,
        "g1_k_tiles_class": 0,
        "g2_k_tiles_class": 1,
        "code_prefetch": code_prefetch,
        "collective": collective,
        "padded_tokens": padded,
        "ready_reset_entries": chunks,
        "row_groups": row_groups,
        "full_rank_source_lifetime_rendezvous": True,
    }
    return run
