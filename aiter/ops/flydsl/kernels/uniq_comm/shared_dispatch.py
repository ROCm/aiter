# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared128 dense tile calls with the existing persistent next-N protocol.

G1 uses the physical cluster's multicast geometry. G2 independently computes
its N tiles with the optimized standalone CM1/CN1 output pipeline. Dense
coordinates keep both stages on the same M rows and retain the original BF16
output and activated MXFP4 intermediate. No extra GPU launch is introduced.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr.rocdl import cluster

from .shared_dispatch_communication import build_communication
from .shared_dispatch_gemm import build_gemm_a8w4_tdm_task
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from .gemm_common_gfx1250 import prefetch_kernel_code
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD, AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

SHARED_WORKERS = 128
DISPATCH_WORKERS = 128
BLOCK_THREADS = 128


def build_shared128_fused(*, rank, world, tokens, hidden, inter, experts, route_k,
                           offsets, mode="sdma_uc48", masked_abi=False):
    strategy, expert_sched = 'max-ilp', True
    keep_cache_fences = False
    g2_output_waves, deferred_output = 1, True
    g1_b_align, g2_pair_align = 32768, 16384
    code_prefetch, prologue_prefetch = True, True
    g1_register_map, g2_register_map = 1, 0
    g1_input_scope, g1_scale_hint = 2, 2
    g1_scale_first, g2_scale_first = True, True
    g2_output_owner = 3
    g2_dslead = 3
    config = 's292_d268_readyreset_c512_default'
    owner_swizzle = 0
    g2_tdm_waves, g2_a_hint = 2, 2
    direct_owner, stage_masks = True, False
    acc_init = 0
    a_hint, b_hint = -1, 2
    option = dict(cm=1, cn=4, bm=256, bn=256, bk=256, mw=2, nw=2,
                  buffers=4, prefetch=code_prefetch, ring=1, g1_next=True, g2_next=False)
    if (tokens, hidden, inter) != (8192, 7168, 2048):
        raise ValueError("The accepted shared128 profile requires T8192/H7168/I2048")
    cm, cn, bm, bn = (option[key] for key in ("cm", "cn", "bm", "bn"))
    bk, mw, nw, buffers = (option[key] for key in ("bk", "mw", "nw", "buffers"))
    if world != 4 or not 0 <= rank < world or tokens <= 0 or tokens % (bm * cm):
        raise ValueError("Dense inline shared tiles need full EP4 CM*M256 groups")
    if hidden % (bn * cn) or (2 * inter) % (bn * cn):
        raise ValueError("Both shared N extents must contain full physical CN panels")
    if SHARED_WORKERS % (cm * cn) or DISPATCH_WORKERS % (cm * cn):
        raise ValueError("Physical clusters must not straddle role boundaries")
    # Each of the 32 CN4 shared clusters owns exactly one M256 tile.
    assert cm == 1 and tokens // bm == SHARED_WORKERS // cn
    holder = [None]
    base = dict(tile_m=bm, tile_n=bn, tile_k=bk, m_warp=mw, n_warp=nw,
                out_is_f16=False, num_buffers=buffers, a_is_fp4=1, n_experts=1,
                has_bias=0, quant_wmma_rep=8, next_stage_prefetch=1,
                num_waves_per_tensor_tdm=2, tdm_as_in_prologue=0, tdm_b_th=0,
                enable_ep_scatter=0, ep_arena_handle=0, ep_combine_input_offset=0,
                ep_slot_stride_bytes=0, ep_destination_stride=0, ep_world_size=0,
                ep_quant_bits=0, row_major_ascale=0, a_row_stride_bytes=0,
                a_scale_row_stride_bytes=0, lds_soa_load_interleave=1,
                rolled_drain=0, a_preshuffled=1, m_align=0,
                lds_base=holder, inline_dense=1, tdm_snop=1)
    g1, block1, _, _, info1 = build_gemm_a8w4_tdm_task(
        K=hidden, static_n=2 * inter, stage1_act=1, stage1_quant_out=1,
        quant_payload_preshuffled=1, cluster_m=cm, cluster_n=cn, inline_ring=1, persistent_workers=SHARED_WORKERS,
        shared_a_hint=a_hint, shared_b_hint=b_hint,
        shared_acc_init=acc_init, shared_device_output=1, shared_planar_b_align=g1_b_align, shared_register_relayout=g1_register_map,
        shared_input_scope=g1_input_scope, shared_a_scale_hint=g1_scale_hint,
        shared_scale_tdm_first=int(g1_scale_first), **base)
    g2, block2, _, _, info2 = build_gemm_a8w4_tdm_task(
        K=inter, static_n=hidden, stage1_act=0, stage1_quant_out=0,
        quant_payload_preshuffled=0, cluster_m=1, cluster_n=cn if option["g2_next"] else 1,
        inline_ring=int(option["ring"] > 1),
        persistent_workers=SHARED_WORKERS if option["g2_next"] else 0,
        shared_a_hint=g2_a_hint, shared_b_hint=b_hint, shared_input_scope=2,
        shared_overlap_output=int(deferred_output), shared_overlap_dslead=g2_dslead, shared_overlap_pad=16,
        shared_counted_c_wait=1, shared_output_wave_start=g2_output_owner,
        shared_output_waves=g2_output_waves, shared_pair_align=g2_pair_align, shared_register_relayout=g2_register_map,
        shared_scale_tdm_first=int(g2_scale_first),
        **{**base, 'num_waves_per_tensor_tdm': g2_tdm_waves})
    assert block1 == block2 == BLOCK_THREADS
    arena_bytes = max(info1["arena"], info2["arena"])
    assert arena_bytes <= 320 * 1024, "CDNA5 per-WG LDS allocation limit"
    assert arena_bytes == 288 * 1024
    attrs = {**info1["kernel_attrs"], **info2["kernel_attrs"],
             "rocdl.cluster_dims": f"{cn},{cm},1"}
    vmem, sdma, chunks = build_communication(
        rank=rank, world=world, tokens=tokens, hidden=hidden, experts=experts,
        route_k=route_k, offsets=offsets, mode=mode,
        dispatch_workers=DISPATCH_WORKERS, chunk_rows=512, stage_rows=64,
        variant='d268_readyreset_c512_m64',
        ready_reset_each_dispatch=mode == 'sdma_uc48')
    name = f"uniq_fused_shared128_dispatch128_s292_d268_readyreset_c512_{mode}_h{hidden}_i{inter}"

    @flyc.kernel(name=name, known_block_size=(BLOCK_THREADS, 1, 1))
    def kernel(a1: fx.Pointer, s1: fx.Pointer, w1: fx.Pointer, ws1: fx.Pointer,
               a2: fx.Pointer, s2: fx.Pointer, w2: fx.Pointer, ws2: fx.Pointer,
               output: fx.Pointer, ends: fx.Pointer,
               q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer, weights: fx.Pointer,
               arena: fx.Int64, counters: fx.Pointer, state: fx.Pointer,
               ready: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer,
               role_mask: fx.Int32):
        raw = fx.SharedAllocator(static=True).allocate(arena_bytes)._ptr
        holder[0] = fx.inttoptr(
            fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16),
            fx.Int32(fx.ptrtoint(raw)))
        # Map compact dispatch-only launches back to the identical
        # logical worker IDs. Whole CN4 clusters stay within one role.
        # Keep D273's formally measured dispatch grid. S292 removed
        # inactive WG only for shared-only; fused always uses 256 WG.
        skip_shared = fx.Int32(0)
        bx, by = fx.block_idx.x + skip_shared, fx.block_idx.y
        n_owner = bx % cn
        if const_expr(owner_swizzle == 2):
            # All four logical N columns remain present exactly once.
            n_owner = n_owner ^ ((bx // cn) % cn)
        if bx < SHARED_WORKERS // cm:
            if (role_mask & (13 if stage_masks else 1)) != 0:
                if const_expr(option["prefetch"]):
                    prefetch_kernel_code(BLOCK_THREADS // 32, prefetch_prologue=prologue_prefetch)
                def run_shared(m_begin):
                    if (role_mask & 5) != 0 if stage_masks else True:
                        for panel in range((2 * inter) // (bn * cn)):
                            g1(a2, a1, w1, s1, ws1, ends, ends, s2, ends,
                               fx.Int32(tokens), fx.Int32(2 * inter),
                               fx.Float32(float("inf")), fx.Float32(1), fx.Float32(0),
                               panel * cn + n_owner, fx.Int32(tokens), fx.Int32(0),
                               m_begin,
                               ((fx.Int32(panel > 0) if option["g1_next"] else fx.Int32(0)) | 2),
                               fx.Int32(panel + 1 < (2 * inter) // (bn * cn)) if option["g1_next"] else fx.Int32(0),
                               m_begin, fx.Int32(0))
                            # The tile body drained its TDM output and scales.
                            # Protect only the LDS read/write handoff. CM1's
                            # matching N multicast already bounds peer drift.
                            fx.rocdl.s_wait_dscnt(0)
                            fx.rocdl.s_barrier_signal(-1)
                            fx.rocdl.s_barrier_wait(-1)
                            if const_expr(cm > 1):
                                cluster.cluster_barrier()
                    fx.rocdl.s_wait_tensorcnt(0)
                    fx.rocdl.s_wait_storecnt(0)
                    fx.gpu.barrier()
                    # Every G1 payload/scales writer has completed at DEV
                    # scope before the cluster handoff. Every G2 A/scale
                    # read uses DEV scope, including fresh input replays.
                    if const_expr(keep_cache_fences):
                        comm.fence_agent_release()
                    cluster.cluster_barrier()
                    if const_expr(keep_cache_fences):
                        comm.fence_agent_acquire()
                    if (role_mask & 9) != 0 if stage_masks else True:
                        for panel in range(hidden // (bn * cn)):
                            g2(output, a2, w2, s2, ws2, ends, ends, s2, ends,
                               fx.Int32(tokens), fx.Int32(hidden),
                               fx.Float32(float("inf")), fx.Float32(1), fx.Float32(0),
                               panel * cn + n_owner, fx.Int32(tokens), fx.Int32(0),
                               m_begin + by,
                               ((fx.Int32(panel > 0) if option["g2_next"] else fx.Int32(0)) | 2),
                               fx.Int32(panel + 1 < hidden // (bn * cn)) if option["g2_next"] else fx.Int32(0),
                               m_begin, fx.Int32(0))
                            # CM1/CN1 G2 needs no inter-WG panel rendezvous.
                            fx.rocdl.s_wait_dscnt(0)
                            fx.rocdl.s_barrier_signal(-1)
                            fx.rocdl.s_barrier_wait(-1)
                    fx.rocdl.s_wait_tensorcnt(0)
                    fx.rocdl.s_wait_storecnt(0)
                    fx.gpu.barrier()
                    cluster.cluster_barrier()
                if const_expr(direct_owner):
                    m_owner = bx // cn
                    if const_expr(owner_swizzle == 1):
                        # Bijective within the 32 complete M256 groups.
                        m_owner = m_owner ^ 16
                    run_shared(m_owner * cm)
                else:
                    for owner in range(bx // cn, tokens // (bm * cm),
                                       SHARED_WORKERS // (cm * cn)):
                        run_shared(owner * cm)
        else:
            if (role_mask & 2) != 0:
                worker = (bx - SHARED_WORKERS // cm) * cm + by
                if const_expr(mode == "vmem"):
                    vmem(q, scales, ids, weights, arena, counters, state, worker)
                else:
                    sdma(ids, weights, arena, counters, ready, dev_comm,
                         sdma_epoch, state, worker, fx.recast_iter(fx.Int64, holder[0]))

    @flyc.jit
    def launch(a1: fx.Pointer, s1: fx.Pointer, w1: fx.Pointer, ws1: fx.Pointer,
               a2: fx.Pointer, s2: fx.Pointer, w2: fx.Pointer, ws2: fx.Pointer,
               output: fx.Pointer, ends: fx.Pointer,
               q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer, weights: fx.Pointer,
               arena: fx.Int64, counters: fx.Pointer, state: fx.Pointer,
               ready: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer,
               role_mask: fx.Int32, stream: fx.Stream):
        # Only disabled workgroups are removed; no output, input or
        # synchronization work is removed from either active role.
        shared_only = ((role_mask & 1) != 0) & ((role_mask & 2) == 0)
        grid_x = shared_only.select(SHARED_WORKERS, SHARED_WORKERS + DISPATCH_WORKERS) // cm
        kernel(a1, s1, w1, ws1, a2, s2, w2, ws2, output, ends,
               q, scales, ids, weights, arena, counters, state, ready,
               dev_comm, sdma_epoch, role_mask, value_attrs=attrs).launch(
                   grid=(grid_x, cm), block=(BLOCK_THREADS,), stream=stream)

    launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": expert_sched,
        "amdgpu-sched-strategy": strategy,
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    launch.fused_info = dict(runtime_active_grid=True,
                             standalone_grid_wg=128, standalone_dispatch_grid_wg=256,
                             fused_grid_wg=256,
                             ready_reset_each_dispatch=mode == 'sdma_uc48',
                             ready_reset_must_precede_dispatch=mode == 'sdma_uc48',
                             sdma_phase_allocated_at_final_retirement=False,
                             sdma_phase_allocated_independently_per_peer=True,
                             metadata_ready_chunk=512, metadata_stage_rows=64,
                             metadata_parts=1, metadata_ready_producers=512 // 64,
                             metadata_transport='vmem', scale_transport='sdma',
                             sdma_queues=4, local_sdma_completion=True,
                             full_rank_source_lifetime_rendezvous=True,
                             owner_swizzle=owner_swizzle, g2_schedule_dslead=g2_dslead, g2_prior_c_wait_outstanding=4, g2_pair0_preserved=True, g2_output_wave_start=g2_output_owner, g1_scale_tdm_first=g1_scale_first, g2_scale_tdm_first=g2_scale_first, name=name, config=config, shared_wg=SHARED_WORKERS, dispatch_wg=DISPATCH_WORKERS,
                             grid_wg=SHARED_WORKERS + DISPATCH_WORKERS, grid_x=(SHARED_WORKERS + DISPATCH_WORKERS) // cm, grid_y=cm, threads=BLOCK_THREADS,
                             cluster=f"{cn},{cm},1", g1_cm=cm, g1_cn=cn, g2_cm=1, g2_cn=cn if option["g2_next"] else 1,
                             tile=f"{bm},{bn},{bk}/w{mw}x{nw}/b{buffers}", lds_bytes=arena_bytes,
                             instruction_prefetch=option["prefetch"], tdm_control_padding=True, prologue_prefetch=prologue_prefetch, g1_register_ring=True, g1_next_panel=option["g1_next"], g2_next_panel=option["g2_next"], g2_register_ring=option["ring"] > 1, panel_minimal_handoff=True,
                             standalone_pipeline_inlined=True, explicit_vgpr_partition=True,
                             dense_tile_bounds=True, full_m_mainloop=True, expert_scheduling=expert_sched, compiler_strategy=strategy,
                             shared_a_hint=a_hint, shared_b_hint=b_hint, g1_first_wmma_init=bool(acc_init),
                             g1_first_wmma_fake_use=acc_init != 2,
                             shared_base_config='s55_max_ilp',
                             g2_tdm_waves=g2_tdm_waves, g2_a_hint=g2_a_hint,
                             g1_b_align=g1_b_align, g2_pair_align=g2_pair_align,
                             g1_lds_bytes=info1['arena'], g2_lds_bytes=info2['arena'],
                             g1_input_scope=g1_input_scope, g1_scale_retention_hint=g1_scale_hint,
                             g1_register_map=g1_register_map, g2_register_map=g2_register_map, g2_tdm_output_waves=g2_output_waves,
                             g1_transient_scope='DEV', g2_a_scale_scope='DEV',
                             g1_g2_cache_fences=keep_cache_fences, g2_tdm_output_deferred=deferred_output,
                             direct_m_owner=direct_owner, diagnostic_stage_masks=stage_masks,
                             g1_first_k_peeled=acc_init == 3,
                             sdma_submit_wg=3 if mode == "sdma_uc48" else 0,
                             sdma_metadata_wg=DISPATCH_WORKERS - 3 if mode == "sdma_uc48" else 0,
                             ready_chunks=chunks, mode=mode, role_mask_runtime=True,
                             shared_m_groups=tokens // bm, shared_wg_per_m_tile=cn,
                             g1_n_panels_per_wg=2 * inter // (bn * cn),
                             g2_n_panels_per_wg=hidden // (bn * cn))
    if masked_abi:
        return launch

    @flyc.jit
    def public_launch(a1: fx.Pointer, s1: fx.Pointer, w1: fx.Pointer, ws1: fx.Pointer,
                      a2: fx.Pointer, s2: fx.Pointer, w2: fx.Pointer, ws2: fx.Pointer,
                      output: fx.Pointer, ends: fx.Pointer,
                      q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer, weights: fx.Pointer,
                      arena: fx.Int64, counters: fx.Pointer, state: fx.Pointer,
                      ready: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer,
                      stream: fx.Stream):
        kernel(a1, s1, w1, ws1, a2, s2, w2, ws2, output, ends,
               q, scales, ids, weights, arena, counters, state, ready,
               dev_comm, sdma_epoch, fx.Int32(3), value_attrs=attrs).launch(
                   grid=((SHARED_WORKERS + DISPATCH_WORKERS) // cm, cm),
                   block=(BLOCK_THREADS,), stream=stream)

    public_launch.compile_hints.update(launch.compile_hints)
    public_launch.fused_info = dict(launch.fused_info)
    return public_launch
