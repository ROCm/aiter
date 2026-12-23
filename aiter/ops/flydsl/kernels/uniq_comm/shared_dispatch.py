# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared128 dense tile calls with the existing persistent next-N protocol.

G1 uses the physical cluster's multicast geometry. G2 independently computes
its N tiles with the optimized standalone CM1/CN1 output pipeline. Dense
coordinates keep both stages on the same M rows and retain the original BF16
output and activated MXFP4 intermediate. The default fused role introduces
no extra GPU launch; single-role variants separate shared compute and dispatch.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl import __version__ as flydsl_version
from flydsl.expr import const_expr
from flydsl.expr.rocdl import cluster
from packaging.version import Version

from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

from .gemm_common_gfx1250 import prefetch_kernel_code
from .mxfp4_preshuffle_gfx1250_tdm import build_gemm_a8w4_tdm_task
from .shared_dispatch_communication import build_communication

SHARED_WORKERS = 128
DISPATCH_WORKERS = 128
BLOCK_THREADS = 128


def build_shared128_fused(
    *, rank, world, tokens, hidden, inter, experts, route_k, offsets, role_mask=3,
    token_capacity=None, local_tokens=None, runtime_extent=False
):
    if local_tokens is not None and local_tokens != tokens:
        raise ValueError("Shared token counts are runtime launch arguments, not factory configuration")
    dispatch_tokens = tokens
    if not 0 <= tokens <= dispatch_tokens:
        raise ValueError("Shared width exceeds the EP execution width")
    if role_mask not in (1, 2, 3):
        raise ValueError("role_mask must select shared (1), dispatch (2), or both (3)")
    selected_roles = role_mask
    if (
        (world, hidden, inter, experts, route_k)
        not in ((4, 7168, 2048, 64, 8), (4, 5120, 2304, 96, 6))
        or dispatch_tokens < 4096
        or not 0 <= rank < world
    ):
        raise ValueError("Unsupported EP4 unique-communication shared profile")
    shared_tokens = max(256, (tokens + 255) // 256 * 256)
    mode = "sdma_uc48"
    strategy, expert_sched = "max-ilp", True
    generic_tokens = 4096 <= tokens <= 32768 and tokens not in (4096, 6144, 8192, 16384)
    short_shared = generic_tokens and hidden == 7168 and tokens < 5632
    multi_output = short_shared and tokens >= 4864
    g2_output_waves, deferred_output = (4 if multi_output else 1), True
    g1_b_align, g2_pair_align = 32768, 16384
    code_prefetch, prologue_prefetch = not multi_output, True
    g1_register_map, g2_register_map = 1, int(multi_output)
    g1_input_scope, g1_scale_hint = 2, (0 if short_shared else 2) if hidden == 7168 else -1
    g1_scale_first, g2_scale_first = not multi_output, True
    g2_output_owner = 0 if multi_output else 3
    g2_dslead = 2 if multi_output else (4 if short_shared else 3)
    g2_tdm_waves, g2_a_hint = 2, 2
    stage_masks = False
    acc_init = 0
    a_hint, b_hint = -1, 2
    option = {
        "cm": 1,
        "cn": (8 if tokens in (4096, 6144) or generic_tokens and tokens < 8192 else 4) if inter == 2048 else 1,
        "bm": 256,
        "bn": 256,
        "bk": 256,
        "mw": 2,
        "nw": 2,
        "buffers": 4,
        "prefetch": code_prefetch,
        "ring": 1,
        "g1_next": True,
        "g2_next": False,
    }
    cm, cn, bm, bn = (option[key] for key in ("cm", "cn", "bm", "bn"))
    # Three peer WGs plus one M64 producer per real metadata tile.
    # Round to complete physical clusters; keep larger T unchanged.
    dispatch_workers = (
        ((tokens + 63) // 64 + (world - 1) + cn - 1) // cn * cn
        if tokens in (4096, 6144)
        else DISPATCH_WORKERS
    )
    bk, mw, nw, buffers = (option[key] for key in ("bk", "mw", "nw", "buffers"))
    shared_worker_limit = 256 if generic_tokens else (192 if tokens in (4096, 6144) else SHARED_WORKERS)
    shared_workers = min(shared_worker_limit, shared_tokens // bm * cn)
    if shared_workers % (cm * cn) or dispatch_workers % (cm * cn):
        raise ValueError("Physical clusters must not straddle role boundaries")
    # At T8192 each CN4 cluster owns one M256 tile. Larger inputs revisit
    # M tiles after the complete G1/G2 handoff; smaller inputs use fewer clusters.
    assert cm == 1
    holder = [None]
    base = {
        "tile_m": bm,
        "tile_n": bn,
        "tile_k": bk,
        "m_warp": mw,
        "n_warp": nw,
        "out_is_f16": False,
        "num_buffers": buffers,
        "a_is_fp4": 1,
        "n_experts": 1,
        "has_bias": 0,
        "quant_wmma_rep": 8,
        "next_stage_prefetch": 1,
        "num_waves_per_tensor_tdm": 4 if multi_output else 2,
        "tdm_as_in_prologue": 0,
        "tdm_b_th": 0,
        "enable_ep_scatter": 0,
        "ep_arena_handle": 0,
        "ep_combine_input_offset": 0,
        "ep_slot_stride_bytes": 0,
        "ep_destination_stride": 0,
        "ep_world_size": 0,
        "ep_quant_bits": 0,
        "row_major_ascale": 0,
        "a_row_stride_bytes": 0,
        "a_scale_row_stride_bytes": 0,
        "lds_soa_load_interleave": 1,
        "rolled_drain": 0,
        "a_preshuffled": 1,
        "m_align": 0,
        "lds_base": holder,
        "inline_dense": 1,
        "tdm_snop": 1,
        "shared_issue_group": 2 if multi_output else 0,
    }
    g1, block1, _, _, info1 = build_gemm_a8w4_tdm_task(
        K=hidden,
        static_n=2 * inter,
        stage1_act=1,
        stage1_quant_out=1,
        quant_payload_preshuffled=1,
        cluster_m=cm,
        cluster_n=cn,
        inline_ring=1,
        persistent_workers=shared_workers,
        shared_a_hint=a_hint,
        shared_b_hint=b_hint,
        shared_acc_init=acc_init,
        shared_device_output=1,
        shared_planar_b_align=g1_b_align,
        shared_register_relayout=g1_register_map,
        shared_input_scope=g1_input_scope,
        shared_a_scale_hint=g1_scale_hint,
        shared_scale_tdm_first=int(g1_scale_first),
        **base,
    )
    g2, block2, _, _, info2 = build_gemm_a8w4_tdm_task(
        K=inter,
        static_n=hidden,
        stage1_act=0,
        stage1_quant_out=0,
        quant_payload_preshuffled=0,
        cluster_m=1,
        cluster_n=cn if option["g2_next"] else 1,
        inline_ring=int(option["ring"] > 1),
        persistent_workers=shared_workers if option["g2_next"] else 0,
        shared_acc_init=int(short_shared),
        shared_a_hint=g2_a_hint,
        shared_b_hint=b_hint,
        shared_input_scope=2,
        shared_overlap_output=int(deferred_output),
        shared_overlap_dslead=g2_dslead,
        shared_overlap_pad=8 if short_shared else 16,
        shared_counted_c_wait=0 if multi_output else 1,
        shared_output_wave_start=g2_output_owner,
        shared_output_waves=g2_output_waves,
        shared_pair_align=g2_pair_align,
        shared_register_relayout=g2_register_map,
        shared_scale_tdm_first=int(g2_scale_first),
        **{**base, "num_waves_per_tensor_tdm": g2_tdm_waves},
    )
    assert block1 == block2 == BLOCK_THREADS
    arena_bytes = max(info1["arena"], info2["arena"])
    assert arena_bytes <= 320 * 1024, "CDNA5 per-WG LDS allocation limit"
    assert arena_bytes == 288 * 1024
    attrs = {
        **info1["kernel_attrs"],
        **info2["kernel_attrs"],
        "rocdl.cluster_dims": f"{cn},{cm},1",
    }
    sdma, chunks = build_communication(
        rank=rank,
        world=world,
        tokens=dispatch_tokens,
        hidden=hidden,
        experts=experts,
        route_k=route_k,
        offsets=offsets,
        dispatch_workers=dispatch_workers,
        token_capacity=token_capacity, local_tokens=tokens, runtime_extent=runtime_extent,
    )
    name = f"uniq_c402_cn8_q2_exact_s{shared_workers}_d{dispatch_workers}_c512_{mode}_h{hidden}_i{inter}"
    if role_mask != 3:
        name += f"_roles{role_mask}"
    grid_workers = (
        shared_workers
        if role_mask == 1
        else dispatch_workers if role_mask == 2 else shared_workers + dispatch_workers
    )

    @flyc.jit
    def prefetch_shared_g2():
        # FlyDSL 0.5.0 has no typed instruction-prefetch/code-span API.
        # Follow the existing shared8 phase mechanism, with the Shader Guide
        # 4.5.6 s_wait_xcnt requirement and 128-B-rounded span bounds.
        from flydsl._mlir.dialects import llvm as llvm_dialect
        from flydsl.expr import range_constexpr
        llvm_dialect.call_intrinsic(None, "llvm.amdgcn.s.setreg",
            [fx.Int32(1 | (24 << 6)).ir_value(), fx.Int32(1).ir_value()], [], [])
        address = fx.Int64(llvm_dialect.InlineAsmOp(
            res=fx.Int64.ir_type, operands_=[],
            asm_string=".Lshared4phase2:\ns_getpc_b64 $0", constraints="=s",
            has_side_effects=True, is_align_stack=False).res) - 4
        size = fx.Int32(llvm_dialect.InlineAsmOp(
            res=fx.Int32.ir_type, operands_=[],
            asm_string="s_mov_b32 $0, .Lfunc_end0-.Lshared4phase2", constraints="=s",
            has_side_effects=True, is_align_stack=False).res)
        size = size + fx.Int32(address & 127)
        address = address & -128
        span = fx.min(size, fx.Int32(32 * 1024))
        last = ((span - 1) >> 7) << 7
        wave = fx.Int32(fx.rocdl.wave_id())
        for i in range_constexpr(2):
            offset = (fx.Int32(i * 4) + wave) << 12
            offset = fx.min(offset, last)
            lines = fx.min((span - offset + 127) >> 7, fx.Int32(32)) - 1
            pointer = llvm_dialect.IntToPtrOp(
                llvm_dialect.PointerType.get(address_space=1),
                (address + fx.Int64(offset)).ir_value()).result
            llvm_dialect.InlineAsmOp(res=None, operands_=[],
                asm_string="s_wait_xcnt 0", constraints="~{memory}",
                has_side_effects=True, is_align_stack=False)
            llvm_dialect.call_intrinsic(None, "llvm.amdgcn.s.prefetch.inst.p1",
                [pointer, lines.ir_value()], [], [])

    @flyc.jit
    def prefetch_shared_g2_at_entry():
        # FlyDSL 0.5.0 has no typed code-region prefetch API. Named assembler
        # labels locate SG2 entry; the function-end bound survives block layout.
        # No instruction prefetch runs inside the persistent M loop.
        from flydsl.expr import range_constexpr
        llvm_dialect.call_intrinsic(None, "llvm.amdgcn.s.setreg",
            [fx.Int32(1 | (24 << 6)).ir_value(), fx.Int32(1).ir_value()], [], [])
        pc = fx.Int64(llvm_dialect.InlineAsmOp(res=fx.Int64.ir_type, operands_=[],
            asm_string=".Lshared4entry2:\ns_getpc_b64 $0", constraints="=s",
            has_side_effects=True, is_align_stack=False).res) - 4
        offset = fx.Int32(llvm_dialect.InlineAsmOp(res=fx.Int32.ir_type, operands_=[],
            asm_string="s_mov_b32 $0, .Lshared4sg2begin-.Lshared4entry2", constraints="=s",
            has_side_effects=True, is_align_stack=False).res)
        size = fx.Int32(llvm_dialect.InlineAsmOp(res=fx.Int32.ir_type, operands_=[],
            asm_string="s_mov_b32 $0, .Lfunc_end0-.Lshared4sg2begin", constraints="=s",
            has_side_effects=True, is_align_stack=False).res)
        address = pc + fx.Int64(offset)
        size = size + fx.Int32(address & 127)
        address = address & -128
        span = fx.min(size, fx.Int32(32 * 1024))
        last = ((span - 1) >> 7) << 7
        wave = fx.Int32(fx.rocdl.wave_id())
        for i in range_constexpr(2):
            off = (fx.Int32(i * 4) + wave) << 12
            off = fx.min(off, last)
            lines = fx.min((span - off + 127) >> 7, fx.Int32(32)) - 1
            pointer = llvm_dialect.IntToPtrOp(llvm_dialect.PointerType.get(address_space=1),
                (address + fx.Int64(off)).ir_value()).result
            # Shader Guide 4.5.6's translated-address retirement requirement.
            llvm_dialect.InlineAsmOp(res=None, operands_=[], asm_string="s_wait_xcnt 0",
                constraints="~{memory}", has_side_effects=True, is_align_stack=False)
            llvm_dialect.call_intrinsic(None, "llvm.amdgcn.s.prefetch.inst.p1",
                [pointer, lines.ir_value()], [], [])

    @flyc.kernel(name=name, known_block_size=(BLOCK_THREADS, 1, 1))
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
        role_mask: fx.Int32,
        execution_tokens: fx.Int32,
    ):
        live_shared = (fx.max(fx.Int32(256), (execution_tokens + 255) // 256 * 256)
                       if const_expr(runtime_extent) else fx.Int32(shared_tokens))
        raw = fx.SharedAllocator(static=True).allocate(arena_bytes)._ptr
        holder[0] = fx.inttoptr(
            fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16),
            fx.Int32(fx.ptrtoint(raw)),
        )
        # Compact single-role grids retain the fused kernel's logical worker IDs.
        # Whole physical clusters stay within one role.
        skip_shared = fx.Int32(shared_workers // cm if selected_roles == 2 else 0)
        bx, by = fx.block_idx.x + skip_shared, fx.block_idx.y
        n_owner = bx % cn
        if bx < shared_workers // cm:
            if (role_mask & (13 if stage_masks else 1)) != 0:
                if const_expr(option["prefetch"]):
                    prefetch_kernel_code(
                        BLOCK_THREADS // 32, prefetch_prologue=prologue_prefetch
                    )

                if const_expr(hidden == 7168 and tokens == 16384):
                    prefetch_shared_g2_at_entry()

                def run_shared(m_begin):
                    if (role_mask & 5) != 0 if stage_masks else True:
                        for panel in range((2 * inter) // (bn * cn)):
                            g1(
                                a2,
                                a1,
                                w1,
                                s1,
                                ws1,
                                ends,
                                ends,
                                s2,
                                ends,
                                live_shared,
                                fx.Int32(2 * inter),
                                fx.Float32(float("inf")),
                                fx.Float32(1),
                                fx.Float32(0),
                                panel * cn + n_owner,
                                live_shared,
                                fx.Int32(0),
                                m_begin,
                                (
                                    (
                                        fx.Int32(panel > 0)
                                        if option["g1_next"]
                                        else fx.Int32(0)
                                    )
                                    | 2
                                ),
                                (
                                    fx.Int32(panel + 1 < (2 * inter) // (bn * cn))
                                    if option["g1_next"]
                                    else fx.Int32(0)
                                ),
                                m_begin,
                                fx.Int32(0),
                            )
                            # The tile body drained its TDM output and scales.
                            # Protect only the LDS read/write handoff. CM1's
                            # matching N multicast already bounds peer drift.
                            fx.rocdl.s_wait_dscnt(0)
                            fx.rocdl.s_barrier_signal(-1)
                            fx.rocdl.s_barrier_wait(-1)
                    fx.rocdl.s_wait_tensorcnt(0)
                    fx.rocdl.s_wait_storecnt(0)
                    fx.gpu.barrier()
                    # Every G1 payload/scales writer has completed at DEV
                    # scope before the cluster handoff. Every G2 A/scale
                    # read uses DEV scope, including fresh input replays.
                    cluster.cluster_barrier()
                    if (role_mask & 9) != 0 if stage_masks else True:
                        if const_expr(hidden == 7168 and shared_tokens // bm == shared_workers // cn and not multi_output):
                            prefetch_shared_g2()
                        if const_expr(hidden == 7168 and tokens == 16384):
                            llvm_dialect.InlineAsmOp(res=None, operands_=[],
                                asm_string=".Lshared4sg2begin:", constraints="~{memory}",
                                has_side_effects=True, is_align_stack=False)
                        for panel in range((hidden + bn * cn - 1) // (bn * cn)):
                            # G2 is CM1/CN1: inactive N owners skip only
                            # their private tile, then join the outer handoff.
                            if panel * cn + n_owner < (hidden + bn - 1) // bn:
                                g2(
                                    output,
                                    a2,
                                    w2,
                                    s2,
                                    ws2,
                                    ends,
                                    ends,
                                    s2,
                                    ends,
                                    live_shared,
                                    fx.Int32(hidden),
                                    fx.Float32(float("inf")),
                                    fx.Float32(1),
                                    fx.Float32(0),
                                    panel * cn + n_owner,
                                    live_shared,
                                    fx.Int32(0),
                                    m_begin + by,
                                    (
                                        (
                                            fx.Int32(panel > 0)
                                            if option["g2_next"]
                                            else fx.Int32(0)
                                        )
                                        | 2
                                    ),
                                    (
                                        fx.Int32(panel + 1 < hidden // (bn * cn))
                                        if option["g2_next"]
                                        else fx.Int32(0)
                                    ),
                                    m_begin,
                                    fx.Int32(0),
                                )
                                # CM1/CN1 G2 needs no inter-WG panel rendezvous.
                                fx.rocdl.s_wait_dscnt(0)
                                fx.rocdl.s_barrier_signal(-1)
                                fx.rocdl.s_barrier_wait(-1)
                    fx.rocdl.s_wait_tensorcnt(0)
                    fx.rocdl.s_wait_storecnt(0)
                    fx.gpu.barrier()
                    cluster.cluster_barrier()

                m_owner = bx // cn
                if const_expr(not runtime_extent and shared_tokens // bm == shared_workers // cn):
                    run_shared(m_owner * cm)
                else:
                    for m_begin in range(
                        m_owner * cm, live_shared // bm, shared_workers // cn * cm
                    ):
                        run_shared(m_begin)
        else:
            if (role_mask & 2) != 0:
                worker = (bx - shared_workers // cm) * cm + by
                sdma(
                    ids,
                    weights,
                    arena,
                    counters,
                    ready,
                    dev_comm,
                    sdma_epoch,
                    state,
                    worker,
                    fx.recast_iter(fx.Int64, holder[0]), execution_tokens,
                )

    compile_hints = {
        "llvm_options": {
            "amdgpu-expert-scheduling-mode": expert_sched,
            "amdgpu-sched-strategy": strategy,
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        }
    }
    if Version(flydsl_version).release >= (0, 5, 5):
        # Keep strict result placement without tying each source to that range.
        # The 0.5.5 default introduces shared-role spills; this restores the
        # validated spill-free register allocation. Older LLVM lacks the option.
        compile_hints["llvm_options"]["amdgpu-strict-pin-tie-src-dst"] = False
    fused_info = {
        "config": "c402_cn8_q2_exact_s292_d268_readyreset_c512_m64",
        "name": name,
        "shared_wg": shared_workers if role_mask & 1 else 0,
        "dispatch_wg": dispatch_workers if role_mask & 2 else 0,
        "grid_wg": grid_workers,
        "role_mask": role_mask,
        "cluster": f"{cn},{cm},1",
        "lds_bytes": arena_bytes,
        "ready_reset_entries": chunks,
        "metadata_ready_producers": 8,
        "sdma_queues": 4,
        "sdma_active_queues": 4 if token_capacity is not None else (2 if dispatch_tokens in (4096, 6144) else 4),
        "token_capacity": token_capacity or dispatch_tokens,
        "execution_tokens": dispatch_tokens,
        "shared_tokens": tokens,
        "local_sdma_completion": True,
        "full_rank_source_lifetime_rendezvous": True,
    }

    @flyc.jit
    def public_launch(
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
            fx.Int32(role_mask), fx.Int32(tokens),
            value_attrs=attrs,
        ).launch(
            grid=(grid_workers // cm, cm),
            block=(BLOCK_THREADS,),
            stream=stream,
        )


    @flyc.jit
    def public_launch_runtime(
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
            fx.Int32(role_mask), execution_tokens,
            value_attrs=attrs,
        ).launch(
            grid=(grid_workers // cm, cm),
            block=(BLOCK_THREADS,),
            stream=stream,
        )

    public_launch = public_launch_runtime if runtime_extent else public_launch

    public_launch.compile_hints.update(compile_hints)
    public_launch.fused_info = dict(fused_info)
    return public_launch
