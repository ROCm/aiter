# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 MXFP8 x MXFP4 MoE stage 1 for prefill (the ``_prefill`` kernel names)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, Float8E4M3FN, T, as_ir_value

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels import buffer_ops, dpp_utils
from aiter.ops.flydsl.kernels.act import (
    SituParams,
    clamp_gate_up,
    gate_up_act,
    silu_mul_batch,
)


def _wait_barrier(vmcnt: int = 63, lgkmcnt: int = 63):
    """s_waitcnt with partial counts right before s_barrier; gpu.barrier() takes no counts."""
    parts = []
    if vmcnt < 63 or lgkmcnt < 63:
        wc = []
        if vmcnt < 63:
            wc.append(f"vmcnt({vmcnt})")
        if lgkmcnt < 63:
            wc.append(f"lgkmcnt({lgkmcnt})")
        parts.append("s_waitcnt " + " ".join(wc))
    parts.append("s_barrier")
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="\n".join(parts),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def _global_ptr(addr_i64, elem_ty, align: int = 4):
    ptr_ty = fx.PointerType.get(elem_ty, fx.AddressSpace.Global, align)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _shared_llvm_ptr(addr_i32):
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 16)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(fx.Uint32(addr_i32))))


def _udiv(x, d):
    return fx.Int32(fx.Uint32(x) // fx.Uint32(d))


@aot_factory("moe_stage1_a8w4_prefill")
@functools.cache
def compile_moe_stage1_a8w4_prefill(
    *,
    model_dim: int,
    tile_m: int,
    waves_per_eu: int,
    out_dtype: str = "bf16",
    act: str = "silu",
    v2_output_layout: bool = False,
):
    """Compile the stage-1 prefill kernel; model_dim (K) picks its K loops."""
    assert tile_m in (64, 128), f"unsupported tile_m={tile_m}"
    assert model_dim % 256 == 0 and model_dim >= 512, f"unsupported K={model_dim}"
    assert out_dtype in ("bf16", "fp8"), f"unsupported out_dtype={out_dtype}"
    assert act in ("silu", "situv2", "swiglu"), f"unsupported act={act}"

    BM = int(tile_m)
    BN = 256
    BK = 128
    BN_OUT = BN // 2  # 128 interleaved gate+up output cols/WG
    NUM_WAVES = 4
    BLOCK_THREADS = NUM_WAVES * 64  # 256

    m_repeat_max = BM // 16  # 8 for BM=128, 4 for BM=64
    num_acc_n = 4  # 64 N-cols/wave = 2 gate+up pairs
    n_pairs = 2
    m_buckets = tuple(range(1, m_repeat_max + 1))

    out_is_bf16 = out_dtype == "bf16"
    k_mult512 = model_dim % 512 == 0
    use_bk256 = BM == 128 and k_mult512
    direct_a_max_m16 = 0 if use_bk256 else 2
    xcd_wave_target = 32 * int(waves_per_eu)

    a_slot_bytes = BM * BK
    a_arena_bytes = 2 * a_slot_bytes  # 32 KB (BM=128) or 16 KB (BM=64)
    use_ring_as = model_dim > 8192
    lds_ascale_offset = a_arena_bytes
    as_ring_slot_bytes = (BM // 32) * 1024
    if use_ring_as:
        ascale_arena_bytes = 2 * as_ring_slot_bytes  # 8 KB (BM=128) / 4 KB (BM=64)
    else:
        ascale_arena_bytes = (BM // 32) * 8192  # 32 KB (BM=128) / 16 KB (BM=64)
    kloop_arena_bytes = a_arena_bytes + ascale_arena_bytes

    if out_is_bf16:
        epi_stride = BN_OUT + 8  # 136 bf16 = 68 dwords (4*68 = 16 mod 64)
        epi_arena_bytes = BM * epi_stride * 2
    else:
        epi_stride = BN_OUT + 4  # 132 f32 -> 0 bank conflicts on ds_write2_b32
        epi_arena_bytes = BM * epi_stride * 4

    main_arena_bytes = ((max(kloop_arena_bytes, epi_arena_bytes) + 127) // 128) * 128
    lds_tid_offset = main_arena_bytes
    lds_total_bytes = ((lds_tid_offset + BM * 4 + 127) // 128) * 128

    N_VMEM_PRO_S2 = n_pairs + 2 * num_acc_n  # 10 (2 BS + 4 B0 + 4 B1)
    N_VMEM_H0_S2 = num_acc_n + n_pairs  # 6  (4 B0_nxt + 2 BS_nxt)
    N_VMEM_H1_S2 = num_acc_n  # 4  (4 B1_nxt)

    bm_shift = 7 if BM == 128 else 6

    kname = (
        f"moe1_a8w4_pf_t{BM}x{BN}x{BK}_{out_dtype}_{act}_w{waves_per_eu}"
        f"{'' if k_mult512 else '_k256'}{'_ras' if use_ring_as else ''}"
        f"{'_v2out' if v2_output_layout else ''}"
    )

    @fx.struct
    class _PrefillSmem:
        raw: fx.Array[fx.Uint8, lds_total_bytes, 16]

    @flyc.kernel(name=kname, known_block_size=[BLOCK_THREADS, 1, 1])
    def moe1_prefill_kernel(
        arg_out: fx.Int64,
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_scale_x: fx.Int64,
        arg_scale_w: fx.Int64,
        arg_sorted_token_ids: fx.Int64,
        arg_expert_ids: fx.Int64,
        arg_num_valid_ids: fx.Int64,
        arg_out_scale_sorted: fx.Int64,
        i32_tokens: fx.Int32,
        i32_inter_dim: fx.Int32,
        i32_k: fx.Int32,
        i32_experts: fx.Int32,
        i32_topk: fx.Int32,
        i32_size_expert_ids: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        f32_situ_linear_beta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
    ):
        lds_ptr = fx.SharedAllocator().allocate(_PrefillSmem).peek().raw.ptr
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds_ptr))
        scale_atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16,
                    16,
                    128,
                    Float8E4M3FN,
                    Float4E2M1FN,
                    opsel_a=osa,
                    opsel_b=osb,
                )
            )
            for osa in range(4)
            for osb in range(4)
        }

        tx = fx.Int32(gpu.thread_id("x"))
        pid = fx.Int32(gpu.block_id("x"))
        wave = fx.Int32(rocdl.readfirstlane(T.i32, as_ir_value(tx >> fx.Int32(6))))
        lane = tx & fx.Int32(63)
        lane_div_16 = lane >> fx.Int32(4)
        lane_mod_16 = lane & fx.Int32(15)

        num_valid_ptr = _global_ptr(arg_num_valid_ids, T.i32, 4)
        num_valid_rows = fx.Int32(
            rocdl.readfirstlane(T.i32, as_ir_value(num_valid_ptr[fx.Int32(0)]))
        )
        total_m_sub = (num_valid_rows + fx.Int32(BM - 1)) >> fx.Int32(bm_shift)
        num_n_blocks = i32_inter_dim >> fx.Int32(7)
        bound = total_m_sub * num_n_blocks

        if fx.Uint32(pid) < fx.Uint32(bound):
            n_grps = _udiv(fx.Int32(xcd_wave_target), num_n_blocks)
            n_grps = (fx.Uint32(n_grps) < fx.Uint32(1)).select(fx.Int32(1), n_grps)
            eff_chunk = n_grps * num_n_blocks
            W_dyn = eff_chunk << fx.Int32(3)
            full_rounds = _udiv(bound, W_dyn)
            full_limit = full_rounds * W_dyn
            rnd = _udiv(pid, W_dyn)
            local = pid - rnd * W_dyn
            xc_f = local & fx.Int32(7)
            in_chunk_f = local >> fx.Int32(3)
            wgid_full = rnd * W_dyn + xc_f * eff_chunk + in_chunk_f
            rem = bound - full_limit
            t_tail = pid - full_limit
            tq = rem >> fx.Int32(3)
            tr = rem & fx.Int32(7)
            xc_t = t_tail & fx.Int32(7)
            in_xc_t = t_tail >> fx.Int32(3)
            clip_t = (fx.Uint32(xc_t) < fx.Uint32(tr)).select(xc_t, tr)
            wgid_tail = full_limit + xc_t * tq + clip_t + in_xc_t
            wgid = (fx.Uint32(pid) < fx.Uint32(full_limit)).select(wgid_full, wgid_tail)
            m_sub = _udiv(wgid, num_n_blocks)
            n_blk = wgid - m_sub * num_n_blocks

            bx_m = m_sub << fx.Int32(bm_shift)

            eids_ptr = _global_ptr(arg_expert_ids, T.i32, 4)
            expert_id = fx.Int32(
                rocdl.readfirstlane(T.i32, as_ir_value(eids_ptr[m_sub]))
            )
            blk_ok = (fx.Uint32(bx_m) < fx.Uint32(num_valid_rows)) & (
                fx.Uint32(expert_id) < fx.Uint32(i32_experts)
            )

            if blk_ok:
                sorted_nbytes = fx.Int64(i32_size_expert_ids) * fx.Int64(BM * 4)
                sorted_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    fx.Int64(arg_sorted_token_ids), num_records_bytes=sorted_nbytes
                )
                row_lo = bx_m + lane
                tid_lo = fx.Int32(
                    buffer_ops.buffer_load(
                        sorted_rsrc, row_lo, vec_width=1, dtype=T.i32
                    )
                )
                tok_lo = tid_lo & fx.Int32(0xFFFFFF)
                slot_lo = fx.Int32(fx.Uint32(tid_lo) >> fx.Uint32(24))
                valid_lo = (
                    (fx.Uint32(row_lo) < fx.Uint32(num_valid_rows))
                    & (fx.Uint32(tok_lo) < fx.Uint32(i32_tokens))
                    & (fx.Uint32(slot_lo) < fx.Uint32(i32_topk))
                )
                t_safe_lo = valid_lo.select(tok_lo, fx.Int32(0))
                ballot_lo = fx.Uint64(rocdl.ballot(T.i64, as_ir_value(valid_lo)))

                if const_expr(BM == 128):
                    row_hi = bx_m + fx.Int32(64) + lane
                    tid_hi = fx.Int32(
                        buffer_ops.buffer_load(
                            sorted_rsrc, row_hi, vec_width=1, dtype=T.i32
                        )
                    )
                    tok_hi = tid_hi & fx.Int32(0xFFFFFF)
                    slot_hi = fx.Int32(fx.Uint32(tid_hi) >> fx.Uint32(24))
                    valid_hi = (
                        (fx.Uint32(row_hi) < fx.Uint32(num_valid_rows))
                        & (fx.Uint32(tok_hi) < fx.Uint32(i32_tokens))
                        & (fx.Uint32(slot_hi) < fx.Uint32(i32_topk))
                    )
                    t_safe_hi = valid_hi.select(tok_hi, fx.Int32(0))
                    ballot_hi = fx.Uint64(rocdl.ballot(T.i64, as_ir_value(valid_hi)))
                    any_valid = (ballot_lo | ballot_hi) != fx.Uint64(0)
                else:
                    t_safe_hi = t_safe_lo
                    ballot_hi = fx.Uint64(0)
                    any_valid = ballot_lo != fx.Uint64(0)

                if any_valid:
                    lds_tid_ptr = fx.recast_iter(
                        fx.Int32, lds_ptr + fx.Int64(lds_tid_offset)
                    )
                    if wave == fx.Int32(0):
                        fx.ptr_store(
                            fx.Vector.from_elements([tid_lo], fx.Int32),
                            lds_tid_ptr + fx.Int32(lane),
                        )
                        if const_expr(BM == 128):
                            fx.ptr_store(
                                fx.Vector.from_elements([tid_hi], fx.Int32),
                                lds_tid_ptr + fx.Int32(fx.Int32(64) + lane),
                            )

                    x_nbytes = fx.Int64(i32_tokens) * fx.Int64(i32_k)
                    x_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        fx.Int64(arg_x), num_records_bytes=x_nbytes
                    )

                    per_expert_w_bytes = fx.Int64(i32_inter_dim) * fx.Int64(i32_k)
                    w_base_e = (
                        fx.Int64(arg_w) + fx.Int64(expert_id) * per_expert_w_bytes
                    )
                    w_rsrc_e = buffer_ops.create_buffer_resource_from_addr(
                        w_base_e, num_records_bytes=per_expert_w_bytes
                    )

                    c_k1 = ((i32_k >> fx.Int32(5)) + fx.Int32(7)) >> fx.Int32(3)
                    scale_k_stride_bytes = c_k1 << fx.Int32(8)

                    sorted_m_total = i32_size_expert_ids * fx.Int32(BM)
                    a_scale_rows = (sorted_m_total + fx.Int32(31)) & fx.Int32(-32)
                    sx_nbytes = fx.Int64(a_scale_rows) * fx.Int64(c_k1 << fx.Int32(3))
                    sx_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        fx.Int64(arg_scale_x), num_records_bytes=sx_nbytes
                    )

                    per_expert_sw_bytes = fx.Int64(
                        i32_inter_dim >> fx.Int32(4)
                    ) * fx.Int64(scale_k_stride_bytes)
                    sw_base_e = (
                        fx.Int64(arg_scale_w)
                        + fx.Int64(expert_id) * per_expert_sw_bytes
                    )
                    sw_rsrc_e = buffer_ops.create_buffer_resource_from_addr(
                        sw_base_e, num_records_bytes=per_expert_sw_bytes
                    )

                    b_n_stride_bytes = i32_k << fx.Int32(3)
                    b_n0_wave = n_blk * fx.Int32(16) + wave * fx.Int32(num_acc_n)
                    s_b_base = [
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                as_ir_value(
                                    (b_n0_wave + fx.Int32(ni)) * b_n_stride_bytes
                                ),
                            )
                        )
                        for ni in range_constexpr(num_acc_n)
                    ]

                    bs_n0_wave = n_blk * fx.Int32(8) + wave * fx.Int32(n_pairs)
                    s_bs_base = [
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                as_ir_value(
                                    (bs_n0_wave + fx.Int32(np)) * scale_k_stride_bytes
                                ),
                            )
                        )
                        for np in range_constexpr(n_pairs)
                    ]

                    a_mni0 = bx_m >> fx.Int32(5)
                    s_as_base_all = [
                        fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                as_ir_value(
                                    (a_mni0 + fx.Int32(mp)) * scale_k_stride_bytes
                                ),
                            )
                        )
                        for mp in range_constexpr(BM // 32)
                    ]

                    v_lane4 = lane << fx.Int32(2)
                    k256_tiles = i32_k >> fx.Int32(8)
                    k128_tiles = i32_k >> fx.Int32(7)

                    swiglu_neg_limit = -f32_swiglu_limit
                    act_params = SituParams(
                        f32_situ_beta,
                        f32_situ_beta_rcp,
                        f32_situ_linear_beta,
                        f32_situ_linear_beta_rcp,
                        swiglu_neg_limit,
                    )
                    out_col_base = n_blk * fx.Int32(BN_OUT)
                    wave_col_base = wave * fx.Int32(32) + lane_mod_16

                    def activate_v4(g_v4, u_v4):
                        gs = [g_v4[i] for i in range_constexpr(4)]
                        us = [u_v4[i] for i in range_constexpr(4)]
                        if const_expr(act == "silu"):
                            c_gs = []
                            c_us = []
                            for i in range_constexpr(4):
                                cg, cu = clamp_gate_up(gs[i], us[i], swiglu_neg_limit)
                                c_gs.append(cg)
                                c_us.append(cu)
                            return silu_mul_batch(c_gs, c_us)
                        return gate_up_act(act, gs, us, act_params)

                    def emit_epilogue(acc, active_m16: int):
                        active_rows = active_m16 * 16
                        gpu.barrier()

                        if const_expr(out_is_bf16):
                            lds_bf16 = fx.recast_iter(fx.BFloat16, lds_ptr)
                            lds_i32 = fx.recast_iter(fx.Int32, lds_ptr)
                            is_odd_l = (lane_mod_16 & fx.Int32(1)) != fx.Int32(0)
                            col_dw = (
                                (wave << fx.Int32(4))
                                + ((lane_mod_16 & fx.Int32(1)) << fx.Int32(3))
                                + (lane_mod_16 >> fx.Int32(1))
                            )
                            for mi in range_constexpr(active_m16):
                                row0 = fx.Int32(mi * 16) + (lane_div_16 << fx.Int32(2))
                                res0 = activate_v4(
                                    fx.Vector(acc[mi][0].load()),
                                    fx.Vector(acc[mi][1].load()),
                                )
                                res1 = activate_v4(
                                    fx.Vector(acc[mi][2].load()),
                                    fx.Vector(acc[mi][3].load()),
                                )
                                for ii in range_constexpr(4):
                                    v0 = res0[ii]
                                    v1 = res1[ii]
                                    v0_i = v0.bitcast(fx.Int32)
                                    v1_i = v1.bitcast(fx.Int32)
                                    v0_p = fx.Int32(
                                        dpp_utils.update_dpp_i32(
                                            as_ir_value(v0_i),
                                            as_ir_value(v0_i),
                                            0xB1,
                                            0xF,
                                            0xF,
                                            True,
                                        )
                                    ).bitcast(fx.Float32)
                                    v1_p = fx.Int32(
                                        dpp_utils.update_dpp_i32(
                                            as_ir_value(v1_i),
                                            as_ir_value(v1_i),
                                            0xB1,
                                            0xF,
                                            0xF,
                                            True,
                                        )
                                    ).bitcast(fx.Float32)
                                    pk_lo = is_odd_l.select(v1_p, v0)
                                    pk_hi = is_odd_l.select(v1, v0_p)
                                    pk32 = fx.Int32(
                                        rocdl.cvt_pk_bf16_f32(
                                            as_ir_value(pk_lo),
                                            as_ir_value(pk_hi),
                                        )
                                    )
                                    r_epi = row0 + fx.Int32(ii)
                                    idx_dw = r_epi * fx.Int32(epi_stride // 2) + col_dw
                                    fx.ptr_store(
                                        fx.Vector.from_elements([pk32], fx.Int32),
                                        lds_i32 + idx_dw,
                                    )
                                    rocdl.sched_barrier(0)

                            gpu.barrier()

                            nlane = 16  # 16 threads/row x 8 bf16 (16B) = 256B/row
                            mlane = BLOCK_THREADS // nlane  # 16 rows/pass
                            m_lane = tx >> fx.Int32(4)
                            n_lane = tx & fx.Int32(15)
                            col_in_tile = n_lane << fx.Int32(3)
                            vec8_bf16_ty = fx.Vector.make_type(8, fx.BFloat16)

                            m_reps_epi = (active_rows + mlane - 1) // mlane
                            for mr in range_constexpr(m_reps_epi):
                                row_local = fx.Int32(mr * mlane) + m_lane
                                row_global = bx_m + row_local

                                @flyc.jit
                                def _bf16_store_row(
                                    row_local=row_local,
                                    row_global=row_global,
                                    col_in_tile=col_in_tile,
                                    lds_bf16=lds_bf16,
                                ):
                                    in_active = fx.Uint32(row_local) < fx.Uint32(
                                        active_rows
                                    )
                                    if in_active:
                                        fused_i = fx.Int32(
                                            fx.ptr_load(
                                                lds_tid_ptr + row_local
                                            ).ir_value()
                                        )
                                        t_id = fused_i & fx.Int32(0xFFFFFF)
                                        s_id = fx.Int32(
                                            fx.Uint32(fused_i) >> fx.Uint32(24)
                                        )
                                        row_ok = (
                                            (
                                                fx.Uint32(row_global)
                                                < fx.Uint32(num_valid_rows)
                                            )
                                            & (fx.Uint32(t_id) < fx.Uint32(i32_tokens))
                                            & (fx.Uint32(s_id) < fx.Uint32(i32_topk))
                                        )
                                        if row_ok:
                                            ts_idx = fx.Int64(t_id) * fx.Int64(
                                                i32_topk
                                            ) + fx.Int64(s_id)
                                            byte_off = (
                                                ts_idx * fx.Int64(i32_inter_dim)
                                                + fx.Int64(out_col_base + col_in_tile)
                                            ) * fx.Int64(2)
                                            lds_idx = (
                                                row_local * fx.Int32(epi_stride)
                                                + col_in_tile
                                            )
                                            v8 = fx.ptr_load(
                                                lds_bf16 + lds_idx,
                                                result_type=vec8_bf16_ty,
                                            )
                                            dst_ptr = _global_ptr(
                                                fx.Int64(arg_out) + byte_off,
                                                T.bf16,
                                                16,
                                            )
                                            fx.generic_store(
                                                dst_ptr, v8, nontemporal=True
                                            )

                                _bf16_store_row()
                        else:
                            lds_f32 = fx.recast_iter(fx.Float32, lds_ptr)
                            rows_per_pass = active_rows
                            epi_passes_loc = (
                                active_rows + rows_per_pass - 1
                            ) // rows_per_pass
                            mi_per_pass = rows_per_pass // 16

                            # e_vec=16: 8 threads/row x 16B = 128B/row, 32 rows/pass, 1 DPP op!
                            nlane = 8
                            mlane = BLOCK_THREADS // nlane  # 32
                            m_lane = tx >> fx.Int32(3)
                            n_lane = tx & fx.Int32(7)
                            is_scale_writer = (n_lane & fx.Int32(1)) == fx.Int32(0)
                            col_in_tile = n_lane << fx.Int32(4)
                            col_global = out_col_base + col_in_tile

                            sorted_scale_cols = (
                                (i32_inter_dim >> fx.Int32(5)) + fx.Int32(7)
                            ) & fx.Int32(-8)
                            n32_sort = sorted_scale_cols << fx.Int32(5)
                            sort_rows_tot = i32_size_expert_ids * fx.Int32(BM)
                            sort_pad_rows = (sort_rows_tot + fx.Int32(255)) & fx.Int32(
                                -256
                            )
                            sort_scale_nbytes = fx.Int64(sort_pad_rows) * fx.Int64(
                                sorted_scale_cols
                            )
                            sorted_scale_rsrc = (
                                buffer_ops.create_buffer_resource_from_addr(
                                    fx.Int64(arg_out_scale_sorted),
                                    num_records_bytes=sort_scale_nbytes,
                                )
                            )
                            col_s = col_global >> fx.Int32(5)
                            d3 = col_s >> fx.Int32(3)
                            d4 = (col_s >> fx.Int32(2)) & fx.Int32(1)
                            d5 = col_s & fx.Int32(3)
                            scale_col_off = (
                                (d3 << fx.Int32(8))
                                + (d5 << fx.Int32(6))
                                + (d4 << fx.Int32(1))
                            )
                            vec4_f32_ty = fx.Vector.make_type(4, fx.Float32)

                            for ep in range_constexpr(epi_passes_loc):
                                if const_expr(ep > 0):
                                    gpu.barrier()
                                for mi_loc in range_constexpr(mi_per_pass):
                                    mi = ep * mi_per_pass + mi_loc
                                    if const_expr(mi < active_m16):
                                        row0 = fx.Int32(mi_loc * 16) + (
                                            lane_div_16 << fx.Int32(2)
                                        )
                                        for np in range_constexpr(n_pairs):
                                            g_v4 = fx.Vector(acc[mi][2 * np].load())
                                            u_v4 = fx.Vector(acc[mi][2 * np + 1].load())
                                            res = activate_v4(g_v4, u_v4)
                                            col_l = wave_col_base + fx.Int32(np * 16)
                                            for ii in range_constexpr(4):
                                                r_e = row0 + fx.Int32(ii)
                                                idx = r_e * fx.Int32(epi_stride) + col_l
                                                fx.ptr_store(
                                                    fx.Vector.from_elements(
                                                        [res[ii]], fx.Float32
                                                    ),
                                                    lds_f32 + fx.Int32(idx),
                                                )
                                gpu.barrier()

                                m_reps_pass = (rows_per_pass + mlane - 1) // mlane
                                for mr in range_constexpr(m_reps_pass):
                                    row_in_pass = fx.Int32(mr * mlane) + m_lane
                                    row_local = (
                                        fx.Int32(ep * rows_per_pass) + row_in_pass
                                    )
                                    row_global = bx_m + row_local

                                    @flyc.jit
                                    def _fp8_store_row(
                                        row_in_pass=row_in_pass,
                                        row_local=row_local,
                                        row_global=row_global,
                                        col_in_tile=col_in_tile,
                                        is_scale_writer=is_scale_writer,
                                        scale_col_off=scale_col_off,
                                        n32_sort=n32_sort,
                                        sorted_scale_rsrc=sorted_scale_rsrc,
                                        lds_f32=lds_f32,
                                    ):
                                        in_active = (
                                            fx.Uint32(row_in_pass)
                                            < fx.Uint32(rows_per_pass)
                                        ) & (
                                            fx.Uint32(row_local)
                                            < fx.Uint32(active_rows)
                                        )
                                        if in_active:
                                            fused_i = fx.Int32(
                                                fx.ptr_load(
                                                    lds_tid_ptr + row_local
                                                ).ir_value()
                                            )
                                            t_id = fused_i & fx.Int32(0xFFFFFF)
                                            s_id = fx.Int32(
                                                fx.Uint32(fused_i) >> fx.Uint32(24)
                                            )
                                            row_ok = (
                                                (
                                                    fx.Uint32(row_global)
                                                    < fx.Uint32(num_valid_rows)
                                                )
                                                & (
                                                    fx.Uint32(t_id)
                                                    < fx.Uint32(i32_tokens)
                                                )
                                                & (
                                                    fx.Uint32(s_id)
                                                    < fx.Uint32(i32_topk)
                                                )
                                            )
                                            if row_ok:
                                                if const_expr(v2_output_layout):
                                                    payload_row = fx.Int64(row_global)
                                                else:
                                                    payload_row = fx.Int64(
                                                        t_id
                                                    ) * fx.Int64(i32_topk) + fx.Int64(
                                                        s_id
                                                    )
                                                byte_off = payload_row * fx.Int64(
                                                    i32_inter_dim
                                                ) + fx.Int64(out_col_base + col_in_tile)
                                                lds_idx0 = (
                                                    row_in_pass * fx.Int32(epi_stride)
                                                    + col_in_tile
                                                )
                                                v03 = fx.Vector(
                                                    fx.ptr_load(
                                                        lds_f32 + lds_idx0,
                                                        result_type=vec4_f32_ty,
                                                    )
                                                )
                                                v47 = fx.Vector(
                                                    fx.ptr_load(
                                                        lds_f32
                                                        + (lds_idx0 + fx.Int32(4)),
                                                        result_type=vec4_f32_ty,
                                                    )
                                                )
                                                v8b = fx.Vector(
                                                    fx.ptr_load(
                                                        lds_f32
                                                        + (lds_idx0 + fx.Int32(8)),
                                                        result_type=vec4_f32_ty,
                                                    )
                                                )
                                                vcf = fx.Vector(
                                                    fx.ptr_load(
                                                        lds_f32
                                                        + (lds_idx0 + fx.Int32(12)),
                                                        result_type=vec4_f32_ty,
                                                    )
                                                )
                                                vals = [
                                                    v03[0],
                                                    v03[1],
                                                    v03[2],
                                                    v03[3],
                                                    v47[0],
                                                    v47[1],
                                                    v47[2],
                                                    v47[3],
                                                    v8b[0],
                                                    v8b[1],
                                                    v8b[2],
                                                    v8b[3],
                                                    vcf[0],
                                                    vcf[1],
                                                    vcf[2],
                                                    vcf[3],
                                                ]
                                                lmax = fx.math.absf(vals[0])
                                                for vi in range_constexpr(1, 16):
                                                    lmax = fx.maximumf(
                                                        lmax, fx.math.absf(vals[vi])
                                                    )
                                                lm_i = lmax.bitcast(fx.Int32)
                                                sw1 = fx.Int32(
                                                    dpp_utils.update_dpp_i32(
                                                        as_ir_value(lm_i),
                                                        as_ir_value(lm_i),
                                                        0xB1,
                                                        0xF,
                                                        0xF,
                                                        True,
                                                    )
                                                )
                                                lmax = fx.maximumf(
                                                    lmax, sw1.bitcast(fx.Float32)
                                                )

                                                max_u32 = lmax.bitcast(fx.Uint32)
                                                max_rnd = (
                                                    max_u32 + fx.Uint32(0x400000)
                                                ) & fx.Uint32(0xFF800000)
                                                exp_field = fx.Int32(
                                                    max_rnd >> fx.Uint32(23)
                                                )
                                                e8m0_biased = fx.max(
                                                    exp_field - fx.Int32(8),
                                                    fx.Int32(0),
                                                )
                                                quant_exp = fx.Int32(254) - e8m0_biased
                                                quant_scale = (
                                                    quant_exp << fx.Int32(23)
                                                ).bitcast(fx.Float32)

                                                svals = [
                                                    vals[vi] * quant_scale
                                                    for vi in range_constexpr(16)
                                                ]
                                                c0 = fx.Int32(0)
                                                pks = []
                                                for gi in range_constexpr(4):
                                                    p = rocdl.cvt_pk_fp8_f32(
                                                        T.i32,
                                                        as_ir_value(svals[4 * gi]),
                                                        as_ir_value(svals[4 * gi + 1]),
                                                        as_ir_value(c0),
                                                        0,
                                                    )
                                                    p = rocdl.cvt_pk_fp8_f32(
                                                        T.i32,
                                                        as_ir_value(svals[4 * gi + 2]),
                                                        as_ir_value(svals[4 * gi + 3]),
                                                        p,
                                                        1,
                                                    )
                                                    pks.append(fx.Int32(p))
                                                pk_v4 = fx.Vector.from_elements(
                                                    pks, fx.Int32
                                                )
                                                dst_ptr = _global_ptr(
                                                    fx.Int64(arg_out) + byte_off,
                                                    T.i32,
                                                    16,
                                                )
                                                fx.generic_store(
                                                    dst_ptr, pk_v4, nontemporal=True
                                                )

                                                if is_scale_writer:
                                                    d0 = row_global >> fx.Int32(5)
                                                    d1 = (
                                                        row_global >> fx.Int32(4)
                                                    ) & fx.Int32(1)
                                                    d2 = row_global & fx.Int32(15)
                                                    s_off = (
                                                        d0 * n32_sort
                                                        + scale_col_off
                                                        + (d2 << fx.Int32(2))
                                                        + d1
                                                    )
                                                    buffer_ops.buffer_store(
                                                        fx.Int8(e8m0_biased),
                                                        sorted_scale_rsrc,
                                                        s_off,
                                                        offset_is_bytes=True,
                                                    )

                                    _fp8_store_row()

                    def make_ascale_lds_helpers(active_m_pairs: int):
                        lds_as_i32 = fx.recast_iter(
                            fx.Int32, lds_ptr + fx.Int64(lds_ascale_offset)
                        )
                        s_as_base_w = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                as_ir_value((a_mni0 + wave) * scale_k_stride_bytes),
                            )
                        )
                        n_as_1k = (k256_tiles + fx.Int32(3)) >> fx.Int32(2)
                        lane_b16 = lane << fx.Int32(4)

                        def preload_as():
                            if const_expr(use_ring_as):

                                @flyc.jit
                                def _ring_pro(
                                    s_as_base_w=s_as_base_w, lane_b16=lane_b16
                                ):
                                    if wave < fx.Int32(active_m_pairs):
                                        dst_as = _shared_llvm_ptr(
                                            lds_base_i32
                                            + fx.Int32(lds_ascale_offset)
                                            + (wave << fx.Int32(10))
                                        )
                                        rocdl.raw_ptr_buffer_load_lds(
                                            sx_rsrc,
                                            dst_as,
                                            fx.Int32(16),
                                            lane_b16,
                                            s_as_base_w,
                                            fx.Int32(0),
                                            fx.Int32(0),
                                        )

                                _ring_pro()
                            else:

                                @flyc.jit
                                def _preload_all(
                                    s_as_base_w=s_as_base_w,
                                    n_as_1k=n_as_1k,
                                    lane_b16=lane_b16,
                                ):
                                    if wave < fx.Int32(active_m_pairs):
                                        for c1k in range(
                                            fx.Int32(0), n_as_1k, fx.Int32(1)
                                        ):
                                            dst_as = _shared_llvm_ptr(
                                                lds_base_i32
                                                + fx.Int32(lds_ascale_offset)
                                                + (wave << fx.Int32(13))
                                                + (c1k << fx.Int32(10))
                                            )
                                            rocdl.raw_ptr_buffer_load_lds(
                                                sx_rsrc,
                                                dst_as,
                                                fx.Int32(16),
                                                lane_b16,
                                                s_as_base_w + (c1k << fx.Int32(10)),
                                                fx.Int32(0),
                                                fx.Int32(0),
                                            )

                                _preload_all()

                        def maybe_next_ring(kt256_idx):
                            @flyc.jit
                            def _maybe_as(
                                kt256_idx=kt256_idx,
                                s_as_base_w=s_as_base_w,
                                lane_b16=lane_b16,
                            ):
                                need = (
                                    ((kt256_idx & fx.Int32(3)) == fx.Int32(0))
                                    & ((kt256_idx + fx.Int32(4)) < k256_tiles)
                                    & (wave < fx.Int32(active_m_pairs))
                                )
                                if need:
                                    c1k_nxt = (kt256_idx >> fx.Int32(2)) + fx.Int32(1)
                                    sc_nxt = c1k_nxt & fx.Int32(1)
                                    dst_as = _shared_llvm_ptr(
                                        lds_base_i32
                                        + fx.Int32(lds_ascale_offset)
                                        + sc_nxt * fx.Int32(as_ring_slot_bytes)
                                        + (wave << fx.Int32(10))
                                    )
                                    rocdl.raw_ptr_buffer_load_lds(
                                        sx_rsrc,
                                        dst_as,
                                        fx.Int32(16),
                                        lane_b16,
                                        s_as_base_w + (c1k_nxt << fx.Int32(10)),
                                        fx.Int32(0),
                                        fx.Int32(0),
                                    )

                            _maybe_as()

                        def read_as(kt256_idx, dst):
                            if const_expr(use_ring_as):
                                sc_cur = (kt256_idx >> fx.Int32(2)) & fx.Int32(1)
                                t_in = kt256_idx & fx.Int32(3)
                                k_as_dw = (
                                    sc_cur * fx.Int32(as_ring_slot_bytes // 4)
                                    + (t_in << fx.Int32(6))
                                    + lane
                                )
                                mp_stride_dw = 256
                            else:
                                k_as_dw = (kt256_idx << fx.Int32(6)) + lane
                                mp_stride_dw = 2048
                            for mp in range_constexpr(active_m_pairs):
                                v = fx.ptr_load(
                                    lds_as_i32 + (fx.Int32(mp * mp_stride_dw) + k_as_dw)
                                ).ir_value()
                                dst[mp].store(
                                    fx.Vector.from_elements([fx.Int32(v)], fx.Int32)
                                )

                        return preload_as, maybe_next_ring, read_as

                    def emit_direct_kloop_and_epilogue(active_m16: int):
                        active_m_pairs = (active_m16 + 1) // 2
                        use_4stage = k_mult512 and (
                            active_m16 <= (1 if waves_per_eu >= 3 else 2)
                        )
                        B_STAGES = 4 if use_4stage else 2
                        AS_STAGES = 2 if use_4stage else 1
                        BS_STAGES = 2 if use_4stage else 1
                        b_cm = 2 if active_m16 < m_repeat_max else 0

                        a_col_dw = lane_div_16 << fx.Int32(2)
                        k_dw = i32_k >> fx.Int32(2)
                        a_voff_dw = []
                        for mi in range_constexpr(active_m16):
                            src_lane = fx.Int32(mi * 16) + lane_mod_16
                            t_row = fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    as_ir_value(src_lane << fx.Int32(2)),
                                    as_ir_value(t_safe_lo),
                                )
                            )
                            a_voff_dw.append(t_row * k_dw + a_col_dw)

                        i32x4_layout = fx.make_layout(4, 1)
                        i32x8_layout = fx.make_layout(8, 1)
                        f32x4_layout = fx.make_layout(4, 1)

                        acc = [
                            [
                                fx.make_rmem_tensor(f32x4_layout, fx.Float32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(active_m16)
                        ]
                        zero_v4 = fx.full(4, 0.0, fx.Float32)
                        for mi in range_constexpr(active_m16):
                            for ni in range_constexpr(num_acc_n):
                                acc[mi][ni].store(zero_v4)

                        a_ring = [
                            [
                                fx.make_rmem_tensor(i32x8_layout, fx.Int32)
                                for _ in range(active_m16)
                            ]
                            for _ in range(B_STAGES)
                        ]
                        b_ring = [
                            [
                                fx.make_rmem_tensor(i32x4_layout, fx.Int32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(B_STAGES)
                        ]
                        as_ring = [
                            [
                                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                                for _ in range(active_m_pairs)
                            ]
                            for _ in range(AS_STAGES)
                        ]
                        bs_ring = [
                            [
                                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                                for _ in range(n_pairs)
                            ]
                            for _ in range(BS_STAGES)
                        ]

                        def load_a_stage(st: int, k128_idx):
                            soff_lo = k128_idx << fx.Int32(7)
                            soff_hi = soff_lo + fx.Int32(64)
                            for mi in range_constexpr(active_m16):
                                lo = fx.Vector(
                                    buffer_ops.buffer_load(
                                        x_rsrc,
                                        a_voff_dw[mi],
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=0,
                                        soffset_bytes=soff_lo,
                                    )
                                )
                                hi = fx.Vector(
                                    buffer_ops.buffer_load(
                                        x_rsrc,
                                        a_voff_dw[mi],
                                        vec_width=4,
                                        dtype=T.i32,
                                        cache_modifier=0,
                                        soffset_bytes=soff_hi,
                                    )
                                )
                                a_ring[st][mi].store(
                                    lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7])
                                )

                        def load_b_stage(st: int, k128_idx):
                            k_b_off = k128_idx << fx.Int32(10)
                            for ni in range_constexpr(num_acc_n):
                                v = buffer_ops.buffer_load(
                                    w_rsrc_e,
                                    v_lane4,
                                    vec_width=4,
                                    dtype=T.i32,
                                    cache_modifier=b_cm,
                                    soffset_bytes=s_b_base[ni] + k_b_off,
                                )
                                b_ring[st][ni].store(fx.Vector(v))

                        def load_sc_stage(sc_st: int, kt256_idx):
                            soff = kt256_idx << fx.Int32(8)
                            for mp in range_constexpr(active_m_pairs):
                                va = buffer_ops.buffer_load(
                                    sx_rsrc,
                                    lane,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=0,
                                    soffset_bytes=s_as_base_all[mp] + soff,
                                )
                                as_ring[sc_st][mp].store(
                                    fx.Vector.from_elements([fx.Int32(va)], fx.Int32)
                                )
                            for np in range_constexpr(n_pairs):
                                vb = buffer_ops.buffer_load(
                                    sw_rsrc_e,
                                    lane,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=0,
                                    soffset_bytes=s_bs_base[np] + soff,
                                )
                                bs_ring[sc_st][np].store(
                                    fx.Vector.from_elements([fx.Int32(vb)], fx.Int32)
                                )

                        for s in range_constexpr(B_STAGES):
                            if const_expr((s & 1) == 0):
                                load_sc_stage(s >> 1, fx.Int32(s >> 1))
                            load_a_stage(s, fx.Int32(s))
                            load_b_stage(s, fx.Int32(s))
                            rocdl.sched_barrier(0)

                        def direct_step(s: int, k128_cur, *, reload: bool):
                            kh = s & 1
                            sc_st = s >> 1
                            rocdl.sched_barrier(0)
                            rocdl.s_setprio(1)
                            for ni in range_constexpr(num_acc_n):
                                sb = bs_ring[sc_st][ni // 2].load()[0]
                                opsel_b = kh * 2 + (ni % 2)
                                for mi in range_constexpr(active_m16):
                                    sa = as_ring[sc_st][mi // 2].load()[0]
                                    opsel_a = kh * 2 + (mi % 2)
                                    fx.gemm(
                                        scale_atoms[(opsel_a, opsel_b)],
                                        acc[mi][ni],
                                        a_ring[s][mi],
                                        b_ring[s][ni],
                                        acc[mi][ni],
                                        scale_a=sa,
                                        scale_b=sb,
                                    )
                            rocdl.s_setprio(0)
                            rocdl.sched_barrier(0)
                            if const_expr(reload):
                                k_nxt = k128_cur + fx.Int32(B_STAGES)
                                if const_expr(kh == 1):
                                    load_sc_stage(
                                        sc_st,
                                        (k128_cur >> fx.Int32(1))
                                        + fx.Int32(B_STAGES // 2),
                                    )
                                load_a_stage(s, k_nxt)
                                load_b_stage(s, k_nxt)
                                rocdl.sched_barrier(0)

                        @flyc.jit
                        def _direct_loop():
                            for k_base in range(
                                fx.Int32(0),
                                k128_tiles - fx.Int32(B_STAGES),
                                fx.Int32(B_STAGES),
                            ):
                                for s in range_constexpr(B_STAGES):
                                    direct_step(s, k_base + fx.Int32(s), reload=True)

                        _direct_loop()
                        k_tail = k128_tiles - fx.Int32(B_STAGES)
                        for s in range_constexpr(B_STAGES):
                            direct_step(s, k_tail + fx.Int32(s), reload=False)

                        emit_epilogue(acc, active_m16)

                    def emit_lds_bk128_kloop_and_epilogue(active_m16: int):
                        active_m_pairs = (active_m16 + 1) // 2
                        half_mp_dma = active_m16 == 1
                        b_cm = 2 if active_m16 < m_repeat_max else 0

                        dma_row_in_32 = (wave << fx.Int32(3)) + (lane >> fx.Int32(3))
                        dma_col_blk = lane & fx.Int32(7)
                        dma_swz = (
                            (dma_row_in_32 & fx.Int32(15)) >> fx.Int32(1)
                        ) & fx.Int32(7)
                        dma_src_col = (dma_col_blk ^ dma_swz) << fx.Int32(4)

                        x_voff = []
                        for mp in range_constexpr(active_m_pairs):
                            if const_expr(mp < 2):
                                src_lane = fx.Int32(mp * 32) + dma_row_in_32
                                t_row = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        as_ir_value(src_lane << fx.Int32(2)),
                                        as_ir_value(t_safe_lo),
                                    )
                                )
                            else:
                                src_lane = fx.Int32((mp - 2) * 32) + dma_row_in_32
                                t_row = fx.Int32(
                                    rocdl.ds_bpermute(
                                        T.i32,
                                        as_ir_value(src_lane << fx.Int32(2)),
                                        as_ir_value(t_safe_hi),
                                    )
                                )
                            x_voff.append(t_row * i32_k + dma_src_col)

                        lds_dma_ptrs = [
                            [
                                _shared_llvm_ptr(
                                    lds_base_i32
                                    + fx.Int32(slot * a_slot_bytes + mp * 4096)
                                    + (wave << fx.Int32(10))
                                )
                                for mp in range_constexpr(active_m_pairs)
                            ]
                            for slot in range_constexpr(2)
                        ]

                        a_rd_swz = (lane_mod_16 >> fx.Int32(1)) & fx.Int32(7)
                        a_rd_lo = (lane_mod_16 << fx.Int32(7)) + (
                            (lane_div_16 ^ a_rd_swz) << fx.Int32(4)
                        )
                        a_rd_hi = (lane_mod_16 << fx.Int32(7)) + (
                            ((lane_div_16 + fx.Int32(4)) ^ a_rd_swz) << fx.Int32(4)
                        )
                        lds_u8 = fx.recast_iter(fx.Uint8, lds_ptr)
                        i32x4_ty = fx.Vector.make_type(4, fx.Int32)

                        i32x4_layout = fx.make_layout(4, 1)
                        i32x8_layout = fx.make_layout(8, 1)
                        f32x4_layout = fx.make_layout(4, 1)

                        acc = [
                            [
                                fx.make_rmem_tensor(f32x4_layout, fx.Float32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(active_m16)
                        ]
                        zero_v4 = fx.full(4, 0.0, fx.Float32)
                        for mi in range_constexpr(active_m16):
                            for ni in range_constexpr(num_acc_n):
                                acc[mi][ni].store(zero_v4)

                        a_cur = [
                            fx.make_rmem_tensor(i32x8_layout, fx.Int32)
                            for _ in range(active_m16)
                        ]
                        as_cur = [
                            fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                            for _ in range(active_m_pairs)
                        ]
                        b_buf = [
                            [
                                fx.make_rmem_tensor(i32x4_layout, fx.Int32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(2)
                        ]
                        bs_cur = [
                            fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                            for _ in range(n_pairs)
                        ]
                        bs_nxt = [
                            fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                            for _ in range(n_pairs)
                        ]

                        preload_as, maybe_next_ring, read_as = make_ascale_lds_helpers(
                            active_m_pairs
                        )

                        def issue_a_dma(slot: int, k128_byte_off):
                            s_k = fx.Int32(k128_byte_off)
                            if const_expr(half_mp_dma):

                                @flyc.jit
                                def _dma_w01(s_k=s_k):
                                    if wave < fx.Int32(2):
                                        rocdl.raw_ptr_buffer_load_lds(
                                            x_rsrc,
                                            lds_dma_ptrs[slot][0],
                                            fx.Int32(16),
                                            x_voff[0],
                                            s_k,
                                            fx.Int32(0),
                                            fx.Int32(0),
                                        )

                                _dma_w01()
                            else:
                                for mp in range_constexpr(active_m_pairs):
                                    rocdl.raw_ptr_buffer_load_lds(
                                        x_rsrc,
                                        lds_dma_ptrs[slot][mp],
                                        fx.Int32(16),
                                        x_voff[mp],
                                        s_k,
                                        fx.Int32(0),
                                        fx.Int32(0),
                                    )

                        def load_all_a_from_lds(slot: int):
                            for mi in range_constexpr(active_m16):
                                base_c = slot * a_slot_bytes + mi * 2048
                                lo = fx.Vector(
                                    fx.ptr_load(
                                        lds_u8 + fx.Int64(a_rd_lo + fx.Int32(base_c)),
                                        result_type=i32x4_ty,
                                    )
                                )
                                hi = fx.Vector(
                                    fx.ptr_load(
                                        lds_u8 + fx.Int64(a_rd_hi + fx.Int32(base_c)),
                                        result_type=i32x4_ty,
                                    )
                                )
                                a_cur[mi].store(
                                    lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7])
                                )

                        def issue_b_one(b_slot: int, ni: int, k128_b_off):
                            v = buffer_ops.buffer_load(
                                w_rsrc_e,
                                v_lane4,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=b_cm,
                                soffset_bytes=s_b_base[ni] + k128_b_off,
                            )
                            b_buf[b_slot][ni].store(fx.Vector(v))

                        def issue_bs_one(dst, np: int, kt256_scale_off):
                            v = buffer_ops.buffer_load(
                                sw_rsrc_e,
                                lane,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=0,
                                soffset_bytes=s_bs_base[np] + kt256_scale_off,
                            )
                            dst[np].store(
                                fx.Vector.from_elements([fx.Int32(v)], fx.Int32)
                            )

                        def run_half0(kt256, *, has_next256: bool):
                            k128_nxt = (kt256 << fx.Int32(1)) + fx.Int32(1)
                            k_byte_nxt = k128_nxt << fx.Int32(7)

                            read_as(kt256, as_cur)
                            load_all_a_from_lds(0)
                            rocdl.sched_barrier(0)
                            issue_a_dma(1, k_byte_nxt)
                            rocdl.sched_barrier(0)

                            if const_expr(has_next256):
                                kt256_nxt = kt256 + fx.Int32(1)
                                k_byte_n256 = kt256_nxt << fx.Int32(8)
                                k_b_n256 = kt256_nxt << fx.Int32(11)

                            for ni in range_constexpr(num_acc_n):
                                sb = bs_cur[ni // 2].load()[0]
                                opsel_b = ni % 2
                                rocdl.s_setprio(1)
                                for mi in range_constexpr(active_m16):
                                    sa = as_cur[mi // 2].load()[0]
                                    opsel_a = mi % 2
                                    fx.gemm(
                                        scale_atoms[(opsel_a, opsel_b)],
                                        acc[mi][ni],
                                        a_cur[mi],
                                        b_buf[0][ni],
                                        acc[mi][ni],
                                        scale_a=sa,
                                        scale_b=sb,
                                    )
                                rocdl.s_setprio(0)
                                if const_expr(has_next256):
                                    rocdl.sched_barrier(0)
                                    issue_b_one(0, ni, k_b_n256)
                                    if const_expr(ni % 2 == 1):
                                        issue_bs_one(bs_nxt, ni // 2, k_byte_n256)
                                    rocdl.sched_barrier(0)

                            if const_expr(has_next256):
                                _wait_barrier(vmcnt=N_VMEM_H0_S2, lgkmcnt=0)
                            else:
                                _wait_barrier(vmcnt=0, lgkmcnt=0)
                            rocdl.sched_barrier(0)

                        def run_half1(kt256, *, has_next256: bool):
                            load_all_a_from_lds(1)
                            rocdl.sched_barrier(0)

                            if const_expr(has_next256):
                                kt256_nxt = kt256 + fx.Int32(1)
                                k_byte_n256 = kt256_nxt << fx.Int32(8)
                                k_b_n256_h1 = (
                                    (kt256_nxt << fx.Int32(1)) + fx.Int32(1)
                                ) << fx.Int32(10)
                                issue_a_dma(0, k_byte_n256)
                                if const_expr(use_ring_as):
                                    maybe_next_ring(kt256)
                                rocdl.sched_barrier(0)

                            for ni in range_constexpr(num_acc_n):
                                sb = bs_cur[ni // 2].load()[0]
                                opsel_b = 2 + (ni % 2)
                                rocdl.s_setprio(1)
                                for mi in range_constexpr(active_m16):
                                    sa = as_cur[mi // 2].load()[0]
                                    opsel_a = 2 + (mi % 2)
                                    fx.gemm(
                                        scale_atoms[(opsel_a, opsel_b)],
                                        acc[mi][ni],
                                        a_cur[mi],
                                        b_buf[1][ni],
                                        acc[mi][ni],
                                        scale_a=sa,
                                        scale_b=sb,
                                    )
                                rocdl.s_setprio(0)
                                if const_expr(has_next256):
                                    rocdl.sched_barrier(0)
                                    issue_b_one(1, ni, k_b_n256_h1)
                                    rocdl.sched_barrier(0)

                            if const_expr(has_next256):
                                _wait_barrier(vmcnt=N_VMEM_H1_S2, lgkmcnt=0)
                                rocdl.sched_barrier(0)
                                for np in range_constexpr(n_pairs):
                                    bs_cur[np].store(bs_nxt[np].load())

                        preload_as()
                        issue_a_dma(0, fx.Int32(0))
                        rocdl.sched_barrier(0)
                        for np in range_constexpr(n_pairs):
                            issue_bs_one(bs_cur, np, fx.Int32(0))
                        for ni in range_constexpr(num_acc_n):
                            issue_b_one(0, ni, fx.Int32(0))
                        for ni in range_constexpr(num_acc_n):
                            issue_b_one(1, ni, fx.Int32(1024))
                        rocdl.sched_barrier(0)
                        _wait_barrier(vmcnt=N_VMEM_PRO_S2, lgkmcnt=0)
                        rocdl.sched_barrier(0)

                        @flyc.jit
                        def _k_loop_bk128():
                            for kt256 in range(
                                fx.Int32(0), k256_tiles - fx.Int32(1), fx.Int32(1)
                            ):
                                run_half0(kt256, has_next256=True)
                                run_half1(kt256, has_next256=True)

                        _k_loop_bk128()
                        last_kt = k256_tiles - fx.Int32(1)
                        run_half0(last_kt, has_next256=False)
                        run_half1(last_kt, has_next256=False)

                        emit_epilogue(acc, active_m16)

                    def emit_lds_bk256_kloop_and_epilogue(active_m16: int):
                        active_m_pairs = (active_m16 + 1) // 2  # 1 or 2
                        half_mp_dma = active_m16 == 1
                        half_slot_b = active_m_pairs * 4096  # 4 or 8 KB
                        slot_b256 = (
                            2 * half_slot_b
                        )  # 8 or 16 KB per slot (<= 32 KB total)
                        b_cm = 2 if active_m16 < m_repeat_max else 0

                        dma_row_in_32 = (wave << fx.Int32(3)) + (lane >> fx.Int32(3))
                        dma_col_blk = lane & fx.Int32(7)
                        dma_swz = (
                            (dma_row_in_32 & fx.Int32(15)) >> fx.Int32(1)
                        ) & fx.Int32(7)
                        dma_src_col = (dma_col_blk ^ dma_swz) << fx.Int32(4)

                        x_voff = []
                        for mp in range_constexpr(active_m_pairs):
                            src_lane = fx.Int32(mp * 32) + dma_row_in_32
                            t_row = fx.Int32(
                                rocdl.ds_bpermute(
                                    T.i32,
                                    as_ir_value(src_lane << fx.Int32(2)),
                                    as_ir_value(t_safe_lo),
                                )
                            )
                            x_voff.append(t_row * i32_k + dma_src_col)

                        lds_dma_ptrs = [
                            [
                                [
                                    _shared_llvm_ptr(
                                        lds_base_i32
                                        + fx.Int32(
                                            slot * slot_b256
                                            + kh * half_slot_b
                                            + mp * 4096
                                        )
                                        + (wave << fx.Int32(10))
                                    )
                                    for mp in range_constexpr(active_m_pairs)
                                ]
                                for kh in range_constexpr(2)
                            ]
                            for slot in range_constexpr(2)
                        ]

                        a_rd_swz = (lane_mod_16 >> fx.Int32(1)) & fx.Int32(7)
                        a_rd_lo = (lane_mod_16 << fx.Int32(7)) + (
                            (lane_div_16 ^ a_rd_swz) << fx.Int32(4)
                        )
                        a_rd_hi = (lane_mod_16 << fx.Int32(7)) + (
                            ((lane_div_16 + fx.Int32(4)) ^ a_rd_swz) << fx.Int32(4)
                        )
                        lds_u8 = fx.recast_iter(fx.Uint8, lds_ptr)
                        i32x4_ty = fx.Vector.make_type(4, fx.Int32)

                        i32x4_layout = fx.make_layout(4, 1)
                        i32x8_layout = fx.make_layout(8, 1)
                        f32x4_layout = fx.make_layout(4, 1)

                        acc = [
                            [
                                fx.make_rmem_tensor(f32x4_layout, fx.Float32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(active_m16)
                        ]
                        zero_v4 = fx.full(4, 0.0, fx.Float32)
                        for mi in range_constexpr(active_m16):
                            for ni in range_constexpr(num_acc_n):
                                acc[mi][ni].store(zero_v4)

                        a_cur = [
                            fx.make_rmem_tensor(i32x8_layout, fx.Int32)
                            for _ in range(active_m16)
                        ]
                        b_buf = [
                            [
                                fx.make_rmem_tensor(i32x4_layout, fx.Int32)
                                for _ in range(num_acc_n)
                            ]
                            for _ in range(2)
                        ]
                        as_cur = [
                            fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                            for _ in range(active_m_pairs)
                        ]
                        bs_buf = [
                            [
                                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
                                for _ in range(n_pairs)
                            ]
                            for _ in range(2)
                        ]

                        preload_as, maybe_next_ring, read_as = make_ascale_lds_helpers(
                            active_m_pairs
                        )

                        def issue_a_dma256(slot: int, k256_byte_off):
                            s_k0 = fx.Int32(k256_byte_off)
                            s_k1 = s_k0 + fx.Int32(128)
                            if const_expr(half_mp_dma):

                                @flyc.jit
                                def _dma256_w01(s_k0=s_k0, s_k1=s_k1):
                                    if wave < fx.Int32(2):
                                        rocdl.raw_ptr_buffer_load_lds(
                                            x_rsrc,
                                            lds_dma_ptrs[slot][0][0],
                                            fx.Int32(16),
                                            x_voff[0],
                                            s_k0,
                                            fx.Int32(0),
                                            fx.Int32(0),
                                        )
                                        rocdl.raw_ptr_buffer_load_lds(
                                            x_rsrc,
                                            lds_dma_ptrs[slot][1][0],
                                            fx.Int32(16),
                                            x_voff[0],
                                            s_k1,
                                            fx.Int32(0),
                                            fx.Int32(0),
                                        )

                                _dma256_w01()
                            else:
                                for mp in range_constexpr(active_m_pairs):
                                    rocdl.raw_ptr_buffer_load_lds(
                                        x_rsrc,
                                        lds_dma_ptrs[slot][0][mp],
                                        fx.Int32(16),
                                        x_voff[mp],
                                        s_k0,
                                        fx.Int32(0),
                                        fx.Int32(0),
                                    )
                                for mp in range_constexpr(active_m_pairs):
                                    rocdl.raw_ptr_buffer_load_lds(
                                        x_rsrc,
                                        lds_dma_ptrs[slot][1][mp],
                                        fx.Int32(16),
                                        x_voff[mp],
                                        s_k1,
                                        fx.Int32(0),
                                        fx.Int32(0),
                                    )

                        def issue_b(b_slot: int, ni: int, k128_b_off):
                            v = buffer_ops.buffer_load(
                                w_rsrc_e,
                                v_lane4,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=b_cm,
                                soffset_bytes=s_b_base[ni] + k128_b_off,
                            )
                            b_buf[b_slot][ni].store(fx.Vector(v))

                        def issue_bs(dst, np: int, kt256_scale_off):
                            v = buffer_ops.buffer_load(
                                sw_rsrc_e,
                                lane,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=0,
                                soffset_bytes=s_bs_base[np] + kt256_scale_off,
                            )
                            dst[np].store(
                                fx.Vector.from_elements([fx.Int32(v)], fx.Int32)
                            )

                        def load_a_half(slot: int, kh: int):
                            for mi in range_constexpr(active_m16):
                                base_c = slot * slot_b256 + kh * half_slot_b + mi * 2048
                                lo = fx.Vector(
                                    fx.ptr_load(
                                        lds_u8 + fx.Int64(a_rd_lo + fx.Int32(base_c)),
                                        result_type=i32x4_ty,
                                    )
                                )
                                hi = fx.Vector(
                                    fx.ptr_load(
                                        lds_u8 + fx.Int64(a_rd_hi + fx.Int32(base_c)),
                                        result_type=i32x4_ty,
                                    )
                                )
                                a_cur[mi].store(
                                    lo.shuffle(hi, [0, 1, 2, 3, 4, 5, 6, 7])
                                )

                        def run_k256_step(
                            kt256, slot_cur: int, slot_nxt: int, *, has_next: bool
                        ):
                            if const_expr(has_next):
                                kt_nxt = kt256 + fx.Int32(1)
                                k_byte_nxt = kt_nxt << fx.Int32(8)
                                k_b_h0 = kt_nxt << fx.Int32(11)
                                k_b_h1 = k_b_h0 + fx.Int32(1024)

                            read_as(kt256, as_cur)
                            load_a_half(slot_cur, 0)
                            rocdl.sched_barrier(0)
                            for ni in range_constexpr(num_acc_n):
                                sb = bs_buf[slot_cur][ni // 2].load()[0]
                                opsel_b = ni % 2
                                rocdl.s_setprio(1)
                                for mi in range_constexpr(active_m16):
                                    sa = as_cur[mi // 2].load()[0]
                                    opsel_a = mi % 2
                                    fx.gemm(
                                        scale_atoms[(opsel_a, opsel_b)],
                                        acc[mi][ni],
                                        a_cur[mi],
                                        b_buf[0][ni],
                                        acc[mi][ni],
                                        scale_a=sa,
                                        scale_b=sb,
                                    )
                                rocdl.s_setprio(0)
                                if const_expr(has_next):
                                    rocdl.sched_barrier(0)
                                    issue_b(0, ni, k_b_h0)
                                    if const_expr(ni % 2 == 1):
                                        issue_bs(bs_buf[slot_nxt], ni // 2, k_byte_nxt)
                                    rocdl.sched_barrier(0)

                            load_a_half(slot_cur, 1)
                            rocdl.sched_barrier(0)
                            if const_expr(has_next):
                                issue_a_dma256(slot_nxt, k_byte_nxt)
                                if const_expr(use_ring_as):
                                    maybe_next_ring(kt256)
                                rocdl.sched_barrier(0)

                            for ni in range_constexpr(num_acc_n):
                                sb = bs_buf[slot_cur][ni // 2].load()[0]
                                opsel_b = 2 + (ni % 2)
                                rocdl.s_setprio(1)
                                for mi in range_constexpr(active_m16):
                                    sa = as_cur[mi // 2].load()[0]
                                    opsel_a = 2 + (mi % 2)
                                    fx.gemm(
                                        scale_atoms[(opsel_a, opsel_b)],
                                        acc[mi][ni],
                                        a_cur[mi],
                                        b_buf[1][ni],
                                        acc[mi][ni],
                                        scale_a=sa,
                                        scale_b=sb,
                                    )
                                rocdl.s_setprio(0)
                                if const_expr(has_next):
                                    rocdl.sched_barrier(0)
                                    issue_b(1, ni, k_b_h1)
                                    rocdl.sched_barrier(0)

                            if const_expr(has_next):
                                _wait_barrier(vmcnt=N_VMEM_H1_S2, lgkmcnt=0)
                                rocdl.sched_barrier(0)

                        preload_as()
                        issue_a_dma256(0, fx.Int32(0))
                        rocdl.sched_barrier(0)
                        for np in range_constexpr(n_pairs):
                            issue_bs(bs_buf[0], np, fx.Int32(0))
                        for ni in range_constexpr(num_acc_n):
                            issue_b(0, ni, fx.Int32(0))
                        for ni in range_constexpr(num_acc_n):
                            issue_b(1, ni, fx.Int32(1024))
                        rocdl.sched_barrier(0)
                        _wait_barrier(vmcnt=N_VMEM_PRO_S2, lgkmcnt=0)
                        rocdl.sched_barrier(0)

                        k512_tiles = i32_k >> fx.Int32(9)

                        @flyc.jit
                        def _k_loop_bk256():
                            for kt512 in range(
                                fx.Int32(0), k512_tiles - fx.Int32(1), fx.Int32(1)
                            ):
                                kt_e = kt512 << fx.Int32(1)
                                run_k256_step(kt_e, 0, 1, has_next=True)
                                run_k256_step(kt_e + fx.Int32(1), 1, 0, has_next=True)

                        _k_loop_bk256()
                        last_e = (k512_tiles - fx.Int32(1)) << fx.Int32(1)
                        run_k256_step(last_e, 0, 1, has_next=True)
                        run_k256_step(last_e + fx.Int32(1), 1, 0, has_next=False)

                        emit_epilogue(acc, active_m16)

                    def emit_bucket(active_m16: int):
                        if const_expr(active_m16 <= direct_a_max_m16):
                            emit_direct_kloop_and_epilogue(active_m16)
                        elif const_expr(use_bk256 and active_m16 <= 4):
                            emit_lds_bk256_kloop_and_epilogue(active_m16)
                        else:
                            emit_lds_bk128_kloop_and_epilogue(active_m16)

                    def _fits_bucket(m16: int):
                        if const_expr(m16 >= m_repeat_max):
                            return None
                        if const_expr(m16 <= 4):
                            lo_above = (
                                (ballot_lo >> fx.Uint64(m16 * 16))
                                if const_expr(m16 < 4)
                                else fx.Uint64(0)
                            )
                            return (ballot_hi | lo_above) == fx.Uint64(0)
                        hi_above = ballot_hi >> fx.Uint64((m16 - 4) * 16)
                        return hi_above == fx.Uint64(0)

                    def _dispatch_buckets(idx: int):
                        m16 = m_buckets[idx]
                        if const_expr(idx == len(m_buckets) - 1):
                            emit_bucket(m16)
                        else:
                            pred = _fits_bucket(m16)

                            @flyc.jit
                            def _branch():
                                if pred:
                                    emit_bucket(m16)
                                else:
                                    _dispatch_buckets(idx + 1)

                            _branch()

                    _dispatch_buckets(0)

    @flyc.jit
    def launch_moe1_prefill(
        arg_out: fx.Int64,
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_scale_x: fx.Int64,
        arg_scale_w: fx.Int64,
        arg_sorted_token_ids: fx.Int64,
        arg_expert_ids: fx.Int64,
        arg_num_valid_ids: fx.Int64,
        arg_out_scale_sorted: fx.Int64,
        i32_tokens: fx.Int32,
        i32_inter_dim: fx.Int32,
        i32_k: fx.Int32,
        i32_experts: fx.Int32,
        i32_topk: fx.Int32,
        i32_size_expert_ids: fx.Int32,
        i32_grid_x: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        f32_situ_linear_beta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
        stream: fx.Stream,
    ):
        moe1_prefill_kernel(
            arg_out,
            arg_x,
            arg_w,
            arg_scale_x,
            arg_scale_w,
            arg_sorted_token_ids,
            arg_expert_ids,
            arg_num_valid_ids,
            arg_out_scale_sorted,
            i32_tokens,
            i32_inter_dim,
            i32_k,
            i32_experts,
            i32_topk,
            i32_size_expert_ids,
            f32_situ_beta,
            f32_situ_beta_rcp,
            f32_situ_linear_beta,
            f32_situ_linear_beta_rcp,
            f32_swiglu_limit,
            value_attrs={
                "rocdl.waves_per_eu": int(waves_per_eu),
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
            },
        ).launch(
            grid=(fx.Int64(i32_grid_x), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_moe1_prefill
