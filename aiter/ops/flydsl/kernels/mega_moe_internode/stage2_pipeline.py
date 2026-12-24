"""Shared GEMM2/reduce/RAIL pipeline for one- and two-kernel launches."""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ktrace
from flydsl.expr.typing import T

from ..mxfp4_gemm_common import global_typed_ptr
from .stage2 import compile_mega_moe_stage2
from .stage2_combine import compile_stage2_node_combine


def compile_stage2_pipeline(k1_kw: dict, k2_kw: dict, k2_ctas: int):
    k1 = compile_mega_moe_stage2(**k1_kw)
    no_sibling = (
        compile_mega_moe_stage2(**dict(k1_kw, g2_pair=False)).body
        if k1_kw.get("g2_pair")
        else None
    )
    k2 = compile_stage2_node_combine(**k2_kw)
    k1_body, k2_body = k1.body, k2.body
    grid = int(k1.grid_ctas)
    threads = int(k1.threads)
    if int(k2.threads) != threads:
        raise ValueError(f"Stage2 CTA widths differ: {threads}, {k2.threads}")
    sdma = bool(k1_kw.get("sdma", False))
    if sdma != bool(k2_kw.get("sdma", False)):
        raise ValueError("kernel1 and kernel2 must agree on sdma")
    k2_ctas = int(k2_ctas)
    if sdma:
        # Leave the plan CTAs outside the blocking combine group.
        k2_ctas = min(k2_ctas, int(k1.sd_plan_bx))
    if not 0 < k2_ctas <= grid:
        raise ValueError(f"invalid combine CTA count {k2_ctas} for grid {grid}")
    remote_first = bool(k1.remote_first)
    # Remote order (unsplit): the same part 1 / part 2 split of kernel2.
    two_part = remote_first or bool(getattr(k1, "remote_order", False))
    tr = bool(k1.token_ready)
    if tr != bool(k2.token_ready):
        raise ValueError("kernel1 and kernel2 must agree on token_ready")

    # fmt: off
    @flyc.jit
    def body(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
             arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
             arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
             i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
             i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
             dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
             arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
             arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
             arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
             arg_tr_sdprog: fx.Int64, lds_ptr=None, grp_sync=None, gen_value=None, plan_ctx=None,
             shared=None):
    # fmt: on
        # shared: fused shared experts, handed to the combine (k2 Phase 3).
        if const_expr(shared is not None and tr):
            raise ValueError("fused shared experts need token_ready off")
        bx = fx.Int32(fx.block_idx.x)
        ktrace.range_push("S2 kernel")
        k2_call = functools.partial(k2_body, gen_value=gen_value)
        if const_expr(tr):
            k2.tr_init(dev_comm, arena_win, arena_ptr, local_tokens, bx, fx.Int32(grid))

        # token_ready runs only with SDMA (compile_mega_moe_stage2 checks).
        def tr_unit(lw, pre, post):
            k2.tr_step(dev_comm, arena_win, arena_ptr, local_tokens, bx, lw, False, pre, post,
                       owner_grid=grid)

        def tr_tail(lw):
            # After its GEMM2 tickets: claim and reduce until every position
            # of the remote plane has been claimed.
            more = fx.Int32(1)
            ktrace.range_push("S2 tr tail")
            while more != fx.Int32(0):
                more = fx.Int32(k2.tr_step(dev_comm, arena_win, arena_ptr, local_tokens, bx,
                                           lw, True, owner_grid=grid))
            ktrace.range_pop()

        def remote_half_done(word_ptr):
            # word_ptr: kernel1's probe LDS word, free from here on (P1DYN claims).
            if bx < fx.Int32(k2_ctas):
                ktrace.range_push("S2 part1")
                k2_call(dev_comm, arena_win, arena_ptr, arg_output_bf16, arg_scratch,
                        local_tokens, bx, fx.Int32(k2_ctas), part=1, p1_lds=word_ptr)
                ktrace.range_pop()

        def remote_half_probe(word_ptr):
            # LDS word := 1 when part 1 would not wait (always, past kernel2's CTAs).
            if bx < fx.Int32(k2_ctas):
                k2.remote_ready(dev_comm, arena_ptr, arg_scratch, word_ptr)
            else:
                if fx.Int32(gpu.thread_id("x")) == fx.Int32(0):
                    fx.ptr_store(fx.Int32(1), word_ptr)

        def run_k1(kernel):
            kernel(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids,
                    arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter,
                    i32_hidden, arg_arrival_count, i64_generation, arg_a_tile_map, i32_local_rank,
                    fx.block_idx.x, arg_expert_count=arg_expert_count,
                    boundary_hook=remote_half_done if two_part and not tr else None,
                    boundary_probe=remote_half_probe if two_part and not tr else None,
                    arg_tr_mcnt=arg_tr_mcnt, arg_tr_sdprog=arg_tr_sdprog, unit_hook=tr_unit if tr else None,
                    tail_hook=tr_tail if tr else None,
                    dev_comm=dev_comm, arg_sd_send=arg_sd_send, arg_sd_tb=arg_sd_tb,
                    arg_sd_plan=arg_sd_plan, arg_sd_cdone=arg_sd_cdone,
                    arena_win=arena_win, arena_ptr=arena_ptr, lds_ptr=lds_ptr,
                    grp_sync=grp_sync, gen_value=gen_value, plan_ctx=plan_ctx)

        if const_expr(no_sibling is not None):
            count_ptr = arg_cumsum + (gen_value & fx.Int64(1)) * fx.Int64(k1_kw["epoch_planes"][3])
            padded_rows = fx.Int32(global_typed_ptr(count_ptr, T.i32)[0])
            if padded_rows > fx.Int32(k1_kw["local_experts"] * 32):
                run_k1(k1_body)
            else:
                run_k1(no_sibling)
        else:
            run_k1(k1_body)
        if bx < fx.Int32(k2_ctas):
            ktrace.range_push("S2 part2")
            k2_call(dev_comm, arena_win, arena_ptr, arg_output_bf16, arg_scratch,
                    local_tokens, bx, fx.Int32(k2_ctas), part=2 if two_part else 0,
                    **({} if shared is None else {"shared": shared}))
            ktrace.range_pop()
        ktrace.range_pop()

    return SimpleNamespace(body=body, k1=k1, k2=k2, grid=grid, threads=threads,
                           k2_ctas=k2_ctas, lds_bytes=int(k1.lds_bytes),
                           remote_first=remote_first, token_ready=tr)
