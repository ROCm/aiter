# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""Single fused MegaMoEInternode kernel: Stage1 and the fused Stage2 in one launch.

Every CTA of the persistent grid (one 8-wave CTA per CU) runs the Stage1 body
(dispatch, rail, fanout, GEMM1), then the fused Stage2 body (GEMM2 + node
push, then kernel2's node reduce / rail return / combine on the first
``k2_ctas`` CTAs).  The two bodies share one LDS allocation (the larger).

Hand-off instead of the old kernel boundary: a CTA leaving Stage1 waits for
Stage1's tables-final gate (h1_queue_eos == this generation: expert counts,
tile maps, row metadata are published), invalidates L2 once per XCD, runs
invalidate_l1 (it does not drop lines this CU already holds; the tables Stage2
reads are first read after this point), and starts claiming GEMM2 units.
GMM1 stores h1 write-through and the last of a tile group's GMM1 jobs writes the generation
into that group's ready word, which each GEMM2 unit polls before loading its
A tile.  So GEMM2 starts on finished groups while other CTAs are still in
GMM1 (all CTAs are resident, and a CTA only leaves GMM1 once every job has
been claimed, so every awaited group is in progress).
"""

import hashlib
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ktrace, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import communication_ops_utils as comm
from . import communication as comm2
from .buffer_addressing import region_local_address
from .shared_experts import build_shared_experts
from .stage2 import SK_POLL  # ready-word poll back-off (s_sleep units)
from .stage2_pipeline import compile_stage2_pipeline

KERNEL_PREFIX = "megamoe_internode_"
KERNEL_KEYS: dict = {}


def make_kernel_name(kind: str, tags, key: str) -> str:
    """Keep profiler tags readable and include the full compile key's digest
    in the FlyDSL cache name. The config guard looks up full keys by name.
    """
    tag = "_".join(dict.fromkeys(str(t) for t in tags if t))
    digest = hashlib.sha1(key.encode()).hexdigest()[:12]
    name = f"{KERNEL_PREFIX}{kind}_{tag + '_' if tag else ''}L{digest}"
    old = KERNEL_KEYS.setdefault(name, key)
    if old != key:  # 48-bit digest collision: never reuse another config's binary
        raise RuntimeError(f"kernel name collision {name}: {old} vs {key}")
    return name


# The GMM1-skipping CTAs reach Stage2 early and plan the SDMA layout while
# GMM1 runs; the compute CTAs then find it done (plan_ctx below).
# The hand-off EOS word is polled relaxed (an acquire load invalidates the XCD L2
# on every poll); the per-XCD invalidate below is the acquire. Stage1 then skips
# its per-CTA acquire after the EOS spin.


def compile_single_kernel(
    stage1_launch,
    k1_kw: dict,
    k2_kw: dict,
    k2_ctas: int,
    shared: dict | None = None,
    warm_keys=0,
    dispatch_rows=False,
    g1_ahead=False,
):
    """``shared`` (fused shared experts, see shared_experts.py): None keeps the
    routed kernel (name and code unchanged). Otherwise a dict with ``n``,
    ``mode`` ("pre" | "post" | "split"), ``layout`` (shared_workspace_layout) and the
    GEMM parameters of build_shared_experts; the kernel then takes seven more
    arguments (shared W1/W2 and their scales, the shared weights, the
    workspace and the call's row count) and is named ``..._fse{n}{p|t|s}`` (``m{rows}`` appended for
    shared m-tiles other than 32 rows, ``n{cols}`` for shared GEMM2 n-blocks under 128, ``nm{n_max}``
    for the layout's bound expert count and ``st`` when its claim schedule is striped).
    """
    s1_body = stage1_launch.body
    assigned_qp_wait = shared is None and stage1_launch.assigned_qp_geometry
    quarter = k1_kw.get("quarter", False)
    return_rows_meta = bool(k2_kw.get("return_rows_meta"))
    internode_only_meta = bool(k2_kw.get("internode_only_meta"))
    live_rows_mode = (dispatch_rows and return_rows_meta) or internode_only_meta
    # hot_w2 + col_pool (stage1 sealer bit 30 + stage2 HOT_W2 / COL_POOL): any
    # unsplit 256-CTA FP8/FP4 pad-skip (TG2/TG3) path with non-temporal W2 and BN=128;
    # pool_tail_split=4 activates on BM >= 96 (where half-unit tail splitting pays off).
    hot_w2 = bool(
        k1_kw.get("w2_nt")
        and k1_kw.get("pad_skip")
        and k1_kw.get("psk_bm32")
        and not k1_kw.get("remote_first")
        and not quarter
        and not k1_kw.get("g2_pair")
        and not k1_kw.get("gemm2_steal")
        and not k1_kw.get("sdma")
        and not k1_kw.get("token_ready")
        and k1_kw.get("a_dtype") in ("fp8", "fp4")
        and not k1_kw.get("group64")
        and not k1_kw.get("g2_tail")
        and int(stage1_launch.grid) == 256
        and k1_kw.get("gemm1_tile_m") in (64, 96)
        and int(k1_kw.get("gemm2_bm", 0)) in (64, 96)
        and k1_kw.get("BN") == 128
    )
    if hot_w2:
        pts = 4 if int(k1_kw.get("gemm2_bm", 0)) >= 96 else 0
        k1_kw = dict(k1_kw, hot_w2=True, col_pool=True, pool_tail_split=pts)
    tg3_short = bool(
        live_rows_mode
        and k1_kw.get("pad_skip")
        and k1_kw.get("psk_bm32")
        and not k1_kw.get("remote_first")
        and k1_kw.get("gemm1_tile_m") == 96
    )
    remat_job_lane = bool(warm_keys and k1_kw.get("pad_skip"))
    pipeline = compile_stage2_pipeline(k1_kw, k2_kw, k2_ctas)
    k1, k2 = pipeline.k1, pipeline.k2
    hooks = None
    shared_remat = shared is not None and shared.get("remat", False)
    # g1_ahead: the routed GEMM1 reads A fragments one group ahead of their MFMAs
    # (gemm a_group_ahead); shared["g1_ahead"]: the shared GEMM1 too.
    sh_g1_ahead = shared is not None and shared.get("g1_ahead", False)
    if shared is not None:
        if pipeline.token_ready:
            raise ValueError("fused shared experts need token_ready off")
        mode = shared["mode"]
        pre_ctas = int(stage1_launch.compute_ctas)
        post_ctas = int(pipeline.k2_ctas) - int(k2_kw["num_qp"])
        participants = post_ctas if mode == "post" else pre_ctas
        hooks = build_shared_experts(
            n=shared["n"],
            mode=mode,
            participants=participants,
            layout=shared["layout"],
            hidden=shared["hidden"],
            inter=shared["inter"],
            a_dtype=shared["a_dtype"],
            rec_bytes=shared["rec_bytes"],
            g2_bn=shared["g2_bn"],
            act=shared["act"],
            swiglu_limit=shared["swiglu_limit"],
            situ_beta=shared["situ_beta"],
            situ_linear_beta=shared["situ_linear_beta"],
            w_dtype=shared.get("w_dtype", "fp4"),
            remat=shared_remat,
            pre_units=shared.get("pre_units", 0),
            g1_ahead=sh_g1_ahead,
            participants_post=post_ctas if mode == "split" else 0,
            internode_only_ids_off=shared.get("internode_only_ids_off", -1),
            ext_act=shared.get("ext_act", False),
            gate=shared.get("gate", False),
        )
    threads = int(stage1_launch.threads)
    grid = int(stage1_launch.grid)
    if pipeline.threads != threads:
        raise ValueError(
            f"CTA widths differ: stage1 {threads}, stage2 {pipeline.threads}"
        )
    if pipeline.grid != grid:
        raise ValueError(f"grids differ: stage1 {grid}, stage2 {pipeline.grid}")
    gsync = stage1_launch.group_sync
    xcd_inv_off = int(stage1_launch.xcd_inv_off)
    buffer_regions = stage1_launch.buffer_regions
    region_indices = {(stage, name): index for stage, name, index in buffer_regions}
    remote_first = pipeline.remote_first
    lds_bytes = max(int(stage1_launch.lds_bytes), int(k1.lds_bytes))
    if hooks is not None:
        lds_bytes = max(lds_bytes, int(hooks.lds_bytes))
    if lds_bytes > 160 * 1024:
        raise ValueError(f"single kernel LDS {lds_bytes} exceeds 160 KiB")
    # All 256 registers of a 2-wave/EU CTA as architectural VGPRs: with AGPRs
    # allowed LLVM splits them 128/128 and the unrolled GEMM bodies copy
    # between the halves (MegaMoEV2 small_m / large_m do the same).
    # Full key megamoe_one_<stage1>__<k1>__<k2>_<single switches> (the test's
    # kernel-config guard splits it at "__"); the name is its digest + tags.
    kernel_key = (
        "megamoe_one_"
        + stage1_launch.kernel_key[len("megamoe_") :]
        + ("_ownqp" if assigned_qp_wait else "")
        + ("_g1pr" if g1_ahead else "")
        + ("_g1ps" if sh_g1_ahead else "")
        + "__"
        + k1.kernel_key[len("megamoe_") :]
        + "__"
        + k2.kernel_key[len("megamoe_") :]
        + ("_liveqp_g1tail" if dispatch_rows else "")
        + ("_q16" if quarter else "")
        + ("_p1q" if remote_first else "")
        + (f"_warm{warm_keys}" if warm_keys else "")
        + ("_scaleaddr" if remat_job_lane else "")
        + ("_g1short3" if tg3_short else "")
        + ("_shrm" if shared_remat else "")
        + f"_ps{SK_POLL}"
        + "_pubrd"  # peer-published words read sc0 | sc1 (comm.load_i32_published)
        + (f"_k2c{int(k2_ctas)}" if int(k2_ctas) != 96 else "")
        + (
            ""
            if hooks is None
            else f"_fse{hooks.n}{ {'pre': 'p', 'post': 't', 'split': 's'}[hooks.mode]}"
            + ("" if hooks.bm == 32 else f"m{hooks.bm}")
            + ("w8" if hooks.w_dtype == "fp8" else "")
            + "ep4"
            + (f"n{hooks.g2_bn}" if hooks.g2_bn != 128 else "")
            # n_max (plane strides, ready/g1cnt array lengths) and
            # striped (claim schedule) are baked as Python-int
            # literals read from shared["layout"] at compile time,
            # not from a runtime pointer: a later bind_weights call
            # can grow n_max on the same op instance, so they must
            # be in the cache key too.
            + f"nm{shared['layout']['n_max']}"
            + ("st" if "stripes" in shared["layout"] else "")
            # Caller-supplied FP8 activation buffer (quant='a4w4'
            # with shared_quant='a8w8'): a different pointer/strides
            # than the routed-buffer-reuse kernel.
            + ("xa" if hooks.ext_act else "")
            # Capacity < 32: A-scale rows clamped (shared GEMM1).
            + ("cl" if hooks.clamp else "")
            # GEMM2 units also claimed in the arrival wait.
            + ("ag" if hooks.drain_gate is not None else "")
        )
    )
    kernel_tags = [
        *stage1_launch.kernel_tags,
        *k1.kernel_tags,
        *k2.kernel_tags,
        "g1pr" if g1_ahead else "",
        "g1ps" if sh_g1_ahead else "",
        "q16" if quarter else "",
        "rf" if remote_first else "",
        (
            ""
            if hooks is None
            else f"fse{hooks.n}{ {'pre': 'p', 'post': 't', 'split': 's'}[hooks.mode]}"
            + ("w8" if hooks.w_dtype == "fp8" else "")
            + ("xa" if hooks.ext_act else "")
            + ("cl" if hooks.clamp else "")
            + ("ag" if hooks.drain_gate is not None else "")
        ),
    ]
    kernel_name = make_kernel_name("one", kernel_tags, kernel_key)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    # fmt: off
    @flyc.jit
    def one_body(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
                 w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
                 arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
                 i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
                 arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
                 arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone,
                 arg_tr_mcnt, arg_tr_sdprog, sh_args=None):
    # fmt: on
        lds = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        sh_pre = sh_k2 = None
        if const_expr(sh_args is not None):
            # The records' MX x and scales are the shared GEMM1's A (x_q / input_scale).
            sh_args = SimpleNamespace(rec_q=x_q, rec_s=input_scale, **sh_args)
            if const_expr(hooks.drain_pre is not None):
                def sh_pre(lds_raw, generation):
                    hooks.drain_pre(lds_raw, generation, sh_args)
            sh_k2 = SimpleNamespace(hooks=hooks, args=sh_args, lds=lds,
                                    post=hooks.drain is not None)
        s1_body(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights,
                topk_ids, w1q, w1scale, ntokens, lds_raw=lds, warm_keys=warm_keys,
                assigned_qp_wait=assigned_qp_wait,
                **({"tg3_short": True} if tg3_short else {}),
                **({"hot_w2": True} if hot_w2 else {}),
                **({"quarter": True} if quarter else {}),
                **({"return_rows": local_tokens} if return_rows_meta else {}),
                **({"dispatch_rows": True} if dispatch_rows else {}),
                **({"remat_job_lane": True} if remat_job_lane or g1_ahead else {}),
                **({"g1_ahead": True} if g1_ahead else {}),
                **({} if sh_pre is None else {"shared_pre": sh_pre}))
        # Stage1 left (generation, EOS passed) in LDS words 0/1. Reloading the
        # global epoch/EOS words here queued behind other traffic.
        gpu.barrier()
        gl = Vec(fx.make_view(fx.recast_iter(fx.Int64, lds), fx.make_layout(2, 1)).load())
        gen = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(gl[0]).ir_value()))
        eos_seen = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(gl[1]).ir_value()))
        pw = Vec(fx.make_view(fx.add_offset(fx.recast_iter(fx.Int32, lds), 4),
                              fx.make_layout(2, 1)).load())
        plan_ctx = (fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(pw[0]).ir_value())),
                    fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(pw[1]).ir_value())))
        ktrace.range_push("wait:sk handoff")
        if fx.Int32(gpu.thread_id("x")) == fx.Int32(0):
            # Hand-off (see the module docstring): CTAs that did not pass
            # Stage1's EOS spin wait until its tables are final.
            if eos_seen == fx.Int64(0):
                eos = (arena_ptr + fx.Int64(gsync["eos_off"])
                       + (gen & fx.Int64(1)) * fx.Int64(gsync["eos_plane"]))
                if const_expr(bool(buffer_regions)):
                    eos = region_local_address(arena_ptr, region_indices[1, "h1_queue_eos"], gen & fx.Int64(1))
                comm2.spin_until_ge_i64_sleep_relaxed(eos, gen, SK_POLL)
            # One L2 invalidate per XCD and generation (MegaMoEV2 style): a
            # per-CTA buffer_inv sc1 wipes the XCD's shared L2 32 times and
            # stalls this CTA's first load behind it. The XCD's word goes
            # 2*gen (claimed) -> 2*gen+1 (invalidated): the first CTA past
            # EOS claims it (atomic max), issues the invalidate, waits for it
            # (buffer_inv is VM_CNT-tracked) and only then publishes 2*gen+1;
            # every other CTA of the XCD waits for 2*gen+1 before its loads.
            # Publishing right after the buffer_inv (no wait) let another CTA
            # skip its invalidate and read stale L2 lines (e.g. Stage1 tables
            # of the window's zero fill on the first forward) while the
            # invalidate was still in flight.
            xa = arena_ptr + fx.Int64(xcd_inv_off)
            if const_expr(bool(buffer_regions)):
                xa = region_local_address(arena_ptr, region_indices[1, "xcd_l2_inv"], fx.Int64(0))
            xa = xa + fx.Int64(fx.Int32(comm.hw_xcc_id()) & fx.Int32(7)) * fx.Int64(4)
            x_claim = fx.Int32(gen) * fx.Int32(2)
            xv = fx.Int32(comm2.atomic_umax_agent(xa, x_claim))
            if xv < x_claim:
                comm.fence_agent_acquire()
                fx.rocdl.s_waitcnt(vmcnt=0)
                comm2.store_i32_global_system_relaxed(xa, x_claim + fx.Int32(1))
            else:
                while xv <= x_claim:
                    fx.rocdl.s_sleep(1)
                    xv = fx.Int32(comm2.load_i32_global_system_relaxed(xa))
            comm.invalidate_l1()
        gpu.barrier()
        ktrace.range_pop()
        pipeline.body(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum,
                      arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks,
                      i32_inter, i32_hidden, arg_arrival_count, i64_generation, arg_a_tile_map,
                      i32_local_rank, dev_comm, arena_win, arena_ptr, arg_output_bf16,
                      arg_scratch, local_tokens, arg_expert_count, arg_sd_send, arg_sd_tb,
                      arg_sd_plan, arg_sd_cdone, arg_tr_mcnt, arg_tr_sdprog,
                      lds_ptr=lds, gen_value=gen,
                      grp_sync=(gsync["sync_off"], gsync["sync_plane"], gsync["gemm1_tile_m"] // 32),
                      plan_ctx=plan_ctx,
                      **({} if sh_k2 is None else {"shared": sh_k2}))

    # fmt: off
    @flyc.kernel(name=kernel_name, known_block_size=[threads, 1, 1])
    def one(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
            x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
            topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
            arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
            arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
            arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
            i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
            i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
            arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
            arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
            arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64, arg_tr_sdprog: fx.Int64):
        one_body(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
                 w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
                 arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
                 i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
                 arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
                 arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone,
                 arg_tr_mcnt, arg_tr_sdprog)

    @flyc.kernel(name=kernel_name, known_block_size=[threads, 1, 1])
    def one_sh(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
               x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
               topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
               arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
               arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
               arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
               i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
               i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
               arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
               arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
               arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
               arg_tr_sdprog: fx.Int64, sh_w1: fx.Int64, sh_w1s: fx.Int64, sh_w2: fx.Int64,
               sh_w2s: fx.Int64, sh_wts: fx.Int64, sh_ws: fx.Int64, sh_tokens: fx.Int32):
        one_body(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
                 w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
                 arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
                 i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
                 arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
                 arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone,
                 arg_tr_mcnt, arg_tr_sdprog,
                 sh_args={"w1": sh_w1, "w1s": sh_w1s, "w2": sh_w2, "w2s": sh_w2s,
                          "wts": sh_wts, "ws": sh_ws, "tokens": sh_tokens})

    value_attrs = {"rocdl.waves_per_eu": threads // 256,
                   "rocdl.flat_work_group_size": f"{threads},{threads}",
                   "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]}

    # fmt: off
    @flyc.jit
    def launch_sh(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
                  x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
                  topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
                  arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
                  arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
                  arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
                  i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
                  i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
                  arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
                  arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
                  arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
                  arg_tr_sdprog: fx.Int64, sh_w1: fx.Int64, sh_w1s: fx.Int64, sh_w2: fx.Int64,
                  sh_w2s: fx.Int64, sh_wts: fx.Int64, sh_ws: fx.Int64, sh_tokens: fx.Int32,
                  stream: fx.Stream):
    # fmt: on
        one_sh(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
               w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
               arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
               i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
               arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
               arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone, arg_tr_mcnt,
               arg_tr_sdprog, sh_w1, sh_w1s, sh_w2, sh_w2s, sh_wts, sh_ws, sh_tokens,
               value_attrs=value_attrs,
               ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    # Caller-supplied FP8 activation (quant='a4w4' with shared_quant='a8w8',
    # see mega_moe_internode.py's _shared_ext_act): two extra pointers the
    # shared GEMM1 reads instead of aliasing onto x_q/input_scale.
    # fmt: off
    @flyc.kernel(name=kernel_name, known_block_size=[threads, 1, 1])
    def one_sh_ea(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
               x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
               topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
               arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
               arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
               arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
               i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
               i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
               arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
               arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
               arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
               arg_tr_sdprog: fx.Int64, sh_w1: fx.Int64, sh_w1s: fx.Int64, sh_w2: fx.Int64,
               sh_w2s: fx.Int64, sh_wts: fx.Int64, sh_ws: fx.Int64, sh_tokens: fx.Int32,
               sh_act_q: fx.Int64, sh_act_s: fx.Int64):
    # fmt: on
        one_body(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
                 w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
                 arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
                 i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
                 arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
                 arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone,
                 arg_tr_mcnt, arg_tr_sdprog,
                 sh_args={"w1": sh_w1, "w1s": sh_w1s, "w2": sh_w2, "w2s": sh_w2s,
                          "wts": sh_wts, "ws": sh_ws, "tokens": sh_tokens,
                          "act_q": sh_act_q, "act_s": sh_act_s})

    # fmt: off
    @flyc.jit
    def launch_sh_ea(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
                  x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
                  topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
                  arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
                  arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
                  arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
                  i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
                  i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
                  arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
                  arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
                  arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
                  arg_tr_sdprog: fx.Int64, sh_w1: fx.Int64, sh_w1s: fx.Int64, sh_w2: fx.Int64,
                  sh_w2s: fx.Int64, sh_wts: fx.Int64, sh_ws: fx.Int64, sh_tokens: fx.Int32,
                  sh_act_q: fx.Int64, sh_act_s: fx.Int64, stream: fx.Stream):
    # fmt: on
        one_sh_ea(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
               w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
               arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
               i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
               arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
               arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone, arg_tr_mcnt,
               arg_tr_sdprog, sh_w1, sh_w1s, sh_w2, sh_w2s, sh_wts, sh_ws, sh_tokens,
               sh_act_q, sh_act_s,
               value_attrs=value_attrs,
               ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    if hooks is not None:
        if hooks.ext_act:
            launch_sh_ea.kernel_name = kernel_name
            return launch_sh_ea
        launch_sh.kernel_name = kernel_name
        return launch_sh

    # fmt: off
    @flyc.jit
    def launch(dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
               x_q: fx.Int64, input_scale: fx.Int64, route_weights: fx.Int64,
               topk_ids: fx.Int64, w1q: fx.Int64, w1scale: fx.Int64, ntokens: fx.Int32,
               arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
               arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
               arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
               i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
               i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
               arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
               arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
               arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64,
               arg_tr_sdprog: fx.Int64,
               stream: fx.Stream):
    # fmt: on
        one(dev_comm, arena_win, arena_ptr, x_q, input_scale, route_weights, topk_ids,
            w1q, w1scale, ntokens, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids,
            arg_cumsum, arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp,
            i32_max_m_blocks, i32_inter, i32_hidden, arg_arrival_count, i64_generation,
            arg_a_tile_map, i32_local_rank, arg_output_bf16, arg_scratch, local_tokens,
            arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone, arg_tr_mcnt, arg_tr_sdprog,
            value_attrs={"rocdl.waves_per_eu": threads // 256,
                         "rocdl.flat_work_group_size": f"{threads},{threads}",
                         "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]},
            ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.kernel_name = kernel_name
    return launch
