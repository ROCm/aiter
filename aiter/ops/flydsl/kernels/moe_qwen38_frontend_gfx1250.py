# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next decode MoE front end on gfx1250: routing, plan and FP8 quant in one launch.

Input: the router logits ``(M, 528)`` FP32 of the Gluon router's GEMM-only launch (routed logits
BF16-rounded, the shared-gate logit at column 512) and the BF16 hidden rows. Output: everything
the grouped MoE call takes from the router + the tp_psum quant kernel today:

* ``topk_ids`` int32 / ``topk_weights`` FP32 ``(M, 11)``: the Gluon router's top-10 softmax with
  the same keys, tie rule and op sequence (``exp2((v - lmax) * log2e)``, sequential denominator,
  IEEE ``1 / denom``), slot 10 = shared expert 512 with ``sigmoid(shared) * scale``;
* ``psum`` (513,) and ``rows_out`` (M * 11,) of the contiguous layout, expert starts aligned to
  ``tile_m`` exactly as the tp_psum prefix aligns them;
* the FP8 payload / interleaved e8m0 scales of every routed row, written by the quant kernel's own
  ``_emit_quant_block_loop`` (one quant per token and K group, stored to the token's 11 rows), so
  they are the quant kernel's bytes.

Workgroups of 8 waves in independent clusters (M <= 128; nothing waits across clusters).
Routing: with ``redundant`` (M <= 8) every workgroup is its own cluster, routes all tokens
itself (wave = token) and keeps the ids in LDS; otherwise a cluster has ceil(M / 8) workgroups,
its wave ``8 b + w`` routes token ``8 b + w`` and stores the ids to the cluster's exchange slice,
and one cluster barrier publishes them. Every cluster thus routes all M tokens. Plan, in every
workgroup from all ids (sized for M at build time): a per-expert token bitmask (LDS atomic OR)
and one barrier; then every wave on its own: counts by popcount, the tile-aligned prefix, and
the row of (token, expert) = start + popcount of the expert's bits below the token for the 11
routes of its quant token. Rows are thus in token order inside an expert and the same in every workgroup,
with no global atomics or counters; a row's GEMM result does not depend on its position, so the
MoE output equals the served path's. Quant: the M x 10 (token, K group) units are spread one
per wave over all clusters' waves; each wave loads its unit's hidden slice at kernel start, so
that HBM latency runs under the routing and the plan.
"""

import functools
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
    _SCALE_RSRC_MAX_BYTES,
    BLOCK_THREADS,
    _emit_quant_block_loop,
    _quant_layout,
    _token_multidest_scale_base,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)

N_ROUTED = 512
TOPK = 10
SLOTS = TOPK + 1
EXPERTS = N_ROUTED + 1
LOGIT_STRIDE = N_ROUTED + 16
WAVE = 32
WAVES_PER_BLOCK = BLOCK_THREADS // WAVE
# A cluster routes every token (one per wave) and a cluster has at most 16 workgroups.
MAX_BLOCKS = 16
MAX_WAVES = WAVES_PER_BLOCK * MAX_BLOCKS
MAX_TOKENS = MAX_WAVES
# Up to this many tokens every workgroup routes all of them (one per wave): no id exchange,
# no cluster barrier. (Two tokens per wave at M 16 measured slower than the cluster path.)
REDUNDANT_TOKENS = WAVES_PER_BLOCK
MASK_DWORDS = MAX_TOKENS // 32
MASK_WORDS = N_ROUTED * MASK_DWORDS
# Every wave scans the routed experts itself, EXPERTS_PER_LANE consecutive ones per lane.
EXPERTS_PER_LANE = N_ROUTED // WAVE
MAX_ROUTES = MAX_TOKENS * SLOTS
# Ids a lane takes per load when a workgroup reads all of them back.
IDS_PER_LOAD = 4
ID_LOADS = -(-MAX_ROUTES // (BLOCK_THREADS * IDS_PER_LOAD))
LOG2E = 1.4426950408889634

assert MASK_WORDS % BLOCK_THREADS == 0 and EXPERTS_PER_LANE * WAVE == N_ROUTED


@fx.struct
class _FrontendStorage:
    # bit t % 32 of masks[e * mask_dwords + t // 32]: token t routes to routed expert e
    # (mask_dwords = ceil(M / 32) of the build, at most MASK_DWORDS).
    masks: fx.Array[fx.Int32, MASK_WORDS, 16]
    # ids[t * 11 + k]: expert of slot k of token t (all M tokens, in every workgroup).
    ids: fx.Array[fx.Int32, MAX_ROUTES, 16]
    # starts[w * 512 + e]: tile-aligned start of routed expert e, written and read only by
    # wave w (each wave runs the same scan, so no barrier is needed after it).
    starts: fx.Array[fx.Int32, WAVES_PER_BLOCK * N_ROUTED, 16]


def _lds_atomic_or_i32(ptr, value):
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp._or,
        ptr.llvm_ptr,
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


def _wave_max_i32(x):
    for dist in (16, 8, 4, 2, 1):
        x = fx.max(x, x.shuffle_xor(fx.Int32(dist), fx.Int32(WAVE)))
    return x


def _sort_descending(keys):
    """Batcher's merge exchange over a power-of-two list of values."""
    keys = list(keys)
    n = len(keys)
    p = n // 2
    while p > 0:
        q, r, d = n // 2, 0, p
        while True:
            for i in range(n - d):
                if i & p == r:
                    a, b = keys[i], keys[i + d]
                    keys[i], keys[i + d] = fx.max(a, b), fx.min(a, b)
            if q == p:
                break
            d, q, r = q - p, q // 2, p
        p //= 2
    return keys


def _rank_below(masks, e, t, mask_dwords):
    """Tokens below token ``t`` routed to routed expert ``e``: its row within the expert."""
    t_word = t >> 5
    below = (fx.Uint32(1) << (t & 31)) - 1
    rank = fx.Uint32(0)
    for d in range_constexpr(mask_dwords):
        word = fx.Uint32(masks[e * mask_dwords + d])
        part = (fx.Uint32(d) < t_word).select(
            word, (fx.Uint32(d) == t_word).select(word & below, fx.Uint32(0))
        )
        rank = rank + fx.Uint32(fx.ctpop(fx.Int32(part)))
    return rank


def _load_logits(l_rsrc, token, m_u, lane):
    """Issue the loads of one token's logits (lane: columns 16 lane .. 16 lane + 15, and
    the shared-gate logit). A wave past the last token loads token 0 (stores masked)."""
    valid = token < m_u
    token_eff = valid.select(token, fx.Uint32(0))
    row_dw = fx.Int32(token_eff) * LOGIT_STRIDE
    col0 = fx.Int32(lane) * 16
    raws = [
        buffer_ops.buffer_load(l_rsrc, row_dw + col0 + q * 4, vec_width=4, dtype=T.i32)
        for q in range_constexpr(4)
    ]
    shared_raw = buffer_ops.buffer_load(
        l_rsrc, row_dw + N_ROUTED, vec_width=1, dtype=T.i32
    )
    return raws, shared_raw, valid, token_eff


def _route_topk(raws, shared_raw, lane, shared_scale):
    """The Gluon router's top-10 softmax of one token: lane k < 10 gets (id, weight) of
    slot k, lane 10 the shared expert's (512, sigmoid(shared logit) * scale)."""
    c0_i32 = fx.Int32(0)
    col0 = fx.Int32(lane) * 16
    keys = []
    for q in range_constexpr(4):
        vec = fx.Vector(raws[q])
        for j in range_constexpr(4):
            bits = fx.Int32(vec[j])
            # Order-preserving 16-bit code of the BF16 value, -0.0 tied to +0.0;
            # 65535 - id below it, so the max is the largest logit, lowest id.
            h = (bits >> 16) & 0xFFFF
            h = (h == 0x8000).select(c0_i32, h)
            o = (h >= 0x8000).select(fx.Int32(0xFFFF) - h, h | 0x8000)
            keys.append((o - 0x8000) * 65536 + (fx.Int32(65535 - (q * 4 + j)) - col0))
    shared_logit = fx.Int32(shared_raw).bitcast(fx.Float32)

    # A lane's keys in order: each pass then only looks at the lanes' first ones, and the
    # lane that held the largest moves its list up.
    keys = _sort_descending(keys)[:TOPK]
    ids_k = []
    e_k = []
    denom = fx.Float32(0.0)
    lmax = None
    for k in range_constexpr(TOPK):
        kmax = _wave_max_i32(keys[0])
        idx = fx.Int32(65535) - (kmax & 0xFFFF)
        ob = (kmax >> 16) + 0x8000
        hb = (ob >= 0x8000).select(ob & 0x7FFF, fx.Int32(0xFFFF) - ob)
        val = (hb << 16).bitcast(fx.Float32)
        if const_expr(k == 0):
            lmax = val
        e = fx.exp2((val - lmax) * fx.Float32(LOG2E))
        denom = denom + e
        ids_k.append(idx)
        e_k.append(e)
        if const_expr(k + 1 < TOPK):
            taken = keys[0] == kmax
            keys = [taken.select(b, a) for a, b in zip(keys, keys[1:])]
    inv = fx.Float32(1.0) / denom
    sig = (
        fx.Float32(1.0)
        / (fx.Float32(1.0) + fx.exp2(shared_logit * fx.Float32(-LOG2E)))
        * shared_scale
    )
    my_id = fx.Int32(N_ROUTED)
    my_w = sig
    for k in range_constexpr(TOPK):
        is_k = fx.Int32(lane) == k
        my_id = is_k.select(ids_k[k], my_id)
        my_w = is_k.select(e_k[k] * inv, my_w)
    return (my_id, my_w)


def frontend_launch_shape(m: int, block_iters: int):
    """Launch and build parameters at m tokens: (workgroups per cluster, clusters,
    redundant routing, id_loads, mask_dwords). A quant unit is one token's K group of
    ``block_iters``, one per wave. Up to REDUNDANT_TOKENS every workgroup routes all
    tokens (one per wave) and is its own cluster; above, every cluster of ceil(m / 8)
    workgroups routes all m tokens (one per wave). Either way every cluster plans all m
    tokens itself, and the quant units are spread over all clusters' waves."""
    redundant = m <= REDUNDANT_TOKENS
    bpc = 1 if redundant else -(-m // WAVES_PER_BLOCK)
    clusters = -(-(m * block_iters) // (bpc * WAVES_PER_BLOCK))
    id_loads = -(-(m * SLOTS) // (BLOCK_THREADS * IDS_PER_LOAD))
    mask_dwords = -(-m // 32)
    return bpc, clusters, redundant, id_loads, mask_dwords


@functools.cache
def build_qwen38_moe_frontend_module(
    feat_dim: int,
    wmma_rep: int,
    quant_mode: str,
    redundant: bool,
    id_loads: int = ID_LOADS,
    mask_dwords: int = MASK_DWORDS,
):
    """The plan sized for M tokens: ``id_loads`` = ceil(11 M / 1024), ``mask_dwords`` =
    ceil(M / 32)."""
    assert 1 <= id_loads <= ID_LOADS and 1 <= mask_dwords <= MASK_DWORDS
    L = _quant_layout(feat_dim, quant_mode, wmma_rep)
    if not L.use_pk8 or L.warps_per_block != WAVES_PER_BLOCK:
        raise NotImplementedError("the Qwen3.8 MoE front end needs gfx1250 pk8, wave32")
    n_groups = L.block_iters
    module_name = (
        f"qwen38_moe_frontend_fd{feat_dim}_r{wmma_rep}_{quant_mode}_{L.native_tag}"
        f"{'_red' if redundant else ''}_il{id_loads}_md{mask_dwords}"
    )

    @flyc.kernel(name=module_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def frontend_kernel(
        logits: fx.Pointer,  # (M, LOGIT_STRIDE) f32
        hidden: fx.Pointer,  # (M, feat_dim) bf16
        ids_out: fx.Pointer,  # (M * SLOTS,) i32
        wts_out: fx.Pointer,  # (M * SLOTS,) f32
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,  # (EXPERTS,) i32
        rows_out: fx.Pointer,  # (M * SLOTS,) i32
        ids_scr: fx.Pointer,  # ((clusters - 1) * M * SLOTS,) i32: other clusters' ids
        m: Int32,
        tile_m: Int32,
        shared_scale: fx.Float32,
        bpc: Int32,
    ):
        i32 = T.i32
        f32 = T.f32
        c0_i32 = fx.Int32(0)
        c16_i32 = fx.Int32(16)

        tid = fx.Uint32(fx.thread_idx.x)
        bid = fx.Uint32(fx.block_idx.x)
        # Cluster cid's workgroup lbid; clusters are independent (no cross-cluster sync).
        cid = bid // fx.Uint32(bpc)
        lbid = bid - cid * fx.Uint32(bpc)
        wave = fx.Uint32(rocdl.readfirstlane(i32, fx.Uint32(tid // WAVE)))
        lane = tid - wave * WAVE
        m_u = fx.Uint32(m)
        n_routes = fx.Int32(m) * SLOTS
        block_in_wave = lane // fx.Uint32(L.lanes_per_mx_block)
        lane_in_block = lane - block_in_wave * L.lanes_per_mx_block

        # ---- this wave's quant unit: its hidden slice loaded first, used last ----
        h_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(hidden)), num_records_bytes=fx.Int32(m) * (feat_dim * 2)
        )
        # Unit u is K group u % n_groups of token u // n_groups (dead past the last token).
        unit = bid * WAVES_PER_BLOCK + wave
        q_ok = unit < m_u * n_groups
        unit_eff = q_ok.select(unit, fx.Uint32(0))
        q_tok = unit_eff // n_groups
        grp = unit_eff - q_tok * n_groups
        col = (
            grp * L.mx_blocks_per_wave_iter + block_in_wave
        ) * 32 + lane_in_block * L.elems_per_lane
        hidden_data = buffer_ops.buffer_load(
            h_rsrc,
            fx.Int32(q_tok * (feat_dim // 2) + (col >> 1)),
            vec_width=4,
            dtype=i32,
        )

        # This wave's logits, issued before the first barrier (which waits for every
        # outstanding load).
        l_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(logits)),
            num_records_bytes=fx.Int32(m) * (LOGIT_STRIDE * 4),
        )
        if const_expr(redundant):
            tokens = [wave]
        else:
            tokens = [lbid * WAVES_PER_BLOCK + wave]
        loaded = [_load_logits(l_rsrc, t, m_u, lane) for t in tokens]

        lds = fx.SharedAllocator().allocate(_FrontendStorage).peek()
        masks = lds.masks.ptr
        ids_lds = lds.ids.ptr
        starts = lds.starts.ptr
        for j in range_constexpr(N_ROUTED * mask_dwords // BLOCK_THREADS):
            masks[tid + j * BLOCK_THREADS] = c0_i32
        if const_expr(redundant):
            # The routing lanes set their tokens' mask bits right after the top-k.
            gpu.barrier()

        # ---- top-k of one token per wave (the Gluon router's route phase) ----
        routed_tokens = [
            _route_topk(raws, shared_raw, lane, shared_scale) + (valid, token_eff)
            for raws, shared_raw, valid, token_eff in loaded
        ]
        wts_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(ptrtoint(wts_out)), num_records_bytes=n_routes * 4
        )
        if const_expr(redundant):
            # Every workgroup has all ids; workgroup 0 stores them.
            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(ids_out)), num_records_bytes=n_routes * 4
            )
            for my_id, my_w, valid, token_eff in routed_tokens:
                slot_ok = valid & (lane < SLOTS)
                route_off = fx.Int32(token_eff) * SLOTS + fx.Int32(lane)
                store_ok = slot_ok & (bid == 0)
                buffer_ops.buffer_store(my_id, ids_rsrc, route_off, mask=store_ok)
                buffer_ops.buffer_store(my_w, wts_rsrc, route_off, mask=store_ok)
                if slot_ok:
                    ids_lds[route_off] = my_id
                if valid & (lane < TOPK):
                    _lds_atomic_or_i32(
                        masks + (my_id * mask_dwords + fx.Int32(token_eff >> 5)),
                        fx.Int32(1) << fx.Int32(token_eff & 31),
                    )
            gpu.barrier()
        else:
            my_id, my_w, valid, token_eff = routed_tokens[0]
            slot_ok = valid & (lane < SLOTS)
            route_off = fx.Int32(token_eff) * SLOTS + fx.Int32(lane)
            # Cluster 0 exchanges its ids through ids_out (the output), cluster c > 0
            # through its own slice c - 1 of ids_scr; only cluster 0 stores the weights.
            x_base = (cid == 0).select(
                fx.Int64(ptrtoint(ids_out)),
                fx.Int64(ptrtoint(ids_scr))
                + (fx.Int64(cid) - 1) * fx.Int64(n_routes) * 4,
            )
            ids_rsrc = buffer_ops.create_buffer_resource_from_addr(
                x_base, num_records_bytes=n_routes * 4
            )
            buffer_ops.buffer_store(my_id, ids_rsrc, route_off, mask=slot_ok)
            buffer_ops.buffer_store(
                my_w, wts_rsrc, route_off, mask=slot_ok & (cid == 0)
            )
            # Publish the ids to the cluster and see the other workgroups'.
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Release)
            cluster.cluster_barrier()
            fx.memory_fence(syncscope="cluster", ordering=fx.AtomicOrdering.Acquire)

            # All ids into LDS and the per-expert token bitmask, in one round of loads.
            # A load past the end moves back to end with the ids, and the lane skips
            # those that belong to others.
            firsts = [
                fx.Int32(tid + it * BLOCK_THREADS) * IDS_PER_LOAD
                for it in range_constexpr(id_loads)
            ]
            bases = [fx.min(first, n_routes - IDS_PER_LOAD) for first in firsts]
            id_vecs = [
                fx.Vector(
                    buffer_ops.buffer_load(
                        ids_rsrc, base, vec_width=IDS_PER_LOAD, dtype=i32
                    )
                )
                for base in bases
            ]
            for first, base, id_vec in zip(firsts, bases, id_vecs):
                for q in range_constexpr(IDS_PER_LOAD):
                    j = base + q
                    e_j = fx.Int32(id_vec[q])
                    t_j = fx.Uint32(j) // SLOTS
                    k_j = fx.Uint32(j) - t_j * SLOTS
                    live = j >= first
                    if live:
                        ids_lds[j] = e_j
                    if live & (k_j < TOPK):
                        _lds_atomic_or_i32(
                            masks + (e_j * mask_dwords + fx.Int32(t_j >> 5)),
                            fx.Int32(1) << fx.Int32(t_j & 31),
                        )
            gpu.barrier()

        # ---- plan: every wave scans the routed experts itself (lane l: experts l + 32 i, so
        # the mask reads are bank-conflict free) into its own starts slice: counts from the
        # masks, the tile-aligned exclusive prefix of the tp_psum scan; the shared expert
        # follows the routed ones, one row per token.
        # tile_m is a power of two (host-checked): round up by mask.
        tile_mask = fx.Uint32(tile_m) - 1
        tile_floor = fx.Uint32(0) - fx.Uint32(tile_m)
        w_starts = starts + fx.Int32(wave * N_ROUTED)
        counts = []
        aligned = []
        for i in range_constexpr(EXPERTS_PER_LANE):
            cnt = fx.Uint32(0)
            for d in range_constexpr(mask_dwords):
                cnt = cnt + fx.Uint32(
                    fx.ctpop(fx.Int32(masks[(lane + i * WAVE) * mask_dwords + d]))
                )
            counts.append(cnt)
            aligned.append(fx.Int32((cnt + tile_mask) & tile_floor))
        # Expert order is i-major: one wave scan per i (a butterfly of xor shuffles, which
        # lower to DPP; shuffle_up would be an LDS round trip per step), whose block total
        # ends up in every lane, plus the running total of the rows before expert 32 i.
        inclusive = list(aligned)
        totals = list(aligned)
        for offset in range_constexpr(1, WAVE):
            if const_expr((offset & (offset - 1)) != 0):
                continue
            upper = (lane & fx.Uint32(offset)) != fx.Uint32(0)
            for i in range_constexpr(EXPERTS_PER_LANE):
                peer = fx.shuffle_xor(totals[i], offset, WAVE)
                inclusive[i] = inclusive[i] + upper.select(peer, fx.Int32(0))
                totals[i] = totals[i] + peer
        base = fx.Int32(0)
        e_start = []
        for i in range_constexpr(EXPERTS_PER_LANE):
            e_start.append(base + inclusive[i] - aligned[i])
            base = base + totals[i]
        shared_start = base
        for i in range_constexpr(EXPERTS_PER_LANE):
            w_starts[lane + i * WAVE] = e_start[i]
        if (bid == 0) & (wave == 0):
            p_t = ptr_buf_tensor(psum_out)
            for i in range_constexpr(EXPERTS_PER_LANE):
                p_t[lane + i * WAVE] = e_start[i] + fx.Int32(counts[i])
            if lane == 0:
                p_t[N_ROUTED] = shared_start + fx.Int32(m)
        # Other lanes of this wave read these starts below (LDS runs in order within a
        # wave); the fence only keeps the compiler from hoisting those reads.
        fx.memory_fence(syncscope="wavefront", ordering=fx.AtomicOrdering.AcqRel)

        # ---- the 11 rows of this wave's quant token: lane k computes row k ----
        k_own = (lane < SLOTS).select(lane, fx.Uint32(SLOTS - 1))
        own_routed = k_own < TOPK
        e_own = own_routed.select(
            fx.Uint32(ids_lds[q_tok * SLOTS + k_own]), fx.Uint32(0)
        )
        row_own = own_routed.select(
            fx.Uint32(w_starts[e_own]) + _rank_below(masks, e_own, q_tok, mask_dwords),
            fx.Uint32(shared_start) + q_tok,
        )
        # ---- quant: each unit's K group to its token's 11 rows ----
        rows = [
            fx.Uint32(
                rocdl.readlane(
                    i32, fx.Int32(row_own).ir_value(), fx.Int32(k).ir_value()
                )
            )
            for k in range_constexpr(SLOTS)
        ]
        scales = [
            _token_multidest_scale_base(
                row,
                fx.Int32(L.rows_per_tile),
                fx.Int32(L.dst_scale_dwords_per_row),
                c16_i32,
            )
            for row in rows
        ]
        scale_records = q_ok.select(fx.Int32(_SCALE_RSRC_MAX_BYTES), c0_i32)
        qc = SimpleNamespace(
            i32=i32,
            f32=f32,
            block_iters=1,
            mx_group_base=fx.Int32(grp),
            payload_base=fx.Int64(ptrtoint(grouped_payload)),
            payload_bytes_per_row=L.payload_bytes_per_row,
            hidden_base=fx.Int64(ptrtoint(hidden)),
            feat_bytes_per_row=feat_dim * 2,
            feat_row_i32=q_tok,
            payload_num_records=q_ok.select(fx.Int32(L.payload_bytes_per_row), c0_i32),
            prequantized=False,
            payload_dwords_per_lane=L.payload_bytes_per_lane // 4,
            src_scale_base=fx.Int64(0),
            src_scale_bytes_per_row=0,
            mx_blocks_per_wave_iter=L.mx_blocks_per_wave_iter,
            mx_blocks_per_row=L.mx_blocks_per_row,
            amax_shuffle_dists=L.amax_shuffle_dists,
            is_fp8=L.is_fp8,
            use_native=L.use_native,
            use_pk8=L.use_pk8,
            mx_dtype=L.mx_dtype,
            c0_i32=c0_i32,
            c1_i32=fx.Int32(1),
            c4_i32=fx.Int32(4),
            c23_i32=fx.Int32(23),
            c254_i32=fx.Int32(254),
            c0_f32=fx.Float32(0.0),
            c_wave=fx.Int32(WAVE),
            c_elems_per_lane=fx.Int32(L.elems_per_lane),
            c_payload_bytes_per_block=fx.Int32(L.payload_bytes_per_block),
            c_payload_bytes_per_lane=fx.Int32(L.payload_bytes_per_lane),
            c_wmma_rep=fx.Int32(wmma_rep),
            block_in_wave=block_in_wave,
            lane_in_block=lane_in_block,
            is_block_lead=lane_in_block == c0_i32,
            payload_dests=[SimpleNamespace(payload_row_i32=row) for row in rows],
            dests=[
                SimpleNamespace(payload_row_i32=row, scale_row_dword_base=sc)
                for row, sc in zip(rows, scales)
            ],
            scale_t=ptr_buf_tensor(
                grouped_scale, fx.Int8, num_records_bytes=scale_records
            ),
            scale_rsrc=buffer_ops.create_buffer_resource_from_addr(
                fx.Int64(ptrtoint(grouped_scale)), num_records_bytes=scale_records
            ),
            scale_pack_dwords=L.lanes_per_mx_block == 4,
            hidden_chunks=1,
            chunk_prefetch=None,
            # The emitter's one slice load: the one issued at kernel start.
            hidden_lds_load=lambda _idx, _off: hidden_data,
            hidden_lds_idx=None,
            hidden_lds_row_off=c0_i32,
            hidden_slot_bytes=0,
        )
        _emit_quant_block_loop(qc)

        # ---- rows_out: one route per thread of the grid (at least 320 M threads >= 11 M) ----
        j = fx.Int32(bid * BLOCK_THREADS + tid)
        live = j < n_routes
        jc = live.select(j, c0_i32)
        t_j = fx.Uint32(jc) // SLOTS
        k_j = fx.Uint32(jc) - t_j * SLOTS
        routed = k_j < TOPK
        e_c = routed.select(fx.Uint32(ids_lds[jc]), fx.Uint32(0))
        row = routed.select(
            fx.Uint32(w_starts[e_c]) + _rank_below(masks, e_c, t_j, mask_dwords),
            fx.Uint32(shared_start) + t_j,
        )
        if live:
            r_t = ptr_buf_tensor(rows_out)
            r_t[jc] = fx.Int32(row)

    @flyc.jit
    def launch_frontend(
        logits: fx.Pointer,
        hidden: fx.Pointer,
        ids_out: fx.Pointer,
        wts_out: fx.Pointer,
        grouped_payload: fx.Pointer,
        grouped_scale: fx.Pointer,
        psum_out: fx.Pointer,
        rows_out: fx.Pointer,
        ids_scr: fx.Pointer,
        m: fx.Int32,
        tile_m: fx.Int32,
        shared_scale: fx.Float32,
        bpc: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        frontend_kernel(
            logits,
            hidden,
            ids_out,
            wts_out,
            grouped_payload,
            grouped_scale,
            psum_out,
            rows_out,
            ids_scr,
            m,
            tile_m,
            shared_scale,
            bpc,
        ).launch(
            grid=(fx.Int64(blocks), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            cluster=(bpc, 1, 1),
        )

    launch_frontend.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch_frontend


def qwen38_frontend_geometry(token_num: int, q_dtype_a, inter_dim: int = 640) -> dict:
    """(wmma_rep, row alignment, contiguous_m) the Qwen3.8-Flash-Next grouped MoE call uses
    at ``token_num`` rows with experts ``inter_dim`` wide (as padded); the grouped call
    re-derives them and ignores a front end built with different ones."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.flydsl import grouped_moe_gfx1250 as agm

    _, tdm_kw = agm.resolve_tdm_tiles(
        csv_token_count=token_num,
        split_m=None,
        model_dim=2560,
        inter_dim=inter_dim,
        experts=EXPERTS,
        topk=SLOTS,
        activation=ActivationType.Silu,
        dtype=dtypes.bf16,
        q_dtype_a=q_dtype_a,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=False,
    )
    tile_m = int(tdm_kw.get("tile_m", agm.TDM_TILE_M))
    tile_m2 = int(tdm_kw.get("tile_m2", tile_m))
    wmma_rep = agm.get_wmma_m_rep(
        tile_m,
        int(tdm_kw.get("tile_n", 256)),
        int(tdm_kw.get("m_warp", 1)),
        int(tdm_kw.get("n_warp", agm.TDM_N_WARP)),
        "gemm1",
    )
    align = max(tile_m, tile_m2)
    routes = token_num * SLOTS
    contiguous_m = max(
        align,
        agm._tdm_align_up(
            min(
                routes + EXPERTS * align - SLOTS,
                routes + min(EXPERTS, routes) * (align - 1),
            ),
            align,
        ),
    )
    return dict(wmma_rep=wmma_rep, align=align, contiguous_m=contiguous_m)


def qwen38_moe_frontend(
    logits: torch.Tensor,
    hidden: torch.Tensor,
    shared_scale: float,
    *,
    wmma_rep: int,
    align: int,
    contiguous_m: int,
    quant_mode: str = "fp8",
) -> dict:
    """Route + plan + quant for ``hidden`` (M, 2560) bf16 from the router logits (M, 528).

    Returns topk_ids (M, 11) int32, topk_weights (M, 11) f32, payload (1, contiguous_m, Pb),
    scale (1, contiguous_m // wmma_rep, K // 32 * wmma_rep), psum (513,), rows_out (M * 11,),
    plus the geometry it was built with."""
    m, feat_dim = hidden.shape
    assert 1 <= m <= MAX_TOKENS, f"front end takes 1..{MAX_TOKENS} rows, got {m}"
    assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
    assert logits.dtype == torch.float32 and tuple(logits.shape) == (m, LOGIT_STRIDE)
    assert logits.is_contiguous()
    assert contiguous_m % (16 * wmma_rep) == 0
    assert align & (align - 1) == 0, f"row alignment {align} must be a power of two"
    dev = hidden.device
    numel = m * SLOTS
    # Padded like the Gluon router's ids, for consumers that read whole 1024 blocks.
    ids = torch.empty(-(-numel // 1024) * 1024, dtype=torch.int32, device=dev)
    wts = torch.empty((m, SLOTS), dtype=torch.float32, device=dev)
    pb = feat_dim if quant_mode == "fp8" else feat_dim // 2
    payload = torch.empty((1, contiguous_m, pb), dtype=torch.uint8, device=dev)
    scale = torch.empty(
        (1, contiguous_m // wmma_rep, feat_dim // 32 * wmma_rep),
        dtype=torch.uint8,
        device=dev,
    )
    psum = torch.empty(EXPERTS, dtype=torch.int32, device=dev)
    rows_out = torch.empty(numel, dtype=torch.int32, device=dev)
    bpc, clusters, redundant, id_loads, mask_dwords = frontend_launch_shape(
        m, _quant_layout(feat_dim, quant_mode, wmma_rep).block_iters
    )
    ids_scr = torch.empty(
        max(clusters - 1, 1) * numel if not redundant else 1,
        dtype=torch.int32,
        device=dev,
    )
    _run_compiled(
        build_qwen38_moe_frontend_module(
            feat_dim, wmma_rep, quant_mode, redundant, id_loads, mask_dwords
        ),
        ptr_arg(logits),
        ptr_arg(hidden),
        ptr_arg(ids),
        ptr_arg(wts),
        ptr_arg(payload),
        ptr_arg(scale),
        ptr_arg(psum),
        ptr_arg(rows_out),
        ptr_arg(ids_scr),
        m,
        align,
        float(shared_scale),
        bpc,
        clusters * bpc,
        current_stream_arg(),
    )
    return dict(
        kind="fe",
        topk_ids=ids[:numel].view(m, SLOTS),
        topk_weights=wts,
        payload=payload,
        scale=scale,
        psum=psum,
        rows_out=rows_out,
        hidden_ptr=hidden.data_ptr(),
        quant_mode=quant_mode,
        wmma_rep=wmma_rep,
        align=align,
        contiguous_m=contiguous_m,
        experts=EXPERTS,
    )
