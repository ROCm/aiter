# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The pipelined attention core shared by the two gfx1250 m32x8 FMHA prefill kernels.

``fmha_fwd_prefill_a16w16_m32x8`` (16-bit) and ``fmha_fwd_prefill_a8w8_m32x8`` (8-bit)
run the same machine: the fused PV+QK gemm and its LDS->VGPR ring, the online softmax,
the prologue, the multi-KV-tile and one-KV-tile compute cores, and the gemm's
free-WMMA-slot scheduler (``_gemm_tap``). What differs between them is element types --
the managers, the wmma intrinsics, how P is narrowed, whether the softmax scale rides
in Q -- plus which scheduling features each turns on. A kernel states all of that once
in an ``FmhaSpec`` and calls this module through it.

Small helpers and constants both kernels and this module read (barriers, the ring
driver, reductions, the O manager, the KV policies) stay in ``fmha_utils``.
"""

import dataclasses
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, gpu, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.jit.utils.chip_info import get_lds_capacity_bytes

from ..kernels_common import LOG2E
from .fmha_buffer_managers import (
    GATHER_INDEX_BITS,
    GATHER_ROWS,
    ProducerCtx,
    _ir,
    tdm_issue_views,
    tdm_view_from_values,
    tdm_view_values,
)
from .fmha_utils import (
    _SG_LDSDMA,
    _SG_SALU,
    _SG_VALU,
    LDS_CHUNK_BYTES,
    LDS_QO_BYTES,
    NUM_WAVES,
    WAVE_SIZE,
    WMMA_ISSUE_CYCLES,
    WMMA_M,
    WMMA_N,
    _bar_arrive,
    _bare_barrier,
    _block_m,
    _concat,
    _ContiguousKVPolicy,
    _copy_fence,
    _copy_wait,
    _epi_state,
    _fake_use,
    _keepalive,
    _keepalive_sgpr,
    _kv_drain_depths,
    _lane_id,
    _load_sink_logit,
    _m_tile_idx,
    _nbar_join,
    _o_pack,
    _o_unpack,
    _packed_tile_indices,
    _PagedKVPolicy,
    _ring_drive,
    _ring_num_prefetch,
    _setprio_inc_wg,
    _to_vgpr,
    _tree_reduce_multi,
    _wg_kv_span,
    _zero_slot,
    exp2_fastmath,
    fadd_fastmath,
    fadd_no_reassoc,
    fmax_fastmath,
    fmul_fastmath,
    fsub_fastmath,
    permute_xor,
    schedule_bank,
)

# ---- PV+QK ring defaults, shared by both siblings ----
# LDS->VGPR ring for the fused PV+QK WMMA stream (``_pv_qk_gemm``). Holds only RING loads
# live at 4 VGPR each, num_prefetch = RING - 2*LAG in flight, instead of bursting a whole
# tile before the first wmma. Keep RING a multiple of 4 -- an odd wrap flips slot parity,
# costing a cycle on half the wmma.
PVQK_LAG = 2
# Loads per refill burst in the PV+QK ring. The gemm's inter-wmma gaps pay an
# s_set_vgpr_msb toggle OUT to the ds_load destination bank and back IN for the wmma
# (0x400 <-> 0x4 in the dumps); at the default 2-loads-per-fragment cadence that toggle
# pair is amortised over only 2 loads. Batching the refill spreads it over more. 0 keeps
# the per-fragment cadence.
PVQK_REFILL_BURST = 4
# Stop pinning the gemm with a sched_barrier after every wmma and let the scheduler place
# the stream. The stretch waits keep their fences, so the ring's depths still hold. On its
# own this is a WIN -- the compiler packs VOPD better and needs fewer registers once it is
# allowed to move things.
PVQK_UNFENCE_GEMM = True


def _pv_qk_gemm(
    *,
    v_emit,
    k_emit,
    p_list,
    q_frags_list,
    v_hdim,
    n_block,
    warp_type,
    o_acc_list=None,
    head=None,
    ring,
    wmma_pv,
    wmma_qk,
    ring_lag=PVQK_LAG,
    vld_per_frag=2,
    refill_burst=PVQK_REFILL_BURST,
    phase="pvqk",
    tap=None,
    user_data=None,
    unfence=False,
    describe=False,
):
    """GEMM2(u-1) then GEMM1(u) driven by ONE ring over the concatenated V-then-K
    fragment streams, for all num_q_tiles q-WMMA-tiles this wave owns.

    V and K are shared across the q-tiles, so each fragment is shuffled once and fed into
    num_q_tiles independent WMMA chains. Consumption stays strictly sequential -- a full PV pass
    then a full QK pass -- so P dies before the first QK wmma and the two accumulator sets
    are never co-live. What the single ring buys is the refill window: the K loads for
    QK(u) issue ~NP/2 fragments before the transition, while PV's wmma stream still runs.

    GEMM2, O^T = V^T @ P^T, D[M=d, N=q]: **A = V^T** (src_a, transpose-loaded via
    ds_load_tr16_b128, two V-tiles (kv, kv+16) shuffled) and **B = P^T** (src_b, two
    softmax tiles p[2*k_tile_idx], p[2*k_tile_idx+1]). Contracts kv in ``num_contract_tiles = n_block//WMMA_K`` tiles and
    produces ``d_tiles = v_hdim//WMMA_M`` d-tiles on the M axis. Lane ``l`` element ``si``
    of tile ``d_tile_idx`` holds O[q = l%16, d = d_tile_idx*WMMA_M + (l//16)*8 + si] -- the OManager
    fragment layout.

    GEMM1, S^T = K @ Q^T: **K = A-operand**, **Q = B-operand**. Contracts d in
    ``num_k_tiles = qk_hdim//WMMA_K`` tiles and produces ``num_kv_frags = n_block//WMMA_N`` kv-tiles. Lane
    ``l`` element ``si`` holds S^T[kv = kv_tile*WMMA_N + (l//16)*8 + si, q = l%16] (kv on
    the C-row / M axis, q on the C-col / N axis; GPU-verified). Each K fragment is the two
    16-col halves of a d-tile shuffled into a v16 matching the Q frag layout.

    ``p_list``/``q_frags_list``/``o_acc_list`` are length-num_q_tiles lists: per q-tile its bf16 P^T
    B-operands, its num_k_tiles v16-bf16 Q fragments, and (or None) its running ``d_tiles`` v8-f32
    O accumulator, already rescaled by ``corr``, which PV accumulates onto online.
    ``v_emit(j)``/``k_emit(j)`` emit the j-th V transpose-load / K ds_load of the resident
    block in flat ``(d_tile_idx, k_tile_idx, half)`` and ``(kv, d_tile_idx, half)`` order; ``_ring_drive`` calls
    them on demand. ``head`` adopts the NP-deep prefetch the caller issued before softmax,
    so that latency still hides under the softmax VALU.

    ``wmma_pv(v_frag, p_frag, acc)`` / ``wmma_qk(k_frag, q_frag, acc)`` emit one WMMA of
    each gemm; they carry the operand element types, which is all that differs between
    the 16-bit and 8-bit siblings here. ``refill_burst`` is forwarded to ``_ring_drive``.
    The stream ends by handing the high-priority slot to the SIMD-mate
    (``s_setprio_inc_wg``), so the caller's prologue must seed LO and HI at distinct
    priorities.

    Returns ``(out_list, s_acc_list)``: the updated O accumulators, and per q-tile num_kv_frags
    v8-f32 S^T accumulators.
    """
    num_q_tiles = len(p_list)
    d_tiles = v_hdim // WMMA_M
    # Contraction depth follows the V load width: each tile is one WMMA's worth of kv,
    # vld_per_frag transpose loads of 16 rows each (32 kv at 16-bit, 64 at 8-bit).
    num_contract_tiles = n_block // (vld_per_frag * WMMA_N)
    num_kv_frags = n_block // WMMA_N
    num_k_tiles = len(q_frags_list[0])
    # softmax tiles per PV B operand: one per 16 kv rows of the contraction
    num_p_parts = num_kv_frags // num_contract_tiles

    # ``phase`` drops one half of the stream when the caller knows it is dead (the
    # single-KV-tile core runs QK and PV as separate passes around softmax).
    do_pv = phase != "qk"
    do_qk = phase != "pv"
    num_v_frags = d_tiles * num_contract_tiles if do_pv else 0
    num_k_frags = num_kv_frags * num_k_tiles if do_qk else 0
    num_vld = vld_per_frag * num_v_frags

    out_list = [[None] * d_tiles for _ in range(num_q_tiles)]
    if not do_pv:
        out_list = [list(row) for row in o_acc_list]
    s_acc_list = [[None] * num_kv_frags for _ in range(num_q_tiles)]
    p_frags = (
        {}
    )  # (q_tile_idx, k_tile_idx) -> B operand, handed to _ring_drive on its last fragment

    def emit(j):
        return v_emit(j) if j < num_vld else k_emit(j - num_vld)

    def _fence():
        # Source-order pin, dropped under ``unfence`` so the scheduler places the stream.
        if not unfence:
            rocdl.sched_barrier(0)

    def consume(i, *parts, boundary=None):
        # One gap per wmma, handed straight back to the ring's tap. The ring's own refill
        # burst is offered in the gap after this fragment's FIRST wmma, so the loads issue
        # under it instead of ahead of the stream; the tap decides what actually lands.
        def _mid(q_tile_idx):
            if boundary is not None and boundary(q_tile_idx):
                _fence()

        if i < num_v_frags:
            d_tile_idx, k_tile_idx = divmod(i, num_contract_tiles)
            v_frag = _concat(parts)
            for q_tile_idx in range(num_q_tiles):
                acc = out_list[q_tile_idx][d_tile_idx]
                if acc is None:
                    acc = (
                        o_acc_list[q_tile_idx][d_tile_idx]
                        if o_acc_list is not None
                        else fx.full(8, 0.0, fx.Float32)
                    )
                p = p_list[q_tile_idx]
                p_frag = _concat(
                    [p[num_p_parts * k_tile_idx + t] for t in range(num_p_parts)]
                )
                p_frags[(q_tile_idx, k_tile_idx)] = p_frag
                out_list[q_tile_idx][d_tile_idx] = wmma_pv(v_frag, p_frag, acc)
                _fence()
                _mid(q_tile_idx)
            return
        kv, d_tile_idx = divmod(i - num_v_frags, num_k_tiles)
        k_frag = _concat(parts)
        for q_tile_idx in range(num_q_tiles):
            acc = (
                s_acc_list[q_tile_idx][kv]
                if d_tile_idx > 0
                else fx.full(8, 0.0, fx.Float32)
            )
            s_acc_list[q_tile_idx][kv] = wmma_qk(
                k_frag, q_frags_list[q_tile_idx][d_tile_idx], acc
            )
            _fence()
            _mid(q_tile_idx)

    def dies(i):
        # The PV half's B operands die on the final d-tile row, which is where the ring is
        # already refilling for QK. Release them through the ring so the refill sees one
        # WAR distance, not two.
        if i >= num_v_frags:
            return ()
        d_tile_idx, k_tile_idx = divmod(i, num_contract_tiles)
        if d_tile_idx != d_tiles - 1:
            return ()
        return [
            p_frags.pop((q_tile_idx, k_tile_idx)) for q_tile_idx in range(num_q_tiles)
        ]

    _ring_drive(
        widths=[vld_per_frag] * num_v_frags + [2] * num_k_frags,
        emit=emit,
        consume=consume,
        ring=ring,
        ring_lag=ring_lag,
        head=head,
        dies=dies,
        tap=tap,
        user_data=user_data,
        unfence=unfence,
        describe=describe,
        refill_burst=refill_burst,
    )
    # Hand the high-priority slot to this wave's SIMD-mate, which under anti-phase is
    # entering its own gemm now. Its prologue (TDM issue, address SALU, ring head) then
    # runs at high priority and its wmma chain starts earlier.
    rocdl.sched_barrier(0)
    _setprio_inc_wg(2)
    return out_list, s_acc_list


def _softmax(
    *,
    s_list,
    m_prev_list,
    d_prev_list,
    lane_idx,
    n_block,
    kv_swap_delta,
    kv_pos_base=None,
    q_max_list=None,
    q_min_list=None,
    kv_len=None,
    rescale_threshold,
    defer_rescale=True,
    s_scale=None,
):
    """Online-softmax update for one KV tile, for ALL num_q_tiles q-WMMA-tiles this wave owns.

    Every ``*_list`` argument and return is length num_q_tiles (= num_q_tiles_per_wave). The num_q_tiles rows are
    independent (each owns its S, running m/d and mask bounds) but share the tile's K/V,
    so processing them together lets ``_tree_reduce_multi`` interleave their max/sum trees
    and dual-issue the combines, hiding each other's cross-lane permute latency. ``s_list`` is
    already in log2 units (the loader folds softmax_scale*LOG2E into Q), so exp is exp2.
    The 8-bit sibling cannot fold the scale into an f8 Q, so it passes ``s_scale``
    (softmax_scale*LOG2E) and S is scaled here instead: once per row on the max, and
    fused into the exp argument.

    ``rescale_threshold`` / ``defer_rescale`` configure the deferred O rescale below;
    the threshold is the kernel's, since an 8-bit P caps how stale m may run.

    Layout (from ``_pv_qk_gemm``): ``s_list[r]`` is ``num_kv_frags = n_block//WMMA_N`` v8-f32
    accumulators; this lane owns query ``q = warp*16 + l%16`` and, in tile ``kv_frag_idx``, kv rows
    ``kv_frag_idx*16 + (l//16)*8 + [0..8)``. The peer lane ``l^16`` holds the other 8-row half of
    the same q, so rows reduce locally over (kv_frag_idx, i) then across ``shuffle_xor(16)``.

    ``kv_swap_delta`` corrects the swapped half-order read: when the wave takes the tile's
    two halves in the other order, slot ``kv_frag_idx`` holds physical kv-tile ``kv_frag_idx ^ (num_kv_frags/2)``,
    so its absolute offset moves by +/- ``n_block/2``. A runtime Int32 (0 on even SIMDs)
    folded into two per-body mask bases rather than into the num_kv_frags per-slot constants.

    Masking (per element, sequence-relative ``kv_pos = kv_pos_base + (l//16)*8 + kv_frag_idx*16 +
    i``; a None bound is skipped): ``q_max_list[r]`` masks ``kv_pos > q_max`` (band upper
    edge ``q_seq + (kv_len-q_len) + window_right``, clamped to ``kv_len-1`` on the last
    tile to fold the tail); ``q_min_list[r]`` masks ``kv_pos < q_min`` (lower edge, minus
    ``window_left``); ``kv_len`` masks ``kv_pos >= kv_len`` and applies only when q_max is
    None (the standalone non-causal tail).

    Returns ``(p, m_new, d_new, corr)`` plus ``rescale_masks``. p is num_kv_frags v8 **f32** P^T =
    exp(S^T - m_new), NOT narrowed to the wmma element type -- the caller places that with
    ``_convert_vectors``. m_new is STALE (== m_prev) when that row's ballot did not fire (FAv4
    §9.1.1), with corr == 1 and d_new = corr*d_prev + rowsum(p). ``rescale_masks`` is the num_q_tiles
    raw ballots (None when deferral is compiled out), for the caller to fold into its one
    branch condition at the use site.
    """
    num_kv_frags = n_block // WMMA_N
    neg_inf = fx.Float32(float("-inf"))
    _defer = defer_rescale and rescale_threshold >= 0.0

    # wmma C layout: lane l owns query l % N, kv half l // N, row-reduce peer l ^ N.
    _KV_HALF_LANES = WMMA_M
    kv_half_idx = lane_idx // fx.Int32(_KV_HALF_LANES)  # 0/1: this lane's kv half

    # Mask base: swapped reads move the low num_kv_frags/2 slots up by n_block/2 and the high slots
    # down, so one base per half absorbs the whole correction and the per-slot term stays
    # the compile-time kv_frag_idx*WMMA_N + i.
    if kv_pos_base is not None:
        _kv_pos_half_base = kv_pos_base + kv_half_idx * fx.Int32(8)
        _kv_pos_halves = [
            _kv_pos_half_base + kv_swap_delta,
            _kv_pos_half_base - kv_swap_delta,
        ]

    num_q_tiles = len(s_list)
    q_max_list = q_max_list if q_max_list is not None else [None] * num_q_tiles
    q_min_list = q_min_list if q_min_list is not None else [None] * num_q_tiles

    # ---- Pass 1: masked S, flattened (kv_frag_idx, i) order. Built for every row first so the
    # max-trees below emit INTERLEAVED. ----
    s_masked_list = []
    for r in range(num_q_tiles):
        s = s_list[r]
        q_max, q_min = q_max_list[r], q_min_list[r]
        s_masked = []
        for kv_frag_idx in range(num_kv_frags):
            svec = fx.Vector(_ir(s[kv_frag_idx]))
            for i in range(8):
                sval = fx.Float32(svec[i])
                if q_max is not None or q_min is not None or kv_len is not None:
                    kv_pos = _kv_pos_halves[
                        kv_frag_idx >= num_kv_frags // 2
                    ] + fx.Int32(kv_frag_idx * WMMA_N + i)
                    if q_max is not None:
                        ubound = (
                            q_max
                            if kv_len is None
                            else fx.min(q_max, kv_len - fx.Int32(1))
                        )
                        sval = (kv_pos > ubound).select(neg_inf, sval)
                    if q_min is not None:
                        sval = (kv_pos < q_min).select(neg_inf, sval)
                    if kv_len is not None and q_max is None:
                        sval = (kv_pos >= kv_len).select(neg_inf, sval)
                s_masked.append(sval)
        s_masked_list.append(s_masked)

    # ---- Row max: balanced max-trees, interleaved across rows. ----
    max3 = lambda a, b, c: fmax_fastmath(fmax_fastmath(a, b), c)
    local_max_list = _tree_reduce_multi(s_masked_list, max3, fmax_fastmath)

    # ---- Per row: peer reduce + deferred-rescale decision + corr. ----
    m_new_list, corr_list = [], []
    rescale_masks = None if not _defer else []
    for r in range(num_q_tiles):
        m_prev, q_min = m_prev_list[r], q_min_list[r]
        row_max = fmax_fastmath(
            local_max_list[r], permute_xor(local_max_list[r], _KV_HALF_LANES, WAVE_SIZE)
        )
        if s_scale is not None:
            # S is left RAW through mask and max tree so the scale has a single
            # consumer (the exp argument) and folds into it. Valid because the scale is
            # positive: max(c*S) == c*max(S). One multiply per row, not per element.
            row_max = fmul_fastmath(row_max, s_scale)
        m_full = fmax_fastmath(m_prev, row_max)
        # Before the select, so m_prev's last use is the select that overwrites its own
        # carried register -- computing it after forces a copy of m_prev past that update.
        delta = fsub_fastmath(m_prev, m_full)

        # Deferred oaccu rescale: keep m STALE while the running max barely moves, so the
        # caller SKIPS the wide `o_acc *= corr`. The ballot promotes the test to
        # wave-uniform for that branch. `>` lowers to ordered OGT, so a fully-masked
        # lane's -inf - -inf = NaN compares false and never forces a rescale.
        if _defer:
            need = fsub_fastmath(row_max, m_prev) > fx.Float32(
                rescale_threshold * LOG2E
            )
            # Select on the per-lane `need`, not the ballot: every lane owns its own q row
            # (the l<->l^16 pair agrees after the peer reduce), so staleness is per-lane
            # and the ballot is only the caller's branch condition. That leaves the branch
            # as the compare's only other consumer, so the fold sinks to the s_cbranch
            # instead of sitting between the max tree and the exp chain.
            m_new = need.select(m_full, m_prev)
            # Stale row keeps m, so its corr is exp2(0) = 1.
            delta = need.select(delta, fx.Float32(0.0))
            rescale_masks.append(fx.Int32(rocdl.ballot(fx.Int32.ir_type, need)))
        else:
            m_new = m_full

        # log2-domain, so exp2 takes the difference directly. m is seeded to BIG_NEG
        # (finite), so a fully masked row keeps m_new = BIG_NEG -> corr = 1 and
        # p = exp2_fastmath(-inf) = 0, with no (-inf)-(-inf) anywhere and no clamp needed.
        corr = exp2_fastmath(delta)
        m_new_list.append(m_new)
        corr_list.append(corr)

    # ---- Pass 2: p = exp2_fastmath(S - m_new). The subs go out as PACKED math, 8 elements
    # per kv-fragment against a splat of the row's m_new, so each pair is one
    # v_pk_add_f32 with a neg modifier. Scalar subs only reach v_dual_sub_f32 if the
    # scheduler leaves them adjacent, and it does not -- it interleaves them with the exp
    # run, and VOPD is formed after scheduling on adjacency alone, so half of them never
    # pair. Packed math cannot be unpaired. The exp run stays pure TRANS either way: the
    # coexecution hazard is TRANS followed by non-TRANS VALU. ----
    # Raw subf, no ninf fast-math: masked s is -inf and must stay -inf.
    # With ``s_scale`` (8-bit Q cannot carry it) the sub becomes a packed fma against
    # splats of the scale and of -m_new: v_pk_fma_f32, two elements per instruction, and
    # -inf * (positive finite) + finite is still -inf. No ninf fast-math for either form.
    if s_scale is not None:
        scale_splat = fx.full(8, s_scale, fx.Float32)
    diff_list = []
    for r in range(num_q_tiles):
        if s_scale is None:
            m_splat = fx.Vector.filled(8, m_new_list[r], fx.Float32)
        else:
            neg_m_splat = fx.full(
                8, fsub_fastmath(fx.Float32(0.0), m_new_list[r]), fx.Float32
            )
        row = []
        for kv_frag_idx in range(num_kv_frags):
            svec = fx.Vector.from_elements(
                s_masked_list[r][kv_frag_idx * 8 : (kv_frag_idx + 1) * 8], fx.Float32
            )
            if s_scale is None:
                dvec = fx.Vector(arith.subf(_raw(svec), _raw(m_splat)))
            else:
                dvec = fx.fma(svec, scale_splat, neg_m_splat)
            row += [fx.Float32(dvec[i]) for i in range(8)]
        diff_list.append(row)
    p_flat_list = [[exp2_fastmath(d) for d in diff] for diff in diff_list]
    p_list = [
        [
            fx.Vector.from_elements(
                p_flat[kv_frag_idx * 8 : (kv_frag_idx + 1) * 8], fx.Float32
            )
            for kv_frag_idx in range(num_kv_frags)
        ]
        for p_flat in p_flat_list
    ]

    # ---- Row sum: interleaved balanced sum-trees. fadd_t drops reassoc so LLVM's
    # Reassociate does not re-linearize the tree into a serial chain. ----
    add3 = lambda a, b, c: fadd_no_reassoc(fadd_no_reassoc(a, b), c)
    local_sum_list = _tree_reduce_multi(p_flat_list, add3, fadd_no_reassoc)

    d_new_list = []
    for r in range(num_q_tiles):
        d_new_list.append(
            fadd_fastmath(
                fmul_fastmath(corr_list[r], d_prev_list[r]),
                fadd_fastmath(
                    local_sum_list[r],
                    permute_xor(local_sum_list[r], _KV_HALF_LANES, WAVE_SIZE),
                ),
            )
        )
    return p_list, m_new_list, d_new_list, corr_list, rescale_masks


# ---- Pipeline geometry, identical in both siblings ----
# K|V LDS slots the main loop rotates through, and the prefetch distance that follows
# from it: body ``u`` reads V(u-1) from slot 0 and K(u) from slot 1 while tiles u+1 and
# u+2 are in flight into slots 2 and 3, so the tile this body issues is u + (N_KV_PP-2).
# 3 slots (distance 1) left s_wait_tensorcnt exposed; the 4th slot is what buys distance
# 2. Two slots would need V written into the slot this body still reads, which also
# races the carried ring head.
N_KV_PP = 4
KV_PREFETCH_DISTANCE = N_KV_PP - 2
KV_LDS_SPLITS = 2  # halves one K (or V) tile is split into along n_block
# Compile-time Q/K/V loader select. False = V1 (cluster_load_async), True = V2 (TDM,
# HW OOB, far fewer address VGPRs). The two differ only in transport, so this picks a
# class pair and no call site branches on it.
USE_TDM_LOADER = True
# K/V producer specialization: LO issues every K copy, HI every V copy, each wave taking
# one dense n_block/KV_PRODUCER_WARPS row band, so a half's counter tracks one operand.
KV_PRODUCER_WARPS = NUM_WAVES // 2
# Running-max seed: finite big-negative, not -inf, so a fully-masked row keeps m finite
# and softmax's (m_prev - m_new) / fma(s, .., -m) never do -inf arithmetic (NaN).
# exp2_fastmath(big_neg - real) still underflows to 0. Masked scores themselves stay -inf.
BIG_NEG = -1.0e30
# Ring-head loads issued at the END of a body (under the softmax VALU) and carried across
# the back edge, instead of at the top of the body that consumes them. Clamped to
# num_prefetch; 0 restores the un-carried head. Costs 4 VGPR per carried load.
PVQK_HEAD_CARRY = 20


class WarpType(IntEnum):
    """Warp-specialization role (compile-time). gfx1250 pairs wave i with wave i+4 on
    one SIMD; the low half (waves 0..3) and high half (waves 4..7) run different
    main-loop preamble orderings so one wave drives memory while its SIMD-mate computes.

    SIMD parity (wave w -> SIMD w%4) is NOT a role: the swapped KV-half read order
    carries it as a runtime term instead, so the body stays 2-way.
    """

    LO = 0
    HI = 1

    @property
    def is_lo(self):
        return self is WarpType.LO


# Hold each half's ring head out of its SIMD mate's wmma stream, via two named barriers
# so the two events never share a rendezvous with each other or with the phase wall: id 1
# is signalled by the leading half's gemm, id 2 by the lagging half's. Member count is the
# whole workgroup -- 4 waves arrive, 4 arrive-and-wait.
#
# Only worth it where the gemm per KV tile dominates softmax. n_block does NOT cancel:
# the peer reduces, corr, the m/d update and the rescale decision are per ROW, so a wider
# block makes the gemm relatively heavier.
#
# OFF EVERYWHERE at 2.0. The supported (qk, v) pairs score 1.52 at 256/256, 1.14 at
# 128/256 and 256/128, then 0.95 down to 0.39, and 256/256 -- the only pair a workable
# threshold reached -- came out SLOWER with it on: +4.20% at sq=16384 (non-overlapping
# ranges), +2.46% at sq=4096 inside noise, with all 768 correctness rows bit-identical.
# Before lowering this below 1.52, re-fit the op counts against a phase-split trace and
# find out where that 4% goes.
NBAR_LO_WMMA, NBAR_HI_WMMA = 1, 2
SOFTMAX_VALU_PER_ELEM = 5
SOFTMAX_VALU_PER_ROW = 16
WMMA_BOUND_MIN_RATIO = 1.0


def _is_wmma_bound(qk_hdim, v_hdim, n_block, num_q_tiles, wmma_k):
    """Compile-time: is this shape's body paced by the wmma stream or by softmax?

    The ONE pacing classifier. It decides the ring-head named barriers, the leading
    half's narrowed P carry and the lagging half's narrow/head order -- all of which
    are bets on the same thing, so they must not be able to disagree.

    Cycles against VALU ops, not counts against a width: a wmma costs
    WMMA_ISSUE_CYCLES and a softmax element SOFTMAX_VALU_PER_ELEM, and dropping both
    coefficients mis-scales the comparison by their ratio. That is what the old
    ``_wmma_per_kv_tile > n_block`` form did, and it called 256/128 at num_q_tiles=1
    softmax-paced (48 wmma vs n_block 64) where the cycle model and a thread trace
    both say wmma-paced (384 cycles vs 336 VALU).

    ``wmma_k`` is the contraction depth of one wmma (32 at 16-bit, 64 at 8-bit): PV
    contracts n_block and QK contracts qk_hdim in steps of it."""
    wmma_cycles = (
        WMMA_ISSUE_CYCLES
        * num_q_tiles
        * (
            (v_hdim // WMMA_M) * (n_block // wmma_k)
            + (n_block // WMMA_N) * (qk_hdim // wmma_k)
        )
    )
    softmax_valu = num_q_tiles * (
        SOFTMAX_VALU_PER_ELEM * n_block + SOFTMAX_VALU_PER_ROW
    )
    return wmma_cycles > WMMA_BOUND_MIN_RATIO * softmax_valu


# ============================================================================
# Pipelined attention framework, shared by both siblings
# ============================================================================
#
# The prologue, the two compute cores and the gemm's free-WMMA-slot scheduler are the
# same machine at 16 and 8 bit. What differs is the element types -- the managers, the
# wmma intrinsics, how P is narrowed, and whether the softmax scale rides in Q -- plus
# which scheduling features a kernel turns on. A kernel says all of that once, in an
# ``FmhaSpec``, and calls the framework through it.


@dataclasses.dataclass(frozen=True)
class FmhaSpec:
    """One sibling's element-type hooks and scheduling choices.

    The callables take ``dtypes``, the kernel's element-type kwargs exactly as its entry
    point passes them (``elem_dtype`` at 16 bit; ``q_dtype``/``kv_dtype`` at 8 bit):

      build_managers(**geometry, paged=None, **dtypes) -> (q_mgr, k_mgr, v_mgr)
      wmmas(dtypes) -> (wmma_pv, wmma_qk), see ``_pv_qk_gemm``
      narrow(vec_lists, dtypes) -> P narrowed to the PV wmma's B type
      p_zero(dtypes) -> one narrowed zero P fragment (the leading half's seed)
      ring_size(num_q_tiles, qk_hdim, v_hdim) -> PV+QK ring depth

    Flags: ``q_scale_in_loader`` folds softmax_scale*LOG2E into Q (else softmax scales
    S); ``carry_p_narrow`` carries the leading half's P narrowed -- a bool, or a
    ``(num_q_tiles, qk_hdim, v_hdim) -> bool`` callable to choose per config; ``tdm_carry``
    builds each TDM descriptor a body early (``PVQK_TDM_CARRY``); ``tap_tdm`` places the
    leading half's descriptor build and issue in free wmma gaps; ``describe`` hands ring
    stretches and the lagging half's TDM issues to IGroupLP; ``unfence`` drops the
    per-wmma fences inside a stretch; ``pacing`` turns on the wmma-vs-softmax classifier
    (``_is_wmma_bound``) and everything that rides on it, incl. the named barriers;
    ``dnew_tail_fence`` holds the lagging half's softmax tail above its ring head.
    """

    build_managers: object
    wmmas: object
    narrow: object
    p_zero: object
    ring_size: object
    wmma_k: int
    rescale_threshold: float
    defer_rescale: bool = True
    q_scale_in_loader: bool = True
    carry_p_narrow: object = False  # bool, or (num_q_tiles, qk_hdim, v_hdim) -> bool
    tdm_carry: bool = False
    tap_tdm: bool = False
    describe: bool = False
    unfence: bool = False
    pacing: bool = False
    dnew_tail_fence: bool = True


def declares_pacing_barriers(spec, qk_hdim, v_hdim, n_block, num_q_tiles):
    """Whether the multi-tile core joins the ring-head named barriers, so the kernel
    entry must declare them once per kernel (a second declaration renumbers the ids)."""
    return spec.pacing and _is_wmma_bound(
        qk_hdim, v_hdim, n_block, num_q_tiles, spec.wmma_k
    )


def attention_prologue(
    *,
    spec,
    qk_hdim,
    v_hdim,
    n_block,
    mask_left,
    mask_right,
    gqa_ratio,
    num_q_tiles_per_wave,
    ptr_Q,
    ptr_K,
    ptr_V,
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    q_start,
    q_len,
    kv_start,
    kv_len,
    window_left,
    window_right,
    paged,  # PagedSpec, or None for a dense KV band
    warp_idx,  # runtime fx.Int32 wave index
    lds_base,  # LDS base (fx.Int32), allocated once by the caller (_alloc_lds)
    **dtypes,  # the kernel's element-type kwargs, handed to ``spec`` untouched
):
    """Everything both halves do before the first body, traced once per build.

    The halves differ in four things only: which band they copy (LO K, HI V), which
    slot their second copy fills, how many copies fit in Q's global-load shadow, and
    HI's resting priority. All four ride two runtime warp-type branches here, both
    inside Q's global load; everything else -- the managers, the LDS map, Q's own
    load, and this WG's KV span -- is identical and reaches the binary once.
    """
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave
    )

    # softmax_scale*LOG2E, folded into Q by the loader's 16-bit multiply. An 8-bit Q has
    # no multiply to fold it into, so there softmax applies it to S instead.
    _q_scale = softmax_scale * fx.Float32(LOG2E) if spec.q_scale_in_loader else None

    # K/V staging: N_KV_PP slots of 2 LDS_CHUNK_BYTES chunks each, every tile split 2-way
    # along n_block into chunks 4 apart (different 64 KB segments). Q time-shares group 1,
    # O group 0 behind a full drain -- see the 16-chunk map up top.
    q_mgr, k_mgr, v_mgr = spec.build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
        paged=paged,
        **dtypes,
    )
    k_blk_bytes = k_mgr.get_lds_size_in_byte()
    v_blk_bytes = v_mgr.get_lds_size_in_byte()
    assert k_blk_bytes % KV_LDS_SPLITS == 0 and v_blk_bytes % KV_LDS_SPLITS == 0
    # Chunk stride between a tile's two n_block halves (K[slot_idx][0] -> K[slot_idx][1]).
    # Uniform across slots: inside a group the ".1" halves sit 4 chunks above the ".0"
    # ones, and the group offset applies to both halves equally.
    _SPLIT_STRIDE = 4 * LDS_CHUNK_BYTES  # 80 KB
    slot_bytes = 2 * LDS_CHUNK_BYTES  # 40 KB: one slot's K|V pair in one half
    _GROUP_BYTES = 8 * LDS_CHUNK_BYTES  # 160 KB: the 4 chunks x 2 halves of a slot PAIR
    for _label, _bytes in (("K", k_blk_bytes), ("V", v_blk_bytes)):
        assert _bytes // KV_LDS_SPLITS <= LDS_CHUNK_BYTES, (
            f"{_label} split {_bytes // KV_LDS_SPLITS}B exceeds the {LDS_CHUNK_BYTES}B chunk "
            f"(qk_hdim={qk_hdim}, v_hdim={v_hdim}, n_block={n_block})"
        )
    assert 2 * N_KV_PP * slot_bytes <= get_lds_capacity_bytes(
        "gfx1250"
    ), "16-chunk K|V layout over LDS capacity"

    def _k_lds_buf(slot_idx):
        """Slot ``slot_idx``'s low-half base == K[slot_idx][0].

        Slots are laid out in pairs: group ``slot_idx//2`` at ``_GROUP_BYTES``, and the
        slot's place inside it at ``slot_bytes``. Always a compile-time int here -- the
        loop carries the resulting bases as ds pointers and rotates them, so the
        non-uniform slot spacing never reaches the body."""
        assert isinstance(slot_idx, int), "slot bases are compile-time"
        return lds_base + fx.Int32(
            (slot_idx // 2) * _GROUP_BYTES + (slot_idx % 2) * slot_bytes
        )

    def _v_lds_buf(slot_idx):  # V[slot_idx][0] == the slot base one chunk in
        return _k_lds_buf(slot_idx) + fx.Int32(LDS_CHUNK_BYTES)

    def _k_lds_buf_rt(slot_idx, base=None):
        """``_k_lds_buf`` for a RUNTIME slot index. Same affine form -- the pair grouping
        is non-uniform in ``slot_idx`` but affine once it splits into (hi, lo) bits, so
        this is a shift, an and and two mul-adds, all wave-uniform. ``base`` overrides
        the scalar LDS base: per-lane address math passes a VGPR copy so the adds need
        no SGPR operand (every SALU waits VA_SSRC == 0, SPG 5.3.1.3); scalar consumers
        such as the TDM descriptors take the default."""
        return (
            (lds_base if base is None else base)
            + (slot_idx >> fx.Int32(1)) * fx.Int32(_GROUP_BYTES)
            + (slot_idx & fx.Int32(1)) * fx.Int32(slot_bytes)
        )

    # Logical slot -> physical slot. Q owns group 1 (physical slots 2 and 3), so the two
    # slots the prologue must fill BEFORE Q is drained -- logical 0 (the zeroed V) and
    # logical 1 (tile start) -- take group 0. Logical 2 (tile start+1) lands on Q's group
    # but issues AFTER Q is in VGPR, and logical 3 is first written a whole body later.
    _PHYSICAL_SLOT = [0, 1, 2, 3]

    def _k_bufs_at(
        slot,
    ):  # K[.][0], K[.][1] of the slot whose low-half base is ``slot``
        return [slot, slot + fx.Int32(_SPLIT_STRIDE)]

    def _v_bufs_at(slot):
        v_start_desc = slot + fx.Int32(LDS_CHUNK_BYTES)
        return [v_start_desc, v_start_desc + fx.Int32(_SPLIT_STRIDE)]

    # READ side only -- the producer keeps writing split s to chunk s. Odd SIMDs take the
    # two bases in the other order, so the parities are never in the same 64 KB segment
    # set at the same point of a gemm. _split_bufs runs only in the prologue and its
    # results are carried as ds pointers, so this costs a few adds and nothing in-loop.
    assert KV_LDS_SPLITS == 2, "parity order needs a 2-way split"
    _is_odd_warp = warp_idx & fx.Int32(1)
    _read_order_lo = _is_odd_warp * fx.Int32(_SPLIT_STRIDE)
    _read_order = [_read_order_lo, fx.Int32(_SPLIT_STRIDE) - _read_order_lo]
    # Slot kv_frag_idx then holds physical kv-tile kv_frag_idx ^ (num_kv_frags/2); the mask is the only consumer
    # of the absolute index, and it takes the correction as +/- this delta.
    _kv_swap_delta = _is_odd_warp * fx.Int32(n_block // 2)

    def _split_bufs(b):
        return [b + o for o in _read_order]

    def _k_lds_bufs(slot_idx):
        return _split_bufs(_k_lds_buf(slot_idx))

    def _v_lds_bufs(slot_idx):
        return _split_bufs(_v_lds_buf(slot_idx))

    # ---- Q and O own no LDS: both time-share KV chunks in LDS_QO_BYTES per-wave slices.
    # Q takes the whole of group 1 (physical slots 2 and 3, 160..320 KB): 4 waves x 20 KB
    # in the ".0" half and 4 more ``_SPLIT_STRIDE`` above it. Nothing writes group 1 until
    # the late prologue issue, which is fenced behind Q's drain below. Wave w -> upper
    # half iff (w&1) ^ ((w>>2)&1), so the two waves sharing a SIMD (w and w+4) always land
    # in different halves. ----
    for _label, _bytes in (("Q", q_mgr.warp_lds_size_in_byte()),):
        assert (
            _bytes <= LDS_QO_BYTES
        ), f"{_label} per-wave {_bytes}B over the {LDS_QO_BYTES}B slice"
    _q_chunk_sel = (warp_idx & fx.Int32(1)) ^ ((warp_idx >> fx.Int32(2)) & fx.Int32(1))
    q_lds_warp = (
        _k_lds_buf(2)
        + _q_chunk_sel * fx.Int32(_SPLIT_STRIDE)
        + (warp_idx >> fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
    )

    q_mgr.load_q_to_vgpr_part1(
        ptr_Q=ptr_Q,
        stride_q_seq=stride_q_seq,
        stride_q_head=stride_q_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        block_x=_m_tile_idx(),
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        ptr_lds_warp=q_lds_warp,
    )

    # ---- This WG's KV tiles span relative kv [start_tile_idx*n_block, kv_len_wg); mask_left
    # moves start_tile_idx past whole tiles before the WG's min query's band start. The
    # defensive min() keeps start_tile_idx a valid buffer index even for an over-launched WG
    # whose whole band is empty (its per-element masks zero the work anyway).
    m_tile_idx, causal_off, kv_len_wg, num_tiles = _wg_kv_span(
        n_block=n_block,
        mask_right=mask_right,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
        q_len=q_len,
        kv_len=kv_len,
        window_right=window_right,
    )
    last_tile_idx = num_tiles - fx.Int32(1)  # always carries the kv_len tail
    if mask_left:
        wg_min_seq = (m_tile_idx * fx.Int32(BLOCK_M)) // fx.Int32(gqa_ratio)
        kv_lo = fx.max(wg_min_seq + causal_off - window_left, fx.Int32(0))
        start_tile_idx = kv_lo // fx.Int32(n_block)
        start_tile_idx = fx.min(start_tile_idx, last_tile_idx)
    else:
        start_tile_idx = fx.Int32(0)

    def _tile_row0(t):  # clamped to the last tile, never guarded off the end
        return fx.min(t, last_tile_idx) * fx.Int32(n_block)

    # How many rows of tile t are in-bounds: n_block for every tile but the last, whose
    # tail is loop-invariant. Tiles past last_tile_idx read as the last one, matching
    # _tile_row0's clamp. A scalar select keeps this out of the VALU -- the min/max form
    # folds to v_med3_i32, which has no scalar counterpart, so a uniform value would go
    # out to a VGPR and come back through v_readfirstlane_b32 on every body.
    tail_valid = kv_len_wg - last_tile_idx * fx.Int32(n_block)

    def _kv_valid(t):
        return (t < last_tile_idx).select(fx.Int32(n_block), tail_valid)

    # ---- Prologue. All K/V address arithmetic is pure (no memory op until
    # ``.async_load()``), so it is hoisted into the Q global-load shadow and the copies
    # themselves issue last, leaving nothing between them and the prologue barrier.
    #
    # Slot rotation is local to this WG's tile stream, so start_tile_idx never enters the
    # placement. Body tile_idx reads K from slot 1 and V from slot 0, so the first body needs tile
    # start_tile_idx's K AND V in slot 1 (K for QK(start_tile_idx), V for the next body's PV) and
    # only FINITE data in slot 0's V region -- its PV is the dead leading one, p == 0, and
    # 0 * NaN would poison O. Loading start_tile_idx's V there is the cheapest such filler.
    start_row0 = start_tile_idx * fx.Int32(n_block)
    # This wave's slot among its half's producers; it owns one dense
    # n_block/KV_PRODUCER_WARPS row band and copies it alone.
    _producer_warp = warp_idx % fx.Int32(KV_PRODUCER_WARPS)
    _kv_ctx = ProducerCtx(
        producer_warp=_producer_warp,
        num_producer_warps=KV_PRODUCER_WARPS,
        lane_idx=lane_idx,
    )

    # The carry needs a descriptor that can split build from issue. The paged GATHER
    # transport (page_size < GATHER_ROWS) cannot -- it has no build step to place -- so it
    # keeps the old shape. Derived here, before the policy is built, because the policy's
    # index lead MUST agree: a lead of 2 with an in-body build would feed the descriptor
    # indices for the wrong tile.
    _tdm_carry = (
        spec.tdm_carry
        and USE_TDM_LOADER
        and (paged is None or paged.page_size >= GATHER_ROWS[GATHER_INDEX_BITS])
    )

    if paged is None:
        _kv_policy = _ContiguousKVPolicy(
            tile_row0=_tile_row0, kv_valid=_kv_valid, row_base=kv_start
        )
    else:
        _kv_policy = _PagedKVPolicy(
            tile_row0=_tile_row0,
            kv_valid=_kv_valid,
            ptr_page_indices=paged.ptr_page_indices,
            num_page_entries=paged.num_page_entries,
            page_base=paged.page_base,
            page_size=paged.page_size,
            num_pool_rows=paged.num_pool_rows,
            producer_warp=_producer_warp,
            num_producer_warps=KV_PRODUCER_WARPS,
            n_block=n_block,
            index_lead=2 if _tdm_carry else 1,
        )

    def _k_desc(slot, row0, valid, page_indices=None):
        """K descriptor for one tile, addressed off the slot's low-half base. Pure until
        ``.async_load()``; which transport it carries (async, TDM or paged gather) is the
        manager's business, not this call site's."""
        return k_mgr.load_descriptor(
            ptr_lds=_k_bufs_at(slot),
            ptr_src=ptr_K,
            stride_seq=stride_k_seq,
            stride_head=stride_k_head,
            head=kv_head,
            row0=_kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            **_kv_policy.desc_kwargs(page_indices),
        )

    def _v_desc(slot, row0, valid, page_indices=None):
        return v_mgr.load_descriptor(
            ptr_lds=_v_bufs_at(slot),
            ptr_src=ptr_V,
            stride_seq=stride_v_seq,
            stride_head=stride_v_head,
            head=kv_head,
            row0=_kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            **_kv_policy.desc_kwargs(page_indices),
        )

    # LO copies the K band, HI the V band, of tile start into logical slot 1 AND of tile
    # start+1 into logical slot 2 -- body start issues start+2, so start+1 has no body to
    # issue it and belongs here. Built up front because the address math is pure; only
    # the ``.async_load()``s go under the warp-type branch.
    _start_valid = _kv_valid(start_tile_idx)
    _start_pages = _kv_policy.indices_for(start_tile_idx)
    k_start_desc = _k_desc(
        _k_lds_buf(_PHYSICAL_SLOT[1]), start_row0, _start_valid, _start_pages
    )
    v_start_desc = _v_desc(
        _k_lds_buf(_PHYSICAL_SLOT[1]), start_row0, _start_valid, _start_pages
    )
    _second_tile_idx = start_tile_idx + fx.Int32(1)
    _second_row0 = _tile_row0(_second_tile_idx)
    _second_valid = _kv_valid(_second_tile_idx)
    _second_pages = _kv_policy.indices_for(_second_tile_idx)
    k_second_desc = _k_desc(
        _k_lds_buf(_PHYSICAL_SLOT[2]), _second_row0, _second_valid, _second_pages
    )
    v_second_desc = _v_desc(
        _k_lds_buf(_PHYSICAL_SLOT[2]), _second_row0, _second_valid, _second_pages
    )

    # Per-half counter usage, off the descriptors' declared counts. A counter this half
    # never touches gets -1 ("do not wait on it"), NOT 0.
    kv_counts = {
        WarpType.LO: (k_start_desc.tensorcnt or -1, k_start_desc.asynccnt or -1),
        WarpType.HI: (v_start_desc.tensorcnt or -1, v_start_desc.asynccnt or -1),
    }
    _drains = {w: _kv_drain_depths(*c) for w, c in kv_counts.items()}
    # Fully-drained depths name only WHICH counters are live, and both bands live on the
    # same one, so one prologue fence serves both halves.
    assert _drains[WarpType.LO] == _drains[WarpType.HI], "prologue fence is per-WG"
    # The prologue issues TWO tiles, so its fence retires only the first: leaving one
    # tile's worth of copies outstanding is what hands the loop a full prefetch distance
    # instead of making body start re-earn it. ``_copy_fence`` sits outside the warp-type
    # branch and needs ONE immediate, so take the smaller of the two bands' counts --
    # over-draining the wider band costs part of one tile's cover, once per workgroup.
    _prologue_drain = tuple(
        -1 if lo < 0 or hi < 0 else min(lo, hi)
        for lo, hi in zip(kv_counts[WarpType.LO], kv_counts[WarpType.HI])
    )

    # Under V2 no prologue copy lands on Q's chunks, so all go out before Q is read and
    # overlap its latency. Under V1 Q's own stage shares asynccnt and part2 waits a depth
    # counted over Q's loads alone, so every copy must go after part2.
    if USE_TDM_LOADER:
        _early = {
            WarpType.LO: [k_start_desc],
            WarpType.HI: [v_start_desc],
        }
        _late = {WarpType.LO: [k_second_desc], WarpType.HI: [v_second_desc]}
    else:
        _early = {WarpType.LO: [], WarpType.HI: []}
        _late = {
            WarpType.LO: [k_start_desc, k_second_desc],
            WarpType.HI: [v_start_desc, v_second_desc],
        }

    # Body start reads V(start-1) from logical slot 0 against a zero P. Zero the slot
    # rather than refetching V(start) into it: stale LDS can decode to NaN, and 0*NaN is
    # NaN. Sits in Q's global-load shadow, between its part1 and part2.
    _zero_slot(
        _v_lds_buf(_PHYSICAL_SLOT[0]),
        v_blk_bytes,
        KV_LDS_SPLITS,
        _SPLIT_STRIDE,
        warp_idx * fx.Int32(WAVE_SIZE) + lane_idx,
    )

    _is_lo = warp_idx < fx.Int32(NUM_WAVES // 2)

    @flyc.jit
    def _seed_prio(is_lo):
        # Distinct seeds are mandatory: s_setprio_inc_wg adds the SAME amount to every
        # wave on the SIMD, so equal seeds stay equal and never rotate.
        if is_lo:
            rocdl.s_setprio(3)
        else:
            rocdl.s_setprio(1)

    _seed_prio(_is_lo)
    if USE_TDM_LOADER:
        # The halves issue different numbers of copies here, so the drain immediate is
        # per-half and rides the same branch. Both sit inside Q's global load.
        @flyc.jit
        def _issue_early(is_lo):
            if is_lo:
                for _desc in _early[WarpType.LO]:
                    _desc.async_load()
                tdm_ops.tensor_wait(sum(d.tensorcnt for d in _early[WarpType.LO]))
            else:
                for _desc in _early[WarpType.HI]:
                    _desc.async_load()
                tdm_ops.tensor_wait(sum(d.tensorcnt for d in _early[WarpType.HI]))

        _issue_early(_is_lo)
    q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)

    @flyc.jit
    def _issue_late(is_lo):
        if is_lo:
            for _desc in _late[WarpType.LO]:
                _desc.async_load()
        else:
            rocdl.s_setprio(1)
            for _desc in _late[WarpType.HI]:
                _desc.async_load()

    # The late copies land in logical slot 2 == Q's group, so Q must be out of LDS
    # first: drain this wave's Q ds_reads, then rendezvous so no wave is still reading
    # another's slice. One barrier, once per workgroup.
    rocdl.s_wait_dscnt(0)
    _bare_barrier()
    _issue_late(_is_lo)
    rocdl.sched_barrier(0)
    _copy_fence(*_prologue_drain)

    return {
        "lane_idx": lane_idx,
        "kv_head": kv_head,
        "q_head_idx": q_head_idx,
        "seq_idx": seq_idx,
        "k_mgr": k_mgr,
        "v_mgr": v_mgr,
        "kv_ctx": _kv_ctx,
        "k_lds_buf": _k_lds_buf,
        "k_bufs_at": _k_bufs_at,
        "v_bufs_at": _v_bufs_at,
        "k_lds_bufs": _k_lds_bufs,
        "v_lds_bufs": _v_lds_bufs,
        "kv_swap_delta": _kv_swap_delta,
        "split_stride": _SPLIT_STRIDE,
        "physical_slot": _PHYSICAL_SLOT,
        "m_tile_idx": m_tile_idx,
        "causal_off": causal_off,
        "num_tiles": num_tiles,
        "last_tile_idx": last_tile_idx,
        "start_tile_idx": start_tile_idx,
        "kv_policy": _kv_policy,
        "tdm_carry": _tdm_carry,
        "slot_base": _k_lds_buf_rt,  # runtime slot index -> its low-half LDS base
        "lds_base": lds_base,
        "split_bufs": _split_bufs,  # base -> the two split bases, in this SIMD's order
        "kv_counts": kv_counts,
        "kv_drain": _prologue_drain,
        "q_frags": q_frags,
    }


# Ring fragment that issues TDM copy k. A fragment is one refill (2 ds_load) plus the
# Free-WMMA-slot scheduling policy for this half's KV prefetch.
#
# One WMMA hides at most this many SALU: the thread trace shows a longer run pushing the
# WMMA out instead of riding in its shadow, so a descriptor chain is split across slots
# rather than dropped into one.
_TDM_SALU_PER_SLOT = 4
# Gaps between a copy's LAST descriptor SALU and the ``tensor_load`` that reads it. The
# dependency bubble between them measures ~8 cycles -- one whole WMMA -- so the load goes
# two gaps later. If that gap is carrying a ds_load the load takes the next free one,
# i.e. +3; later is harmless, earlier is the stall this exists to avoid.
_TDM_ISSUE_GAP = 2
# How a descriptor chain is declared to IGroupLP: this many SALU in the gap it is emitted
# in, the rest in the next one. Source order has them together -- the split is a REQUEST,
# and the scheduler can honour it only by hoisting the first group above the WMMA ahead of
# it, since every one of these SALU feeds the issue that reads them.
_TDM_SALU_SPLIT = (_TDM_SALU_PER_SLOT, 3)


# sched_group_barrier masks. TDM sets TENSOR_CNT, which puts it in LDSDMA and NOT in
# DS_READ, so it stays separable from ds_load_tr16.
_SG_TDM = _SG_LDSDMA
# VALU run to place between consecutive TDM issues in the lagging half's softmax.
_SG_HI_VALU_GAPS = (8, 8, 40)


def _hi_tdm_pipeline(tensorcnt):
    """Ask the scheduler to thread the lagging half's TDM issues through softmax's max
    tree instead of leaving them clumped ahead of it. Advisory, unlike the leading half's
    tap -- softmax has no hand-computed wait depth riding on the order here."""
    if tensorcnt < 2:
        # One group is not inert: any SCHED_GROUP_BARRIER hands the region to IGroupLP,
        # which then schedules it bottom-up and reorders everything for no gain.
        return []
    groups = []
    for k in range(tensorcnt):
        groups.append((_SG_TDM, 1))
        if k < tensorcnt - 1:
            groups.append(
                (_SG_VALU, _SG_HI_VALU_GAPS[min(k, len(_SG_HI_VALU_GAPS) - 1)])
            )
    return groups


def _gemm_tap(
    desc=None, signal_bar=None, carry=False, issue_views=None, describe=False
):
    """The gemm's free-WMMA-slot scheduler, as ``(tap, user_data)`` for ``_pv_qk_gemm``.

    ONE tap owns every inter-wmma gap, and every duty it can place is a PLAN: a list of
    thunks plus a counter, drained in priority order against the gap's cycle budget.
    A wmma owns the SIMD for ``wmma_cycles``, so a gap fits roughly that much work.

      1. ``refill`` -- the ring's own loads. Sourced from ``user_data["ring_due"]``
         rather than a thunk list, because the closure is built per fragment inside
         ``_ring_drive``; the tap only COUNTS them, against ``num_refill_bursts``, so it
         knows when the last ds_load has entered the wmma stream.
      2. ``tdm`` -- one descriptor build STEP per free gap, never more, so no WMMA is
         asked to hide more than ``_TDM_SALU_PER_SLOT`` SALU (see
         ``_tdm_load_view_builders`` for where the chain comes apart); then that copy's
         ``tensor_load``, at the first free gap at least ``_TDM_ISSUE_GAP`` gaps after
         its last build step.
      3. ``barrier`` -- the arrive, which may only go in a gap after duty 1 is finished.

    Placement is by source order, so the scheduler is not involved and the ring pays no
    fence or wait depth for it. Returns ``(None, None)`` with no duty at all;
    ``user_data["has_tdm"]`` tells the caller whether the tap took the TDM copies, since
    if it did not the caller must still issue them eagerly, and
    ``user_data["barrier_signal"]["done_cnt"]`` whether the arrive was placed. Taking
    the copies is not placing them all: a stream with too few free gaps leaves a
    suffix of the plan, so the caller must call ``user_data["drain"](user_data)`` once
    the gemm is out.
    """
    has_tdm = desc is not None and desc.tensorcnt > 0
    if not has_tdm and signal_bar is None and not issue_views:
        return None, None

    # (copy, step) in issue order. ``step is None`` is the load; ``step == "tail"`` emits
    # nothing and only declares the second half of the preceding chain's SALU split.
    tdm_entries = []
    if has_tdm:
        for k in range(desc.tensorcnt):
            for step in range(desc.num_build_steps(k)):
                tdm_entries.append((k, step))
                if describe and not carry:
                    # Only meaningful with a group description to carry it: on its own a
                    # tail entry just burns a free slot, which MOVES the load for no
                    # reason.
                    tdm_entries.append((k, "tail"))
            if not carry:
                tdm_entries.append((k, None))

    def _tdm_thunk(entry):
        copy, step = entry

        def run(user_data):
            if step is None:
                desc.async_load_one(copy)
                user_data["groups"].append((_SG_LDSDMA, 1))
            elif step == "tail":
                # Nothing to emit -- this gap's share of the previous chain is already in
                # the instruction stream; the group description is what moves it here.
                user_data["groups"].append((_SG_SALU, _TDM_SALU_SPLIT[1]))
            else:
                built = desc.build_step(copy, step)
                if carry and step == desc.num_build_steps(copy) - 1:
                    # Last step returns the view; stash it for the yield. Being an iter_arg
                    # is what keeps the whole chain in THIS body -- it cannot sink past the
                    # back edge the way an unanchored pure value would.
                    user_data["tdm_views"].append(built)
                user_data["groups"].append((_SG_SALU, _TDM_SALU_SPLIT[0]))
                user_data["ready_at"] = user_data["w"] + _TDM_ISSUE_GAP

        return run

    tdm_plan = [_tdm_thunk(e) for e in tdm_entries]

    def _barrier_thunk(user_data):
        _bar_arrive(signal_bar)
        user_data["groups"].append((_SG_SALU, 1))

    barrier_signal_plan = [_barrier_thunk] if signal_bar is not None else []

    def _issue_thunk(view):
        """A copy built a BODY ago, issued in a free gap of this half's wmma stream --
        where the leading half has always issued its TDM.

        Ungated: the copy was built a body ago and its slot was published by the previous
        body's copy_fence, so any free gap will do."""

        def run(user_data):
            tdm_issue_views([view])
            user_data["groups"].append((_SG_LDSDMA, 1))

        return run

    issue_plan = [_issue_thunk(v) for v in (issue_views or [])]

    def _tdm_gate(w, user_data):
        """Hold a tensor_load back until its address chain is _TDM_ISSUE_GAP gaps old."""
        done = user_data["tdm"]["done_cnt"]
        if done >= len(tdm_entries):
            return False
        return not (tdm_entries[done][1] is None and w < user_data["ready_at"])

    def _barrier_gate(w, user_data):
        """Only once the ring has issued its last refill: that is the first point at
        which no further ds_load of ours enters the wmma stream. Read from the ring's
        own ``ring_refilling`` rather than recomputed from burst counts here -- the
        cadence lives in ``_ring_drive`` and a second copy of it would drift."""
        return not user_data.get("ring_refilling", True)

    def do_template(w, name, plan, gate, prev_cycles, next_cycles, user_data):
        """Drain ``plan`` into this gap while its cycle budget lasts. Returns the cycles
        consumed. A wmma owns the SIMD for WMMA_ISSUE_CYCLES, so that is one slot."""
        remaining_cycles = prev_cycles
        done_cnt = user_data[name]["done_cnt"]
        while remaining_cycles > 0 and done_cnt < len(plan):
            if gate is not None and not gate(w, user_data):
                break
            plan[done_cnt](user_data)
            done_cnt += 1
            remaining_cycles -= WMMA_ISSUE_CYCLES
            user_data["emitted"] = True
        user_data[name]["done_cnt"] = done_cnt
        return prev_cycles - remaining_cycles

    def tap(w, prev_cycles, next_cycles, user_data):
        user_data["w"] = w
        # Refill is the ring's own cadence: the closure is built per fragment inside
        # _ring_drive and offered here, so this duty is a one-entry plan rather than a
        # prebuilt list. The tap still COUNTS the bursts, which is what lets the barrier
        # gate know the last ds_load has gone out.
        consumed_cycles = 0
        if user_data["ring_due"] is not None:
            # NOT via do_template: that keeps a persistent done_cnt per plan, which only
            # makes sense for a fixed list. The refill closure is new each fragment, so
            # a one-entry plan would be "already drained" from the second burst on and
            # every later refill would be silently dropped.
            user_data["ring_due"]()
            user_data["refill"]["done_cnt"] += 1
            user_data["emitted"] = True
            consumed_cycles += WMMA_ISSUE_CYCLES
        if consumed_cycles < prev_cycles:
            consumed_cycles += do_template(
                w,
                "tdm",
                tdm_plan,
                _tdm_gate,
                prev_cycles - consumed_cycles,
                next_cycles,
                user_data,
            )
        if consumed_cycles < prev_cycles:
            consumed_cycles += do_template(
                w,
                "issue",
                issue_plan,
                None,
                prev_cycles - consumed_cycles,
                next_cycles,
                user_data,
            )
        if consumed_cycles < prev_cycles:
            consumed_cycles += do_template(
                w,
                "barrier_signal",
                barrier_signal_plan,
                _barrier_gate,
                prev_cycles - consumed_cycles,
                next_cycles,
                user_data,
            )

    def drain(user_data):
        """Emit, after the gemm, every TDM build step, load and carried issue the wmma
        gaps did not take, in plan order and from the plan's own completion count, so
        nothing is emitted twice and the carried view list always holds one view per
        copy. A stream shorter than the plan (8-bit d64 with one q-tile per wave has
        only 16 wmma) is what leaves a suffix; when the gaps took everything this emits
        nothing. Gates do not apply here: past the stream the address chains are as old
        as they will get."""
        for name, plan in (("tdm", tdm_plan), ("issue", issue_plan)):
            for thunk in plan[user_data[name]["done_cnt"] :]:
                thunk(user_data)
            user_data[name]["done_cnt"] = len(plan)

    return tap, {
        "refill": {"done_cnt": 0},
        "tdm": {"done_cnt": 0},
        "tdm_views": [],
        "issue": {"done_cnt": 0},
        "drain": drain,
        "barrier_signal": {"done_cnt": 0},
        "w": 0,
        "ready_at": 0,
        "ring_due": None,
        "emitted": False,
        "groups": [],
        "has_tdm": has_tdm,
    }


def attention_core_multi_kv_tiles(
    *,
    spec,
    qk_hdim,
    v_hdim,
    n_block,  # compile-time KV block width (columns of one QK GEMM tile)
    mask_left,  # compile-time: bound the left band edge (finite window_left)
    mask_right,  # compile-time: bound the right band edge (causal or finite window_right)
    return_lse,
    has_sink,  # compile-time: fold a per-head sink logit into the softmax denom
    gqa_ratio,  # compile-time GQA group size = nheads_q // nheads_kv
    num_q_tiles_per_wave,  # compile-time q-WMMA tiles per wave; BLOCK_M = 16*this*8
    ptr_O,
    ptr_Q,
    ptr_K,
    ptr_V,
    ptr_LSE,
    ptr_sink,  # [nheads_q] fp32 per-head sink logits; read only when has_sink
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_o_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_o_head,
    # LSE addressing (element strides + per-batch bound), resolved by the caller.
    # Only consumed when return_lse; the caller may pass anything otherwise.
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,  # first element offset of this batch's LSE slab
    lse_num_records_bytes,  # buffer-resource bound (below the 0x7FFFFFFF drop)
    # Per-batch token ranges (fx.Int32), resolved by the caller:
    q_start,  # first Q token index of this batch in the global tensor
    q_len,  # valid Q tokens in this batch
    kv_start,  # first K/V token index of this batch
    kv_len,  # valid K/V tokens in this batch
    # Sliding-window bounds (runtime fx.Int32, >= 0). window_left read only when
    # mask_left, window_right only when mask_right. Causal == mask_right, window_right=0.
    window_left,
    window_right,
    warp_idx,  # runtime fx.Int32 wave index
    warp_type,  # compile-time WarpType (LO/HI x SIMD parity)
    lds_base,  # LDS base (fx.Int32), allocated once by the caller (_alloc_lds)
    prologue,  # dict from _attention_prologue: managers, LDS map, KV span, Q fragments
    paged=None,  # consumed by the prologue; here only so one kwarg dict serves both
    **dtypes,  # the kernel's element-type kwargs, handed to ``spec`` untouched
):
    """Layout-agnostic m32x8 compute, shared by the THD and BSHD kernel entries.

    Takes over from ``_attention_prologue`` (Q already in VGPR, the first tiles already
    in flight) and hands ``_attention_epilogue`` the finished softmax/O state. The caller
    dispatches on runtime ``warp_type``, tracing this body once per compile-time value;
    the two instantiations differ only in their main-loop phase ordering (LO drives the
    K load, HI shadows it), which is why only this middle part is duplicated.
    """
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    _pvqk_ring = spec.ring_size(num_q_tiles_per_wave, qk_hdim, v_hdim)
    _wmma_pv, _wmma_qk = spec.wmmas(dtypes)
    # None when the loader already folded softmax_scale*LOG2E into Q.
    _s_scale = None if spec.q_scale_in_loader else softmax_scale * fx.Float32(LOG2E)
    lane_idx = prologue["lane_idx"]
    kv_head = prologue["kv_head"]
    q_head_idx = prologue["q_head_idx"]
    seq_idx = prologue["seq_idx"]
    k_mgr = prologue["k_mgr"]
    v_mgr = prologue["v_mgr"]
    _kv_ctx = prologue["kv_ctx"]
    _k_lds_buf = prologue["k_lds_buf"]
    _k_bufs_at = prologue["k_bufs_at"]
    _v_bufs_at = prologue["v_bufs_at"]
    _k_lds_bufs = prologue["k_lds_bufs"]
    _v_lds_bufs = prologue["v_lds_bufs"]
    _kv_swap_delta = prologue["kv_swap_delta"]
    _SPLIT_STRIDE = prologue["split_stride"]
    _PHYSICAL_SLOT = prologue["physical_slot"]
    m_tile_idx = prologue["m_tile_idx"]
    causal_off = prologue["causal_off"]
    num_tiles = prologue["num_tiles"]
    last_tile_idx = prologue["last_tile_idx"]
    start_tile_idx = prologue["start_tile_idx"]
    kv_policy = prologue["kv_policy"]
    _tdm_carry = prologue["tdm_carry"]
    _k_lds_buf_rt = prologue["slot_base"]
    _lds_base = prologue["lds_base"]
    _split_bufs = prologue["split_bufs"]
    _tile_row0 = kv_policy.tile_row0
    _kv_valid = kv_policy.kv_valid
    # In-loop fence depth. At distance 2 the tile this body READS was issued two bodies
    # ago and has had a whole body to land; what is still outstanding at the fence is the
    # NEXT tile, so retire only down to one tile's worth of copies instead of to zero.
    # This is the counter the ASM gap showed us paying for -- a full drain here is what
    # made s_wait_tensorcnt a real stall at distance 1. The core is traced once per
    # warp_type, so each half gets its own band's immediate.
    _kv_drain = prologue["kv_counts"][WarpType.LO if warp_type.is_lo else WarpType.HI]
    q_frags = prologue["q_frags"]

    def _get_kv_desc(slot, row0, valid, page_indices=None, lazy=False):
        """This half's BufferOpDescriptor for one tile: LO issues every K copy, HI every
        V copy. Pure until ``.async_load()``; which transport it carries (async vs TDM) is
        the manager's business, not this call site's. ``lazy`` additionally defers each
        copy's address arithmetic to ``build_one``, for a caller placing the SALU and the
        issue in different wmma gaps."""
        _extra = kv_policy.desc_kwargs(page_indices)
        if warp_type.is_lo:
            return k_mgr.load_descriptor(
                ptr_lds=_k_bufs_at(slot),
                ptr_src=ptr_K,
                stride_seq=stride_k_seq,
                stride_head=stride_k_head,
                head=kv_head,
                row0=kv_policy.row_base + row0,
                valid=valid,
                ctx=_kv_ctx,
                lazy=lazy,
                **_extra,
            )
        return v_mgr.load_descriptor(
            ptr_lds=_v_bufs_at(slot),
            ptr_src=ptr_V,
            stride_seq=stride_v_seq,
            stride_head=stride_v_head,
            head=kv_head,
            row0=kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            lazy=lazy,
            **_extra,
        )

    # ---- Loop init: the online-softmax seed and the O accumulators, all iter_args.
    #
    # Seeding m=-inf, d=0, O=0 makes the first tile's corr = exp2_fastmath(m_prev-m_new) = 0 zero
    # the (already-zero) O before its PV adds in — the standard flash seed.
    #
    # Attention sink (compile-time) is one extra ``exp(sink)`` term in the softmax denom.
    # Fold it in by seeding m = sink[q_head]*LOG2E (m is log2-domain) and d = 1.0
    # (= exp(sink-sink)); the rescales carry that d seed to exactly exp(sink - m_final).
    # Without a sink the first tile's corr zeroes the d seed, so d=1 would equal d=0 --
    # the no-sink path keeps d=0 to stay byte-for-byte.
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    num_kv_frags = n_block // WMMA_N
    # Compile-time class, from the one classifier: below it softmax paces the body and
    # the orderings that keep the wmma stream clean are not worth their register cost.
    # The ring-head barriers, the narrowed P carry and the head orderings all ride on
    # this one answer.
    _wmma_bound = spec.pacing and _is_wmma_bound(
        qk_hdim, v_hdim, n_block, num_q_tiles, spec.wmma_k
    )
    # Per-q-tile carried state: [m, d, O, P_0 .. P_{num_kv_frags-1}]. The leading half
    # carries P already narrowed (``spec.narrow``); the lagging half carries the f32 s_acc in
    # those slots instead. Same slot count, different width -- each half is traced on its
    # own, so the two cores' iter_arg types need not agree.
    # O travels the back edge as ONE tuple (see _o_pack); the P slots do not, because the
    # gemm ring produces and consumes them one at a time.
    _q_state_slots = 2 + 1 + num_kv_frags
    _is_lagging_softmax = not warp_type.is_lo
    if _wmma_bound:
        # A wave has ONE namedBarId and `s_barrier_wait` always targets it -- the
        # immediate only picks named-vs-workgroup, not which named barrier. So join
        # exactly the barrier this half waits on; signals may target either id unjoined.
        _nbar_join(NBAR_HI_WMMA if warp_type.is_lo else NBAR_LO_WMMA)
    # Only a wmma-paced leading half carries P already narrowed; everything else keeps
    # the f32 carry and narrows at the top of the consuming body.
    # ``spec.carry_p_narrow`` forces it -- at 8 bit everywhere (the narrowed P is a
    # quarter of the f32 carry's registers), at 16 bit where the f32 carry would spill.
    _narrow_p = (
        spec.carry_p_narrow(num_q_tiles, qk_hdim, v_hdim)
        if callable(spec.carry_p_narrow)
        else spec.carry_p_narrow
    )
    _carry_narrow = (_wmma_bound or _narrow_p) and not _is_lagging_softmax
    if _is_lagging_softmax:
        # Barrier-count filler: re-pairs the two halves' barrier streams.
        _copy_fence(*_kv_drain)
    if has_sink:
        num_heads_q = gpu.grid_dim.y * fx.Int32(gqa_ratio)
        m_init = [
            _load_sink_logit(ptr_sink, q_head_idx[q_tile_idx], num_heads_q)
            * fx.Float32(LOG2E)
            for q_tile_idx in range(num_q_tiles)
        ]
        d_init = [fx.Float32(1.0) for _ in range(num_q_tiles)]
    else:
        m_init = [fx.Float32(BIG_NEG) for _ in range(num_q_tiles)]
        d_init = [fx.Float32(0.0) for _ in range(num_q_tiles)]
    _init = []
    for q_tile_idx in range(num_q_tiles):
        _init += (
            [
                _raw(m_init[q_tile_idx]),
                _raw(d_init[q_tile_idx]),
            ]
            + [_raw(fx.full(8 * d_tiles, 0.0, fx.Float32))]
            + [
                _raw(
                    fx.full(8, float("-inf"), fx.Float32)
                    if _is_lagging_softmax
                    else (
                        spec.p_zero(dtypes)
                        if _carry_narrow
                        else fx.full(8, 0.0, fx.Float32)
                    )
                )
                for _ in range(num_kv_frags)
            ]
        )

    # ---- Per-slot V ds_load pointers. Only slot 0's are used, to seed the carried ring
    # head below; the loop itself derives its bases from the carried slot phase. ----
    v_lds_ld = [
        v_mgr.ds_load_ptrs(ptr_lds=_v_lds_bufs(_PHYSICAL_SLOT[i]), lane_idx=lane_idx)
        for i in range(N_KV_PP)
    ]
    # ONE carried phase instead of the 4 slots' ds pointers. Rotating those was a cyclic
    # permutation of 20 loop-carried registers, which the allocator can only implement as
    # a copy chain at the loop header; the bases are cheap to recompute (``_k_lds_buf_rt``)
    # and only 6 of the 20 are live in a body.
    _phase_idx = len(_init)
    _init = _init + [_raw(fx.Int32(0))]

    # Carried ring head: _num_head_carry of the first body's V loads, issued here (slot 0 is resident
    # -- the prologue fence just drained it) and thereafter at the end of each body.
    _num_k_frags = k_mgr.num_ds_loads() // k_mgr.loads_per_frag
    _num_v_frags = v_mgr.num_ds_loads() // v_mgr.loads_per_frag
    _num_vld = v_mgr.num_ds_loads()
    _vld_group = v_mgr.loads_per_frag  # pin the head in whole V fragments
    _num_prefetch = _ring_num_prefetch(
        _num_vld + k_mgr.num_ds_loads(), _pvqk_ring, PVQK_LAG
    )
    # The lagging half opens its body with softmax, so its ring head is issued there and
    # consumed after the barrier -- within one body, nothing to carry.
    # The carry is issued a body early, where only V is resident, so it cannot run past V.
    # wmma-bound: the leading half stops carrying its ring head, so the head is issued
    # after the latch (top of the next body) instead of ahead of it, and its ds_loads no
    # longer land in the tail of a body that is still draining its wmma stream.
    _num_head_carry = (
        0 if _is_lagging_softmax else min(PVQK_HEAD_CARRY, _num_prefetch, _num_vld)
    )
    assert _num_head_carry <= _num_vld, "carried head must be V loads only"

    # TWO generations: the body reads slot p for its own PV and issues slot p+1 for the
    # next body's ring head, so one generation only moves the hazard from the first burst
    # to the second. With both carried the body computes slot p+2, which nothing here
    # loads -- a full body of distance before its use. The lagging half carries no head,
    # so its second generation is pure pass-through; it keeps one shape for both halves.
    _num_vaddr_gens = 2
    _vaddr_idx = len(_init)
    for _g in range(_num_vaddr_gens):
        _init = _init + [
            _raw(a)
            for a in v_mgr.ds_load_addrs(
                ptr_lds=_v_lds_bufs(_PHYSICAL_SLOT[_g]), lane_idx=lane_idx
            )
        ]
    # The ring's K bases, carried the same way but ONE generation deep: a body reads its
    # own QK slot and computes its successor's in the tail. Recomputed in the body, the
    # `_phys_base(1)` SALU chain and the two address v_adds land between the ring head's
    # `s_barrier_wait` and the gemm's first K ds_load -- work that never needed the
    # barrier. Carried, they ride the producing body's tail instead, above it.
    _kaddr_idx = len(_init)
    _init = _init + [
        _raw(a)
        for a in k_mgr.ds_load_addrs(
            ptr_lds=_k_lds_bufs(_PHYSICAL_SLOT[1]), lane_idx=lane_idx
        )
    ]
    _head_carry_idx = len(_init)
    _seed_head = []
    for j in range(_num_head_carry):
        # Same per-pair pin as ``_issue_head`` in the body.
        _seed_head.append(_raw(v_mgr.load_one_to_reg(v_lds_ld[0], j)))
        if len(_seed_head) % _vld_group == 0:
            rocdl.sched_barrier(0)
    _init = _init + _seed_head

    _kv_state_idx = len(_init)
    _init = _init + [
        _raw(v)
        for v in kv_policy.init_state(
            start_tile_idx + fx.Int32(KV_PREFETCH_DISTANCE + (1 if _tdm_carry else 0))
        )
    ]

    # The view body ``start`` issues: tile start+KV_PREFETCH_DISTANCE, which no body built
    # because there is no body before the first. Thereafter each body builds its successor's
    # and yields it. Three SSA values -- (atom, g_coord, lds_memref) -- with loop-invariant
    # types, so the back edge typechecks; see LazyTdmCopyDescriptor.build_view.
    # Body ``start`` runs at phase 0, so its write slot is logical N_KV_PP-1, the same
    # physical slot the loop's ``_phys_base(N_KV_PP - 1)`` names there.
    _tdm_view_idx = len(_init)
    _tdm_view_slots = 0
    if _tdm_carry:
        _seed_tile = start_tile_idx + fx.Int32(KV_PREFETCH_DISTANCE)
        _seed_views = _get_kv_desc(
            _k_lds_buf(_PHYSICAL_SLOT[N_KV_PP - 1]),
            _tile_row0(_seed_tile),
            _kv_valid(_seed_tile),
            kv_policy.indices_for(_seed_tile),
            lazy=USE_TDM_LOADER,
        ).build_views()
        # Shape is the descriptor's, not a fixed 3: the raw form carries two vectors,
        # the atom form three algebra values.
        _tdm_view_shape = [len(tdm_view_values(v)) for v in _seed_views]
        _tdm_view_flat = [x for v in _seed_views for x in tdm_view_values(v)]
        _tdm_view_slots = len(_tdm_view_flat)
        _init = _init + [_raw(x) for x in _tdm_view_flat]

    # ========================================================================
    # Main KV loop -- SOFTWARE-PIPELINED by one tile. The loop variable ``u`` is the
    # SOFTMAX tile, and body tile_idx runs
    #
    #     PV(tile_idx-1)  ->  QK(tile_idx)  ->  softmax(tile_idx)  ->  rescale O by corr(tile_idx)
    #
    # carrying P across the back edge. That puts the two gemms back to back (a shared
    # ring feeds both) and leaves exactly four live slots: V(tile_idx-1) in slot 0, K(tile_idx)
    # in slot 1, tile tile_idx+1 already in flight into slot 2, and tile tile_idx+2's copy
    # issued by this body into slot 3. Slots are selected by the carried ds pointers /
    # bases, left-rotated at the end of each `main_loop`.
    #
    # tile_idx runs [start_tile_idx, num_tiles] -- ONE body more than there are tiles. Both extra
    # half-bodies are dead rather than peeled, an extra trace costing far more than an
    # extra iteration: body start_tile_idx's PV multiplies the seeded P == 0, and body
    # num_tiles' QK/softmax sits at kv_pos_base >= kv_len so every element masks to -inf
    # (m unchanged, corr == 1, P == 0, d unchanged).
    # ========================================================================
    def main_loop(tile_idx, state, *, mask_left, mask_right, kv_len):
        # mask_left/mask_right/kv_len shadow the closure flags: the caller splits the
        # tile stream into a mask-free clean region + boundary loops and passes None for
        # any edge this sub-loop provably doesn't cross. The split points are already
        # expressed in SOFTMAX tiles, so they carry over unchanged. The lagging half runs
        # softmax one tile behind its gemm, hence tile_idx-1.
        softmax_tile_idx = tile_idx - fx.Int32(1) if _is_lagging_softmax else tile_idx
        kv_tile_start = softmax_tile_idx * fx.Int32(
            n_block
        )  # softmax tile's first (batch-relative) kv row

        # Unpack: num_q_tiles independent per-q-tile (m, d, O, P) groups, then the shared ds state.
        m_prev = [
            fx.Float32(state[q_tile_idx * _q_state_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ]
        d_prev = [
            fx.Float32(state[q_tile_idx * _q_state_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ]
        o_acc = [
            _o_unpack(fx.Vector(state[q_tile_idx * _q_state_slots + 2]), d_tiles)
            for q_tile_idx in range(num_q_tiles)
        ]
        # Carried gemm/softmax hand-off: P(tile_idx-1) on the leading half, S(tile_idx-1) on the
        # lagging one (same slot count, different element type).
        carry_prev = [
            [
                fx.Vector(state[q_tile_idx * _q_state_slots + 3 + kv_frag_idx])
                for kv_frag_idx in range(num_kv_frags)
            ]
            for q_tile_idx in range(num_q_tiles)
        ]
        phase = fx.Int32(state[_phase_idx])

        # Per body, not once per kernel: held across the loop the copy costs a VGPR in
        # the inline-asm v0-v255 cage, and at 435 VGPRs that spills.
        _lds_base_v = _to_vgpr(_lds_base)

        def _phys_base(i, vgpr=False):  # logical slot i -> its physical low-half base
            return _k_lds_buf_rt(
                (phase + fx.Int32(i)) & fx.Int32(N_KV_PP - 1),
                base=_lds_base_v if vgpr else None,
            )

        head_carry = [
            fx.Vector(state[_head_carry_idx + i]) for i in range(_num_head_carry)
        ]
        kv_state_prev = list(
            state[_kv_state_idx : _kv_state_idx + kv_policy.num_state_slots]
        )
        # The view built a body ago, re-wrapped against the seed's DSL types. Issued after
        # this body's copy_fence; nothing before it reads the slot it writes.
        tdm_view_prev = []
        if _tdm_carry:
            _flat = fx.as_dsl_value(
                list(state[_tdm_view_idx : _tdm_view_idx + _tdm_view_slots]),
                _tdm_view_flat,
            )
            _at = 0
            for _k, _n in enumerate(_tdm_view_shape):
                tdm_view_prev.append(
                    tdm_view_from_values(_seed_views[_k], _flat[_at : _at + _n])
                )
                _at += _n
        # The ring's LDS base pointers: banked with the fragments they feed.
        # Carried V bases, one list per generation: [0] is this body's PV slot, [1] (when
        # a head is carried) the slot this body issues the next body's head from.
        _vaddr_gen = [
            [
                fx.Int32(state[_vaddr_idx + g * KV_LDS_SPLITS + i])
                for i in range(KV_LDS_SPLITS)
            ]
            for g in range(_num_vaddr_gens)
        ]
        v_curr = [
            schedule_bank(p, bank=1, reason="ring_lds_addr")
            for p in v_mgr.ds_ptrs_from_addrs(_vaddr_gen[0])
        ]  # tile tile_idx-1: this body's PV, addressed two bodies ago
        # The one slot this body computes: consumed a body (or two) from now, so the wait
        # its v_adds force has the whole body to drain into.
        v_far_addrs = v_mgr.ds_load_addrs(
            ptr_lds=_split_bufs(
                _phys_base(_num_vaddr_gens, vgpr=True) + fx.Int32(LDS_CHUNK_BYTES)
            ),
            lane_idx=lane_idx,
        )
        k_curr = [
            schedule_bank(p, bank=1, reason="ring_lds_addr")
            for p in k_mgr.ds_ptrs_from_addrs(
                [fx.Int32(state[_kaddr_idx + i]) for i in range(KV_LDS_SPLITS)]
            )
        ]  # tile tile_idx:   this body's QK, addressed a body ago
        # The next body's QK slot -- its `_phys_base(1)` is this body's `_phys_base(2)`,
        # the base `v_far_addrs` already derives, so the slot SALU is shared.
        k_far_addrs = k_mgr.ds_load_addrs(
            ptr_lds=_split_bufs(_phys_base(_num_vaddr_gens, vgpr=True)),
            lane_idx=lane_idx,
        )

        # Tile prefetched by this body, CLAMPED to the last tile rather than guarded off
        # past the end. Every body then issues exactly one tile's copies, so the fence
        # count is uniform and the last iteration needs no peel -- cheaper than the extra
        # trace a peel costs, against ~2 dead L2-resident tile loads per workgroup. The
        # clamped re-load lands in the slot body num_tiles reads as its dead K, and O
        # stages behind a full drain. Both halves copy tile tile_idx+2 into slot 3 -- K and V
        # occupy disjoint chunks of it, and the slot last held tile tile_idx-2, dead since body
        # tile_idx-1 -- so the distance is the same on both and the slot arithmetic has no half
        # to branch on.
        # Under the TDM carry this body BUILDS its successor's descriptor, not its own:
        # one tile further on, into the slot body tile_idx+1 will write. Phase advances by
        # one across the back edge, so that slot is this body's logical 0 -- already
        # computed above for v_curr. Its own copy was built a body ago and arrives as
        # tdm_view_prev.
        write_slot = _phys_base(0 if _tdm_carry else N_KV_PP - 1)
        prefetch_tile_idx = tile_idx + fx.Int32(KV_PREFETCH_DISTANCE)
        build_tile_idx = prefetch_tile_idx + fx.Int32(1 if _tdm_carry else 0)
        prefetch_row0 = _tile_row0(build_tile_idx)
        prefetch_valid = _kv_valid(build_tile_idx)
        prefetch_page_indices = kv_policy.indices(kv_state_prev)

        # This half's descriptor for the prefetched tile's K (LO) or V (HI) into the
        # oldest slot.
        # Built up front: pure, so its address VALU overlaps the drain; only the copy
        # itself must stay after the barrier.
        # Deferred only for the half that places it in the gemm's free wmma slots. The
        # lagging half issues its copies inside softmax instead (``_hi_tdm_pipeline``),
        # where there is no wmma to hide them under, so it keeps the eager build.
        prefetch_desc = _get_kv_desc(
            write_slot,
            prefetch_row0,
            prefetch_valid,
            prefetch_page_indices,
            lazy=USE_TDM_LOADER
            and (_tdm_carry or (spec.tap_tdm and not _is_lagging_softmax)),
        )

        def _k_emit(j):
            return k_mgr.load_one_to_reg(k_curr, j)

        def _v_emit(j):
            return v_mgr.load_one_to_reg(v_curr, j)

        def _issue_head(emit, first, last, carried=()):
            # Pin every fragment's loads in place. The ring consumes one group per
            # fragment, but the scheduler scatters the 20-deep burst freely --
            # in the dumps a partner load drifted 12+ slots back, so the wmma waited on
            # most of the burst (s_wait_dscnt 0x9 / 0x7) instead of the ring's 0x12.
            # NOT _keepalive -- that is a USE, so it drags an s_wait_dscnt 0x0 in with it.
            out = list(carried)
            for j in range(first, last):
                out.append(emit(j))
                if len(out) % _vld_group == 0:
                    rocdl.sched_barrier(0)
            return out

        def _vk_emit(j):
            # The ring runs V then K; past the V loads the head continues into K, matching
            # ``_pv_qk_gemm``'s emit. Both slots are resident, so either is issuable here.
            return _v_emit(j) if j < _num_vld else _k_emit(j - _num_vld)

        def _pvqk_head():
            # The first _num_head_carry loads came from the previous body (issued under its softmax);
            # only the remainder is issued here.
            return _issue_head(_vk_emit, _num_head_carry, _num_prefetch, head_carry)

        def _softmax_phase(s_in, o_in, anchor=()):
            # This lane's query (tile q_tile_idx) attends [q_min, q_max] in batch-relative kv.
            # None bounds are skipped, so a clean-region tile passes all-None and does
            # zero per-element masking. kv_len is passed only on the right-boundary
            # sub-loop, which is also what neutralizes the dead trailing softmax. All num_q_tiles
            # q-tiles go in ONE call so their tree reductions emit interleaved.
            q_max_list = [
                seq_idx[q_tile_idx] + causal_off + window_right if mask_right else None
                for q_tile_idx in range(num_q_tiles)
            ]
            q_min_list = [
                seq_idx[q_tile_idx] + causal_off - window_left if mask_left else None
                for q_tile_idx in range(num_q_tiles)
            ]
            p_list, m_new_list, d_new_list, corr_list, rescale_masks = _softmax(
                s_list=s_in,
                m_prev_list=m_prev,
                d_prev_list=d_prev,
                lane_idx=lane_idx,
                n_block=n_block,
                kv_pos_base=kv_tile_start,
                kv_swap_delta=_kv_swap_delta,
                q_max_list=q_max_list,
                q_min_list=q_min_list,
                kv_len=kv_len,
                rescale_threshold=spec.rescale_threshold,
                defer_rescale=spec.defer_rescale,
                s_scale=_s_scale,
            )

            # Uniform values whose s_wait_kmcnt belongs HERE -- at the end of softmax
            # main, still ahead of the deferred-rescale branch. The wait binds to the
            # use, and MachineSink chases the use, so this placement is the whole point.
            if anchor:
                rocdl.sched_barrier(0)
                _keepalive_sgpr(anchor)
                rocdl.sched_barrier(0)

            # Rescale each q-tile's running O by this tile's corr. The leading half
            # rescales at the END of the body and the next body's PV accumulates onto the
            # result; the lagging half rescales before its own PV. Same product either way.
            # Under deferral the wide multiply is gated behind a non-divergent scf.if that
            # fires only when a running max actually moved, with ONE branch covering all num_q_tiles
            # rows -- neither row moves in the common case, so the steady state is a single
            # not-taken s_cbranch_vccz, and a row that stayed stale has corr == 1 exactly,
            # making its rescale inside the taken branch the identity.
            corr_vecs = [
                fx.full(8, fx.Float32(corr_list[q_tile_idx]), fx.Float32)
                for q_tile_idx in range(num_q_tiles)
            ]
            o_vecs = [
                [
                    fx.Vector(_ir(o_in[q_tile_idx][d_tile_idx]))
                    for d_tile_idx in range(d_tiles)
                ]
                for q_tile_idx in range(num_q_tiles)
            ]
            if rescale_masks is None:
                o_resc_list = [
                    [ov * corr_vecs[q_tile_idx] for ov in o_vecs[q_tile_idx]]
                    for q_tile_idx in range(num_q_tiles)
                ]
            else:
                # Folded HERE, not in _softmax: the ballots are VALU-produced SGPRs, so
                # keeping the s_or/s_cmp at the use site leaves the whole row-max chain
                # between the v_cmp and the turnaround. OR the raw masks, not the per-row
                # booleans -- one s_or_b32 covers all num_q_tiles rows.
                mask_any = rescale_masks[0]
                for _mask in rescale_masks[1:]:
                    mask_any = mask_any | _mask

                @flyc.jit
                def _maybe_rescale_all(o_flat_in, corr_flat, do_rescale):
                    result = o_flat_in
                    if do_rescale:
                        result = [ov * cv for ov, cv in zip(o_flat_in, corr_flat)]
                    return result

                # One flat list: the num_q_tiles rows share the folded condition, so they rescale
                # (or pass through) together.
                o_flat = list(
                    _maybe_rescale_all(
                        [v for row in o_vecs for v in row],
                        [
                            corr_vecs[q_tile_idx]
                            for q_tile_idx in range(num_q_tiles)
                            for _ in range(d_tiles)
                        ],
                        mask_any != fx.Int32(0),
                    )
                )
                o_resc_list = [
                    o_flat[q_tile_idx * d_tiles : (q_tile_idx + 1) * d_tiles]
                    for q_tile_idx in range(num_q_tiles)
                ]
            return p_list, m_new_list, d_new_list, o_resc_list

        # Only the drain barrier (the one before tensor_load_to_lds) is required; the wall
        # is pure scheduling. Dropping it halves the in-loop barriers and wins everywhere
        # except non-window-masked qk_hdim 256 (n_block 64), which regresses ~4%.
        # Compile-time constant, so both halves still agree on the barrier count.
        _keep_phase_wall = qk_hdim >= 256 and not (mask_left and mask_right)

        def _phase_barrier():
            # One half leaves the WMMA stream here as the other enters it; the
            # sched_barriers pin that split even when the s_barrier itself is gone.
            rocdl.sched_barrier(0)
            if _keep_phase_wall:
                _bare_barrier()
            rocdl.sched_barrier(0)

        def _resolve_tdm_views(ud, fallback):
            """The views the tap built in this body's wmma gaps, else a build emitted
            here. Either way they cross the back edge and are issued a body later."""
            if ud is not None and ud.get("tdm_views"):
                assert len(ud["tdm_views"]) == prefetch_desc.tensorcnt, (
                    f"{len(ud['tdm_views'])} of {prefetch_desc.tensorcnt} TDM views built"
                    " -- drain the tap before resolving"
                )
                return ud["tdm_views"]
            return fallback if fallback is not None else prefetch_desc.build_views()

        # The copy built a body ago. Its slot was published by the previous body's
        # copy_fence barrier, which the back edge has already crossed, so here is the
        # earliest legal point -- and one shape for both halves.
        if _tdm_carry and _is_lagging_softmax:
            # The lagging half has no wmma stream before its gemm, so here -- straight off
            # the back edge, past the previous body's copy_fence -- is its earliest slot.
            # The leading half issues inside its own gemm instead; see its _gemm_tap.
            tdm_issue_views(tdm_view_prev)

        # GEMM2(tile_idx-1) then GEMM1(tile_idx) on one ring: O += P^T(tile_idx-1) @ V(tile_idx-1), then
        # S^T = K(tile_idx) @ Q^T. The ring issues the per-fragment s_wait_dscnt.
        if _is_lagging_softmax:
            kv_state_next = kv_policy.advance(prefetch_tile_idx)
            if not _tdm_carry:
                prefetch_desc.async_load()
                if spec.describe:
                    for _mask, _count in _hi_tdm_pipeline(prefetch_desc.tensorcnt):
                        rocdl.sched_group_barrier(_mask, _count, 0)
            # Pin the LDS addresses AHEAD of softmax: they are v_add results feeding a
            # ds_load, so they force an `s_wait_alu va_vdst(0)`, and that wait drains the
            # whole VALU counter. Anchored after softmax it waits on softmax's own tail,
            # right where the head's ds_loads want to issue. Here the only outstanding
            # VALU is the previous body's, and softmax covers the address latency.
            # A USE anchors; sched_barrier does not.
            _keepalive(v_curr + k_curr)
            p_f32, m_new_list, d_new_list, o_resc = _softmax_phase(carry_prev, o_acc)
            # Keep the d_new tail above the narrowing's depctr cover: left free, the
            # scheduler sinks fadd_fastmath's final adds past it and core-macc is still
            # in flight at the ring's wmma. Mixed pipes retire out of order (SPG 4.3.7.1),
            # so LLVM drops the va_vdst distance and drains every refill instead. A
            # barrier cannot substitute -- it orders waves, not write-back.
            if spec.dnew_tail_fence:
                rocdl.sched_barrier(0)
            if _wmma_bound:
                _bare_barrier(NBAR_LO_WMMA)  # event 1
            # softmax-paced: head first, so the narrowing runs in its shadow rather
            # than behind it. wmma-paced: narrow first, so the head's ds_loads are the
            # last thing before the barrier and do not sit across the v_cvt run.
            if _wmma_bound:
                p_list = spec.narrow(p_f32, dtypes)
                _fake_use([v for pt in p_list for v in pt])
                pvqk_head = _pvqk_head()
            else:
                pvqk_head = _pvqk_head()
                p_list = spec.narrow(p_f32, dtypes)
                # Anchor the conversion in THIS block. Its only real use is past the
                # barrier, so MachineSink (which ignores sched_barrier) would otherwise
                # sink every v_cvt_pk_bf16_f32 into the gemm and interleave it with WMMA.
                _fake_use([v for pt in p_list for v in pt])
            _phase_barrier()
            _bar_tap, _bar_ud = _gemm_tap(
                prefetch_desc if _tdm_carry else None,
                signal_bar=NBAR_HI_WMMA if _wmma_bound else None,
                carry=_tdm_carry,
                describe=spec.describe,
            )
            o_out, s_acc = _pv_qk_gemm(
                v_emit=_v_emit,
                k_emit=_k_emit,
                vld_per_frag=v_mgr.loads_per_frag,
                p_list=p_list,
                q_frags_list=q_frags,
                v_hdim=v_hdim,
                n_block=n_block,
                warp_type=warp_type,
                o_acc_list=o_resc,
                head=pvqk_head,
                ring=_pvqk_ring,
                wmma_pv=_wmma_pv,
                wmma_qk=_wmma_qk,
                tap=_bar_tap,
                user_data=_bar_ud,
            )
            if _wmma_bound and not _bar_ud["barrier_signal"]["done_cnt"]:
                # The tap places the arrive in the first free gap past the last refill.
                # A gemm that refills to its final gap leaves none, and a missing arrive
                # is a hang, not a slowdown -- so guarantee it here.
                _bar_arrive(NBAR_HI_WMMA)
            carry_next = s_acc
            if _bar_ud is not None:
                _bar_ud["drain"](_bar_ud)
            if _tdm_carry:
                tdm_view_next = _resolve_tdm_views(_bar_ud, None)
            _copy_fence(*_kv_drain, num_dscnt=_num_head_carry)
            head_next = []
        else:
            # Pin the LDS addresses first, ahead of the narrowing and the drain: they are
            # v_add results feeding a ds_load, so they force an `s_wait_alu va_vdst(0)`
            # that drains the whole VALU counter. Anchored just above the head it waits on
            # the narrowing's v_cvt run, right where the head's ds_loads want to issue;
            # here the conversion covers the address latency instead. A USE anchors;
            # sched_barrier does not.
            _keepalive(v_curr + k_curr)
            if not _carry_narrow:
                # Past the latch: the carry crosses the back edge as f32, so the exit
                # test sits between the producing softmax and this narrowing. _keepalive
                # anchors it ahead of the drain -- MachineSink would otherwise push it
                # into the gemm.
                carry_prev = spec.narrow(carry_prev, dtypes)
                _fake_use([v for pt in carry_prev for v in pt])
            rocdl.sched_barrier(0)
            _copy_fence(*_kv_drain, num_dscnt=_num_head_carry)
            pvqk_head = _pvqk_head()
            _tdm_fallback = None
            _tap, _tap_data = _gemm_tap(
                prefetch_desc if (spec.tap_tdm or _tdm_carry) else None,
                NBAR_LO_WMMA if _wmma_bound else None,
                carry=_tdm_carry,
                issue_views=tdm_view_prev if _tdm_carry else None,
                describe=spec.describe,
            )
            if _tap_data is None or not _tap_data["has_tdm"]:
                if _tdm_carry:
                    _tdm_fallback = prefetch_desc.build_views()
                else:
                    prefetch_desc.async_load()
            o_acc, s_list = _pv_qk_gemm(
                v_emit=_v_emit,
                k_emit=_k_emit,
                vld_per_frag=v_mgr.loads_per_frag,
                p_list=carry_prev,
                q_frags_list=q_frags,
                v_hdim=v_hdim,
                n_block=n_block,
                warp_type=warp_type,
                o_acc_list=o_acc,
                head=pvqk_head,
                ring=_pvqk_ring,
                wmma_pv=_wmma_pv,
                wmma_qk=_wmma_qk,
                tap=_tap,
                user_data=_tap_data,
                unfence=spec.unfence,
                describe=spec.describe,
            )
            # As on the lagging half: a missing arrive is a hang, not a slowdown.
            if _wmma_bound and not (
                _tap_data and _tap_data["barrier_signal"]["done_cnt"]
            ):
                _bar_arrive(NBAR_LO_WMMA)
            if _tap_data is not None:
                # Whatever the gaps did not take -- build steps, loads, carried issues.
                _tap_data["drain"](_tap_data)
            if _tdm_carry:
                tdm_view_next = _resolve_tdm_views(_tap_data, _tdm_fallback)
                if _tap_data is None:
                    tdm_issue_views(tdm_view_prev)  # no tap took the carried copies
            _phase_barrier()
            # Ahead of softmax: nothing here consumes it, so the whole softmax covers
            # the kmcnt wait the next body's descriptor build opens with.
            kv_state_next = kv_policy.advance(prefetch_tile_idx)
            if kv_state_next:
                rocdl.sched_barrier(0)
            carry_f32, m_new_list, d_new_list, o_out = _softmax_phase(
                s_list, o_acc, anchor=kv_state_next
            )
            if _carry_narrow:
                # Narrow P here and carry bf16 over the back edge. _keepalive anchors it
                # in THIS block -- its only use is past the edge, so MachineSink would
                # push it into the next body's gemm.
                carry_next = spec.narrow(carry_f32, dtypes)
                _fake_use([v for pt in carry_next for v in pt])
            else:
                carry_next = carry_f32
            # Next body's ring head, issued here only when it is carried. wmma-bound
            # drops the carry (_num_head_carry == 0) so the head lands after the latch,
            # at the top of the next body, instead of in this body's tail.
            head_next = []
            # The next body's ring addresses are pure and used only past the back edge,
            # so MachineSink drops them below the ring-head barrier -- into the issue
            # slots the head's ds_loads want, and behind a wait they never needed. A USE
            # anchors them above it; `llvm.fake.use`, not `_keepalive`, which is a real
            # use and would drag a wait in with it.
            _fake_use(v_far_addrs + k_far_addrs)
            if _num_head_carry:
                if _wmma_bound:
                    _bare_barrier(NBAR_HI_WMMA)  # event 2
                _v_next = v_mgr.ds_ptrs_from_addrs(_vaddr_gen[1])
                head_next = _issue_head(
                    lambda j: v_mgr.load_one_to_reg(_v_next, j), 0, _num_head_carry
                )

        # Yield: num_q_tiles updated (m, d, O, P) groups, then the ds pointers and slot bases
        # left-rotated by one so slot 0 holds tile tile_idx (next body's PV) and the oldest
        # rotates into the write position.
        out = []
        for q_tile_idx in range(num_q_tiles):
            out += (
                [_raw(m_new_list[q_tile_idx]), _raw(d_new_list[q_tile_idx])]
                + [_raw(_o_pack(o_out[q_tile_idx]))]
                + [_raw(cv) for cv in carry_next[q_tile_idx]]
            )
        out += [_raw((phase + fx.Int32(1)) & fx.Int32(N_KV_PP - 1))]
        for _g in range(1, _num_vaddr_gens):
            out += [_raw(a) for a in _vaddr_gen[_g]]
        out += [_raw(a) for a in v_far_addrs]
        out += [_raw(a) for a in k_far_addrs]
        out += [_raw(h) for h in head_next]
        out += [_raw(v) for v in kv_state_next]
        if _tdm_carry:
            out += [_raw(x) for view in tdm_view_next for x in tdm_view_values(view)]
        return out

    # ---- Stream softmax tiles [start_tile_idx, num_tiles] through 3 sub-loops split by the
    # attention band, so interior tiles fully inside the band skip masking. clean_lo_idx /
    # clean_hi_idx are runtime split points, but each sub-loop's mask on/off is COMPILE-TIME.
    # The rotation state threads continuously through all three, leaving the slot
    # assignment intact, and the bounds are already softmax-tile indices, so the pipeline
    # shift only extends the last loop by one body (the dead-QK one).
    #   [start_tile_idx, clean_lo_idx)    left boundary   (emitted only when mask_left)
    #   [clean_lo_idx,   clean_hi_idx)    clean, no mask
    #   [clean_hi_idx,   num_tiles+1) right boundary + kv_len tail + the dead trailing body
    # clean_hi_idx = first tile that could need RIGHT masking = the WG's earliest query's
    # diagonal tile ((min q_max + 1)//n_block). Kept <= last_tile_idx so the tail tile stays in
    # the right loop, and >= start_tile_idx for a valid partition.
    if mask_right:
        wg_min_seq = (m_tile_idx * fx.Int32(BLOCK_M)) // fx.Int32(gqa_ratio)
        qmax_min = fx.max(wg_min_seq + causal_off + window_right, fx.Int32(0))
        clean_hi_idx = (qmax_min + fx.Int32(1)) // fx.Int32(n_block)
    else:
        clean_hi_idx = fx.Int32(num_tiles)
    clean_hi_idx = fx.max(fx.min(clean_hi_idx, last_tile_idx), start_tile_idx)

    # clean_lo_idx = first tile fully at/above the WG's latest query's window start
    # (ceildiv(max q_min, n_block)); clamped into [start_tile_idx, clean_hi_idx].
    if mask_left:
        wg_max_seq = fx.min(
            (m_tile_idx * fx.Int32(BLOCK_M) + fx.Int32(BLOCK_M - 1))
            // fx.Int32(gqa_ratio),
            q_len - fx.Int32(1),
        )
        qmin_max = fx.max(wg_max_seq + causal_off - window_left, fx.Int32(0))
        clean_lo_idx = (qmin_max + fx.Int32(n_block - 1)) // fx.Int32(n_block)
    else:
        clean_lo_idx = start_tile_idx
    clean_lo_idx = fx.min(fx.max(clean_lo_idx, start_tile_idx), clean_hi_idx)
    if mask_left:
        # The lagging half's softmax tile is tile_idx-1, so the clean loop must start one body
        # later or tile clean_lo_idx-1 would cross the left edge unmasked. The left loop
        # absorbs the extra body; over-masking a clean tile is a no-op. Only needed when
        # a left loop exists at all -- with mask_left off, clean_lo_idx == start_tile_idx and
        # shifting would drop the first body entirely.
        clean_lo_idx = fx.min(clean_lo_idx + fx.Int32(1), clean_hi_idx)

    @flyc.jit
    def _run_tiles(state, lo_i32, hi_i32, *, mask_left, mask_right, kv_len):
        final_state = state
        for tile, carried in range(fx.Index(lo_i32), fx.Index(hi_i32), 1, init=state):
            next_state = main_loop(
                fx.Int32(tile),
                list(carried),
                mask_left=mask_left,
                mask_right=mask_right,
                kv_len=kv_len,
            )
            final_state = yield next_state
        return final_state

    state = _init
    if mask_left:
        state = _run_tiles(
            state,
            start_tile_idx,
            clean_lo_idx,
            mask_left=mask_left,
            mask_right=mask_right,
            kv_len=None,
        )
    state = _run_tiles(
        state, clean_lo_idx, clean_hi_idx, mask_left=None, mask_right=None, kv_len=None
    )
    state = _run_tiles(
        state,
        clean_hi_idx,
        fx.Int32(num_tiles) + 1,
        mask_left=mask_left,
        mask_right=mask_right,
        kv_len=kv_len,
    )
    final = state
    if not _is_lagging_softmax:
        # Partner for the lagging half's prologue filler -- without it the two halves
        # disagree on the barrier count. It also orders this half's O stores against its
        # OWN last K reads: this half's last in-loop barrier is the PHASE one, which sits
        # BEFORE the gemm, so wave 1 could otherwise store O into final[0]'s K chunk while
        # wave 0 is still reading K out of it.
        _bare_barrier()

    # All 16 chunks belong to K|V now, so O cannot be placed on slots the loop happens to
    # be done with -- it takes group 0 outright, one 20 KB chunk per wave, behind a FULL
    # drain and a rendezvous. The drain retires every outstanding copy (two tiles deep at
    # this point, including the trailing body's dead clamped ones); the barrier then makes
    # sure no wave is still reading a tile another wave is about to overwrite with O.
    _copy_wait(*_kv_drain_depths(*_kv_drain))
    _bare_barrier()
    o_lds_warp = lds_base + warp_idx * fx.Int32(LDS_QO_BYTES)
    return _epi_state(
        m_list=[
            fx.Float32(final[q_tile_idx * _q_state_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ],
        d_list=[
            fx.Float32(final[q_tile_idx * _q_state_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ],
        o_list=[
            _o_unpack(fx.Vector(final[q_tile_idx * _q_state_slots + 2]), d_tiles)
            for q_tile_idx in range(num_q_tiles)
        ],
        o_lds_warp=o_lds_warp,
    )


def attention_core_one_kv_tile(
    *,
    spec,
    qk_hdim,
    v_hdim,
    n_block,
    mask_left,
    mask_right,
    return_lse,
    has_sink,
    gqa_ratio,
    num_q_tiles_per_wave,
    ptr_O,
    ptr_Q,
    ptr_K,
    ptr_V,
    ptr_LSE,
    ptr_sink,
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_o_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,
    lse_num_records_bytes,
    q_start,
    q_len,
    kv_start,
    kv_len,
    window_left,
    window_right,
    warp_idx,
    lds_base,
    paged=None,
    **dtypes,  # the kernel's element-type kwargs, handed to ``spec`` untouched
):
    """Whole-attention compute for a workgroup whose band fits in ONE KV tile.

    Warp specialization buys nothing here: with a single tile there is no next tile to
    prefetch, so there is nothing for a producer half to run ahead on and no PV/QK
    ping-pong to anti-phase. All 8 waves run this one trace -- QK, softmax, PV -- and the
    only thing the wave's half still decides is which of K or V it copies from VRAM, a
    runtime branch rather than a second trace.

    Everything the pipelined core needs for a tile stream is gone: no loop, no slot
    rotation, no carried P/S hand-off, no clamped prefetch, no dead half-bodies. The one
    tile lands in physical slot 0 while Q sits in slot 1 and O stages through slots 1|2,
    so the tile is never overwritten and the whole body needs exactly ONE barrier -- the
    fence that publishes the tile.
    """
    _pvqk_ring = spec.ring_size(num_q_tiles_per_wave, qk_hdim, v_hdim)
    _wmma_pv, _wmma_qk = spec.wmmas(dtypes)
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave
    )
    _q_scale = softmax_scale * fx.Float32(LOG2E) if spec.q_scale_in_loader else None
    _s_scale = None if spec.q_scale_in_loader else softmax_scale * fx.Float32(LOG2E)
    num_q_tiles = num_q_tiles_per_wave

    q_mgr, k_mgr, v_mgr = spec.build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        **dtypes,
    )
    _SPLIT_STRIDE = 6 * LDS_CHUNK_BYTES
    slot_bytes = 2 * LDS_CHUNK_BYTES
    for _label, _bytes in (
        ("K", k_mgr.get_lds_size_in_byte()),
        ("V", v_mgr.get_lds_size_in_byte()),
    ):
        assert (
            _bytes % KV_LDS_SPLITS == 0 and _bytes // KV_LDS_SPLITS <= LDS_CHUNK_BYTES
        ), (
            f"{_label} split {_bytes // KV_LDS_SPLITS}B exceeds the {LDS_CHUNK_BYTES}B chunk "
            f"(qk_hdim={qk_hdim}, v_hdim={v_hdim}, n_block={n_block})"
        )
    assert q_mgr.warp_lds_size_in_byte() <= LDS_QO_BYTES

    # The tile is physical slot 0: K at chunks 0|6, V at 1|7.
    k_buf = lds_base
    v_buf = lds_base + fx.Int32(LDS_CHUNK_BYTES)
    assert KV_LDS_SPLITS == 2, "parity order needs a 2-way split"
    _is_odd_warp = warp_idx & fx.Int32(1)
    _read_order_lo = _is_odd_warp * fx.Int32(_SPLIT_STRIDE)
    _read_order = [_read_order_lo, fx.Int32(_SPLIT_STRIDE) - _read_order_lo]
    _kv_swap_delta = _is_odd_warp * fx.Int32(n_block // 2)

    def _split_bufs(b):
        return [b + o for o in _read_order]

    _q_chunk_sel = (warp_idx & fx.Int32(1)) ^ ((warp_idx >> fx.Int32(2)) & fx.Int32(1))
    q_lds_warp = (
        lds_base
        + fx.Int32(slot_bytes)
        + _q_chunk_sel * fx.Int32(_SPLIT_STRIDE)
        + (warp_idx >> fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
    )
    q_mgr.load_q_to_vgpr_part1(
        ptr_Q=ptr_Q,
        stride_q_seq=stride_q_seq,
        stride_q_head=stride_q_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        block_x=_m_tile_idx(),
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        ptr_lds_warp=q_lds_warp,
    )

    _, causal_off, kv_len_wg, _ = _wg_kv_span(
        n_block=n_block,
        mask_right=mask_right,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        q_len=q_len,
        kv_len=kv_len,
        window_right=window_right,
    )

    # Both descriptors are pure; only the copy one of them issues is warp-dependent.
    _kv_ctx = ProducerCtx(
        producer_warp=warp_idx % fx.Int32(KV_PRODUCER_WARPS),
        num_producer_warps=KV_PRODUCER_WARPS,
        lane_idx=lane_idx,
    )
    k_desc = k_mgr.load_descriptor(
        ptr_lds=[k_buf, k_buf + fx.Int32(_SPLIT_STRIDE)],
        ptr_src=ptr_K,
        stride_seq=stride_k_seq,
        stride_head=stride_k_head,
        head=kv_head,
        row0=kv_start,
        valid=kv_len_wg,
        ctx=_kv_ctx,
    )
    v_desc = v_mgr.load_descriptor(
        ptr_lds=[v_buf, v_buf + fx.Int32(_SPLIT_STRIDE)],
        ptr_src=ptr_V,
        stride_seq=stride_v_seq,
        stride_head=stride_v_head,
        head=kv_head,
        row0=kv_start,
        valid=kv_len_wg,
        ctx=_kv_ctx,
    )

    @flyc.jit
    def _issue_kv(is_lo):
        if is_lo:
            k_desc.async_load()
        else:
            v_desc.async_load()

    _is_lo = warp_idx < fx.Int32(NUM_WAVES // 2)
    _num_tdm_copies = max(k_desc.tensorcnt, v_desc.tensorcnt) or -1
    _num_async_copies = max(k_desc.asynccnt, v_desc.asynccnt) or -1
    if USE_TDM_LOADER:
        # The tile misses Q's chunks entirely, so it goes out before Q is read and its
        # global latency overlaps Q's. Waves differ in how many copies they issued, so
        # part2 drains only down to the count EVERY wave has in flight.
        _issue_kv(_is_lo)
        tdm_ops.tensor_wait(min(k_desc.tensorcnt, v_desc.tensorcnt))
        q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)
    else:
        # V1 puts Q's own stage on asynccnt and part2 waits a depth counted over Q alone.
        q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)
        _issue_kv(_is_lo)
    # The only barrier in the body: a wave's counters bound its own copies, so this is
    # what publishes the tile to the other seven.
    _copy_fence(*_kv_drain_depths(_num_tdm_copies, _num_async_copies))

    k_lds = k_mgr.ds_load_ptrs(ptr_lds=_split_bufs(k_buf), lane_idx=lane_idx)
    v_lds = v_mgr.ds_load_ptrs(ptr_lds=_split_bufs(v_buf), lane_idx=lane_idx)

    def _k_emit(j):
        return k_mgr.load_one_to_reg(k_lds, j)

    def _v_emit(j):
        return v_mgr.load_one_to_reg(v_lds, j)

    _, s_list = _pv_qk_gemm(
        v_emit=None,
        k_emit=_k_emit,
        vld_per_frag=v_mgr.loads_per_frag,
        p_list=[[] for _ in range(num_q_tiles)],
        q_frags_list=q_frags,
        v_hdim=v_hdim,
        n_block=n_block,
        warp_type=WarpType.LO,
        o_acc_list=[[] for _ in range(num_q_tiles)],
        ring=_pvqk_ring,
        wmma_pv=_wmma_pv,
        wmma_qk=_wmma_qk,
        phase="qk",
    )

    # PV's ring head goes out before softmax so its LDS latency hides under the VALU.
    _num_prefetch = _ring_num_prefetch(v_mgr.num_ds_loads(), _pvqk_ring, PVQK_LAG)
    rocdl.sched_barrier(0)
    pv_head = []
    for j in range(_num_prefetch):
        pv_head.append(_v_emit(j))
        if len(pv_head) % v_mgr.loads_per_frag == 0:
            rocdl.sched_barrier(0)
    rocdl.sched_barrier(0)

    if has_sink:
        num_heads_q = gpu.grid_dim.y * fx.Int32(gqa_ratio)
        m_prev = [
            _load_sink_logit(ptr_sink, q_head_idx[q_tile_idx], num_heads_q)
            * fx.Float32(LOG2E)
            for q_tile_idx in range(num_q_tiles)
        ]
        d_prev = [fx.Float32(1.0) for _ in range(num_q_tiles)]
    else:
        m_prev = [fx.Float32(BIG_NEG) for _ in range(num_q_tiles)]
        d_prev = [fx.Float32(0.0) for _ in range(num_q_tiles)]
    # This tile is both the first and the last, so it always carries the kv_len tail and
    # O needs no rescale: the seed is 0 and corr*0 == 0 whatever the running max does.
    p_f32, m_new_list, d_new_list, _corr, _masks = _softmax(
        s_list=s_list,
        m_prev_list=m_prev,
        d_prev_list=d_prev,
        lane_idx=lane_idx,
        n_block=n_block,
        kv_pos_base=fx.Int32(0),
        kv_swap_delta=_kv_swap_delta,
        q_max_list=[
            seq_idx[q_tile_idx] + causal_off + window_right if mask_right else None
            for q_tile_idx in range(num_q_tiles)
        ],
        q_min_list=[
            seq_idx[q_tile_idx] + causal_off - window_left if mask_left else None
            for q_tile_idx in range(num_q_tiles)
        ],
        kv_len=kv_len,
        rescale_threshold=spec.rescale_threshold,
        defer_rescale=spec.defer_rescale,
        s_scale=_s_scale,
    )
    p_list = spec.narrow(p_f32, dtypes)
    _keepalive([v for pt in p_list for v in pt])
    o_list, _ = _pv_qk_gemm(
        v_emit=_v_emit,
        k_emit=None,
        vld_per_frag=v_mgr.loads_per_frag,
        p_list=p_list,
        q_frags_list=q_frags,
        v_hdim=v_hdim,
        n_block=n_block,
        warp_type=WarpType.LO,
        o_acc_list=None,
        head=pv_head,
        ring=_pvqk_ring,
        wmma_pv=_wmma_pv,
        wmma_qk=_wmma_qk,
        phase="pv",
    )

    # O stages through physical slots 1 and 2 -- Q's chunks, dead since the prologue, and
    # never touched by the tile in slot 0. Nothing is in flight and no wave can still be
    # reading them, so the epilogue needs neither a drain nor a rendezvous.
    o_lds_warp = (
        (_is_odd_warp > fx.Int32(0)).select(
            lds_base + fx.Int32(2 * slot_bytes), lds_base + fx.Int32(slot_bytes)
        )
        + ((warp_idx >> fx.Int32(1)) & fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
        + (warp_idx >> fx.Int32(2)) * fx.Int32(_SPLIT_STRIDE)
    )
    return _epi_state(
        m_list=m_new_list, d_list=d_new_list, o_list=o_list, o_lds_warp=o_lds_warp
    )
