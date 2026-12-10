# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MHA Forward Prefill kernel — ``m32x8`` design, gfx1250 (MI400 / mi450).

A clean FlyDSL kernel written in the high-level layout-algebra style
(tiled copy / tiled MMA + ``SharedAllocator``).

``m32x8`` names the threadgroup shape: **8 waves per threadgroup**, each wave
owning a **32-row** Q span (2 adjacent 16-row WMMA tiles). gfx1250 runs wave32,
so a threadgroup is ``8 * 32 = 256`` threads and ``BLOCK_M = 32 * 8 = 256`` Q
rows. (The leading ``32`` is per-wave Q rows; ``16`` is the WMMA M dimension.)

Layout support — two device kernels over one shared compute core (option B):
  - ``kn_fmha_fwd_prefill_a16w16_m32x8_thd``  — varlen THD, driven by ``cu_seqlens``.
  - ``kn_fmha_fwd_prefill_a16w16_m32x8_bshd`` — batched BSHD, uniform ``seq_len`` scalar
    (no ``cu_seqlens`` tensors → nothing transient to bake into a CUDA graph).
Both resolve their per-workgroup base offsets + sequence bounds, then call the
layout-agnostic ``_core_attention`` helper.

Scope — v1 (this file is intentionally config-agnostic in its name):
  - ``qk_hdim in {64, 128, 192, 256}`` (D_qk), ``v_hdim in {64, 128, 256}`` (D_v); they are
    independent. ``n_block`` is picked by ``pick_n_block`` (128 at qk_hdim <= 128,
    64 at 192/256). v_hdim 256 runs at BLOCK_M 128 only: the BLOCK_M 256 O tile
    does not fit its LDS staging chunk
  - dtype: bf16 for Q/K/V/O
  - grouped-query attention (GQA): ``gqa = nheads_q // nheads_k``
  - causal and non-causal

``qk_hdim``, ``v_hdim`` and the dtype are compile-time (build-time) parameters
captured by the builder closure, so they never appear in the file name and can
be generalized later without changing the runtime kernel signatures.

Target: gfx1250, wave32, 8 waves per threadgroup (256 threads).
"""

import functools
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import arith, gpu, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.jit.utils.chip_info import get_lds_capacity_bytes
from aiter.ops.flydsl.kernels import buffer_ops

from ..kernels_common import LOG2E
from ..tensor_shim import _run_compiled

# Q/K/V staging managers (own their LDS swizzles + async copy schedules). They are
# self-contained: this kernel maintains its own arch constants below and passes the
# config each manager needs through its constructor.
#
# Single source of truth for gfx1250 Expert Scheduling Mode 2 (DEP_MODE=2). Lives
# in fmha_buffer_managers. Under mode 2 the LLVM setreg (via the
# amdgpu-expert-scheduling-mode hint, set in _ensure_*_kernel) makes LLVM insert all
# depctr covers itself for the plain intrinsics the kernel emits.
from .fmha_buffer_managers import (
    ENABLE_SCHED_MODE2,
    KManagerPaged,
    KManagerV1,
    KManagerV2,
    ProducerCtx,
    QManagerV1,
    QManagerV2,
    VManagerPaged,
    GATHER_INDEX_BITS,
    GATHER_ROWS,
    VManagerV1,
    VManagerV2,
    _ir,
    tdm_issue_views,
    tdm_view_from_values,
    tdm_view_values,
)
from .fmha_utils import (
    BLOCK_SIZE,
    DTYPE_MAP,
    LDS_CHUNK_BYTES,
    LDS_QO_BYTES,
    NUM_Q_TILES_CHOICES,
    NUM_WAVES,
    TORCH_DTYPE_MAP,
    WAVE_SIZE,
    WMMA_M,
    PagedSpec,
    _alloc_lds,
    WMMA_ISSUE_CYCLES,
    _bar_arrive,
    _nbar_declare,
    _nbar_join,
    _bare_barrier,
    _block_m,
    _concat,
    _ContiguousKVPolicy,
    _copy_fence,
    _copy_wait,
    _epi_state,
    _is_paged_layout_supported,
    _keepalive,
    _fake_use,
    _keepalive_sgpr,
    _kv_drain_depths,
    _lane_id,
    _load_seqlen_pair,
    _load_sink_logit,
    _m_tile_idx,
    _o_manager,
    _o_pack,
    _o_unpack,
    _packed_tile_indices,
    _PagedKVPolicy,
    _pick_num_q_tiles,
    _ring_drive,
    _ring_num_prefetch,
    _SG_LDSDMA,
    _SG_SALU,
    _setprio_inc_wg,
    _to_vgpr,
    _tree_reduce_multi,
    _warp_id,
    _wg_kv_span,
    _zero_slot,
    exp2_fastmath,
    fadd_fastmath,
    fadd_no_reassoc,
    fmax_fastmath,
    fmul_fastmath,
    fsub_fastmath,
    permute_xor,
    s_buffer_load,
    schedule_bank,
    supports_gqa_ratio,
)

# ============================================================================
# Threadgroup / arch constants
# ============================================================================


# "m32x8": each wave owns WMMA_ROW_PER_WAVE adjacent 16-row (WMMA M) Q sub-tiles →
# BLOCK_M = 16 * 2 * 8 = 256 Q rows per threadgroup. Each wave's 2 tiles are
# contiguous: warp i owns rows [i*32, i*32+32) = tiles 2i, 2i+1.
WMMA_N = 16  # kv rows per WMMA tile (the S^T=K@Q^T output's n_block-direction axis)
WMMA_K = 32  # WMMA contraction depth (bf16 v_wmma_f32_16x16x32); d-tile width
WMMA_ROW_PER_WAVE = 2  # Q WMMA tiles per wave (the "x2" step from m16x8 to m32x8)
BLOCK_M = WMMA_M * WMMA_ROW_PER_WAVE * NUM_WAVES  # 256
# 1 => BLOCK_M 128 ("m16x8"), 2 => BLOCK_M 256. Chosen per call by _pick_num_q_tiles.


# A wave owns WMMA_M * num_q_tiles contiguous packed (seq, q_head_in_group) rows, and Q/O
# describe that tile with ONE rectangular TDM box. That only works when a head group is
# never split across waves: either a wave holds whole groups, or it sits inside one.


# Causal work grows with the M index, so dispatch the heavy tiles first.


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


DEFAULT_QK_HDIM = 128
DEFAULT_V_HDIM = 128
DEFAULT_DTYPE = "bf16"
# What THIS kernel serves. DTYPE_MAP is shared with the 8-bit sibling and names every
# dtype, so validation must gate on this, never on the map's keys.
SUPPORTED_DTYPES = ("bf16", "fp16")
SUPPORTED_TORCH_DTYPES = tuple(TORCH_DTYPE_MAP[d] for d in SUPPORTED_DTYPES)
SUPPORTED_QK_HDIM = (64, 128, 192, 256)
SUPPORTED_V_HDIM = (64, 128, 256)

# KV sequence block (columns of one QK GEMM tile). Configurable; 64 for now.
N_BLOCK_CHOICES = (32, 64, 128, 256)
# ---- LDS chunk layout: 16 x 20 KB = 320 KB, the whole budget. ----
# 4 K|V slots, each tile split 2-way along n_block. Slots are grouped in PAIRS: group
# g = slot//2 owns 8 chunks at g*160 KB, and inside a group the two ".1" halves sit
# ``_SPLIT_STRIDE`` = 80 KB above the ".0" halves. 20 KB (not the 18 KB the widest tile
# needs) is what keeps every tile's two halves in DIFFERENT 64 KB segments -- at 18 KB
# the straddling chunks put V[1] and K[3] back in one segment.
#
#   K[0][0]   0.. 20  seg 0      K[2][0] 160..180  seg 2
#   V[0][0]  20.. 40  seg 0      V[2][0] 180..200  seg 2,3
#   K[1][0]  40.. 60  seg 0      K[3][0] 200..220  seg 3
#   V[1][0]  60.. 80  seg 0,1    V[3][0] 220..240  seg 3
#   K[0][1]  80..100  seg 1      K[2][1] 240..260  seg 3,4
#   V[0][1] 100..120  seg 1      V[2][1] 260..280  seg 4
#   K[1][1] 120..140  seg 1,2    K[3][1] 280..300  seg 4
#   V[1][1] 140..160  seg 2      V[3][1] 300..320  seg 4
#
# Q and O own no LDS -- they time-share KV chunks. Q takes group 1 (slots 2,3) because
# those are the last slots the prologue fills; O takes group 0 behind a full TDM drain.
KV_LDS_SPLITS = 2  # halves one K (or V) tile is split into along n_block

DEFAULT_N_BLOCK = 64
# Auto-picked n_block, widest first: a wider tile must still fit one chunk per split half
# and the register file (128 doubles the live fragment state, spilling above this hdim).
N_BLOCK_PREF = (128, 64)
N_BLOCK_WIDE_MAX_QK_HDIM = 128

# K|V LDS slots the main loop rotates through, and the prefetch distance that follows
# from it: body ``u`` reads V(u-1) from slot 0 and K(u) from slot 1 while tiles u+1 and
# u+2 are in flight into slots 2 and 3, so the tile this body issues is u + (N_KV_PP-2).
# 3 slots (distance 1) left s_wait_tensorcnt exposed; the 4th slot is what buys distance
# 2. Two slots would need V written into the slot this body still reads, which also
# races the carried ring head.
N_KV_PP = 4
KV_PREFETCH_DISTANCE = N_KV_PP - 2

# Softmax runs in log2 units: LOG2E is folded into Q by the Q loader's bf16 multiply, so
# the inner loop is a plain exp2_fastmath(S' - m) and m/LSE live in the log2 domain.

# Deferred oaccu rescale (FAv4, hk_mla spec §9.1.1): corr == 1 when the running max does
# not move, so keep m STALE while the row max stays within RESCALE_THRESHOLD natural
# logits of it and skip the full-width multiply. False (or threshold < 0) always rescales.
ENABLE_DEFER_RESCALE = True
RESCALE_THRESHOLD = 8.0

# Running-max seed: finite big-negative, not -inf, so a fully-masked row keeps m finite
# and softmax's (m_prev - m_new) / fma(s, .., -m) never do -inf arithmetic (NaN).
# exp2_fastmath(big_neg - real) still underflows to 0. Masked scores themselves stay -inf.
BIG_NEG = -1.0e30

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


def _is_wmma_bound(qk_hdim, v_hdim, n_block, num_q_tiles):
    """Compile-time: is this shape's body paced by the wmma stream or by softmax?

    The ONE pacing classifier. It decides the ring-head named barriers, the leading
    half's narrowed P carry and the lagging half's narrow/head order -- all of which
    are bets on the same thing, so they must not be able to disagree.

    Cycles against VALU ops, not counts against a width: a wmma costs
    WMMA_ISSUE_CYCLES and a softmax element SOFTMAX_VALU_PER_ELEM, and dropping both
    coefficients mis-scales the comparison by their ratio. That is what the old
    ``_wmma_per_kv_tile > n_block`` form did, and it called 256/128 at num_q_tiles=1
    softmax-paced (48 wmma vs n_block 64) where the cycle model and a thread trace
    both say wmma-paced (384 cycles vs 336 VALU)."""
    wmma_cycles = (
        WMMA_ISSUE_CYCLES
        * num_q_tiles
        * (
            (v_hdim // WMMA_M) * (n_block // (2 * WMMA_N))
            + (n_block // WMMA_N) * (qk_hdim // WMMA_K)
        )
    )
    softmax_valu = num_q_tiles * (
        SOFTMAX_VALU_PER_ELEM * n_block + SOFTMAX_VALU_PER_ROW
    )
    return wmma_cycles > WMMA_BOUND_MIN_RATIO * softmax_valu


# Compile-time Q/K/V loader select. False = V1 (cluster_load_async), True = V2 (TDM,
# HW OOB, far fewer address VGPRs). The two differ only in transport, so this picks a
# class pair and no call site branches on it. O is selected separately by O_VARIANT.
USE_TDM_LOADER = True

# K/V producer specialization: LO issues every K copy, HI every V copy, each wave taking
# one dense n_block/KV_PRODUCER_WARPS row band, so a half's counter tracks one operand.
KV_PRODUCER_WARPS = NUM_WAVES // 2

# LO/HI anti-phase (FA3 ping-pong). Same tile stream, same barrier count, opposite phase:
#   LO body tile_idx:  gemm(tile_idx)                 | BAR | softmax(tile_idx)
#   HI body tile_idx:  softmax(tile_idx-1) + rescale  | BAR | gemm(tile_idx)
# so one half is in the WMMA stream while the other is in the softmax VALU stream. HI
# carries s_acc instead of P, seeded to -inf so its dead leading softmax is a no-op.
# O writer variant (decoupled from USE_TDM_LOADER): "v1" swizzled LDS + buffer_store (fastest so
# far), "v2" TDM store (padding ignored -> contiguous LDS -> bank conflict, slow), "v3" padded LDS +
# global_store_async_from_lds_b128.

# LDS->VGPR ring for the fused PV+QK WMMA stream (``_pv_qk_gemm``). Holds only RING loads
# live at 4 VGPR each, num_prefetch = RING - 2*LAG in flight, instead of bursting a whole
# tile before the first wmma. Keep RING a multiple of 4 -- an odd wrap flips slot parity,
# costing a cycle on half the wmma.
PVQK_LAG = 2


def get_pvqk_ring_size(num_q_tiles, qk_hdim, vo_hdim):
    """PV+QK ring depth. Empirical: tuned per (qk_hdim, vo_hdim) on sq=sk=16k/64k.
    28 never spills on any config, but loses 0.6-3% on qk=256 and on v=64 unless
    qk=128. num_q_tiles never changed the verdict."""
    del num_q_tiles
    if qk_hdim >= 256 or (vo_hdim == 64 and qk_hdim != 128):
        return 20
    return 28


# Ring-head loads issued at the END of a body (under the softmax VALU) and carried across
# the back edge, instead of at the top of the body that consumes them. Clamped to
# num_prefetch; 0 restores the un-carried head. Costs 4 VGPR per carried load.
PVQK_HEAD_CARRY = 20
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
# Additionally describe each stretch to IGroupLP. Needs PVQK_UNFENCE_GEMM. Measured a LOSS
# and OFF: the pipeline solver reschedules the whole region, which costs more in broken
# VOPD pairs and extra waitcnt than the TDM bubble it removes.
PVQK_USE_SCHED_GROUPS = True
# Build each body's TDM descriptor ONE BODY EARLY and carry the finished view across the
# back edge, so its address SALU rides the producing body's wmma stream instead of landing
# on the issue's critical path. Only the tensor_load itself must stay behind
# s_barrier_wait -- the LDS slot is not free before it. Costs no extra paged state: the
# index prefetch goes one tile deeper, not one generation wider.
PVQK_TDM_CARRY = True

# NOTE: the remaining tiling constants (chunk sizes, K/V write-tile + V swizzle
# granularity) live inside fmha_buffer_managers.py — they are intrinsic to the
# managers' LDS layouts, so the kernel no longer declares them here.


# ============================================================================
# Small device helpers
# ============================================================================


# ============================================================================
# Compute stages
# ============================================================================


def _wmma(a, b, c):
    """v_wmma_f32_16x16x32_{bf16,f16} (gfx1250, wave32): C[16x16 f32] = A[16x32] @
    B[32x16] + C, with operand reuse off. ``a``/``b`` are v16 16-bit fragments, ``c`` a
    v8 f32 accumulator; returns the raw v8 f32 result, feedable straight back as ``c``.
    """
    v8f32 = fx.Vector.make_type(8, fx.Float32)
    wmma = (
        rocdl.wmma_f32_16x16x32_f16
        if a.dtype is fx.Float16
        else rocdl.wmma_f32_16x16x32_bf16
    )
    # modC defaults to WMMACModifier::none (== the old modC=0); omit it.
    return wmma(v8f32, _ir(a), _ir(b), _ir(c), reuseA=False, reuseB=False).result


def _convert_vectors(vec_lists, dtype):
    """Convert a list of lists of vectors to ``dtype``."""
    return [[v.to(dtype) for v in row] for row in vec_lists]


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
):
    """Online-softmax update for one KV tile, for ALL num_q_tiles q-WMMA-tiles this wave owns.

    Every ``*_list`` argument and return is length num_q_tiles (= num_q_tiles_per_wave). The num_q_tiles rows are
    independent (each owns its S, running m/d and mask bounds) but share the tile's K/V,
    so processing them together lets ``_tree_reduce_multi`` interleave their max/sum trees
    and dual-issue the combines, hiding each other's cross-lane permute latency. ``s_list`` is
    already in log2 units (the loader folds softmax_scale*LOG2E into Q), so exp is exp2.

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
    f32 = T.f32
    neg_inf = fx.Float32(float("-inf"))
    _defer = ENABLE_DEFER_RESCALE and RESCALE_THRESHOLD >= 0.0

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
                RESCALE_THRESHOLD * LOG2E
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
    diff_list = []
    for r in range(num_q_tiles):
        m_splat = fx.Vector.filled(8, m_new_list[r], fx.Float32)
        row = []
        for kv_frag_idx in range(num_kv_frags):
            svec = fx.Vector.from_elements(
                s_masked_list[r][kv_frag_idx * 8 : (kv_frag_idx + 1) * 8], fx.Float32
            )
            dvec = fx.Vector(arith.subf(_raw(svec), _raw(m_splat)))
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
    ring_lag=PVQK_LAG,
    vld_per_frag=2,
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
                out_list[q_tile_idx][d_tile_idx] = _wmma(v_frag, p_frag, acc)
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
            s_acc_list[q_tile_idx][kv] = _wmma(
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
        refill_burst=PVQK_REFILL_BURST,
    )
    # Hand the high-priority slot to this wave's SIMD-mate, which under anti-phase is
    # entering its own gemm now. Its prologue (TDM issue, address SALU, ring head) then
    # runs at high priority and its wmma chain starts earlier.
    rocdl.sched_barrier(0)
    _setprio_inc_wg(2)
    return out_list, s_acc_list


# ============================================================================
# Shared, layout-agnostic compute core
# ============================================================================


# Keys ``_attention_prologue`` shares with the compute cores' kwarg dict.
_PROLOGUE_KEYS = (
    "qk_hdim",
    "v_hdim",
    "n_block",
    "mask_left",
    "mask_right",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "ptr_Q",
    "ptr_K",
    "ptr_V",
    "softmax_scale",
    "stride_q_seq",
    "stride_k_seq",
    "stride_v_seq",
    "stride_q_head",
    "stride_k_head",
    "stride_v_head",
    "q_start",
    "q_len",
    "kv_start",
    "kv_len",
    "window_left",
    "window_right",
    "elem_dtype",
    "paged",
)


def _build_managers(
    *,
    qk_hdim,
    v_hdim,
    n_block,
    gqa_ratio,
    num_q_tiles_per_wave,
    elem_dtype,
    paged=None,
):
    """The Q/K/V staging managers both cores use; USE_TDM_LOADER picks the transport.

    Pure object construction -- no IR is emitted until a manager method is called, so
    sharing this between the cores cannot move the generated code.
    """
    if paged is not None:
        # Q is dense whatever the KV pool looks like; only K/V gather.
        return (
            QManagerV2(
                qk_hdim=qk_hdim,
                gqa_ratio=gqa_ratio,
                num_waves=NUM_WAVES,
                q_tiles_per_wave=num_q_tiles_per_wave,
                elem_dtype=elem_dtype,
            ),
            KManagerPaged(
                qk_hdim=qk_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
            VManagerPaged(
                v_hdim=v_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
        )
    if USE_TDM_LOADER:
        return (
            QManagerV2(
                qk_hdim=qk_hdim,
                gqa_ratio=gqa_ratio,
                num_waves=NUM_WAVES,
                q_tiles_per_wave=num_q_tiles_per_wave,
                elem_dtype=elem_dtype,
            ),
            KManagerV2(
                qk_hdim=qk_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
            VManagerV2(
                v_hdim=v_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
        )
    return (
        QManagerV1(
            qk_hdim=qk_hdim,
            gqa_ratio=gqa_ratio,
            num_waves=NUM_WAVES,
            q_tiles_per_wave=num_q_tiles_per_wave,
            elem_dtype=elem_dtype,
        ),
        KManagerV1(
            qk_hdim=qk_hdim,
            n_block=n_block,
            elem_dtype=elem_dtype,
        ),
        VManagerV1(
            v_hdim=v_hdim,
            n_block=n_block,
            elem_dtype=elem_dtype,
        ),
    )


def _attention_prologue(
    *,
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
    elem_dtype,
    paged,  # PagedSpec, or None for a dense KV band
    warp_idx,  # runtime fx.Int32 wave index
    lds_base,  # LDS base (fx.Int32), allocated once by the caller (_alloc_lds)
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

    # softmax_scale*LOG2E, folded into Q by the loader's bf16 multiply.
    _q_scale = softmax_scale * fx.Float32(LOG2E)

    # K/V staging: N_KV_PP slots of 2 LDS_CHUNK_BYTES chunks each, every tile split 2-way
    # along n_block into chunks 4 apart (different 64 KB segments). Q time-shares group 1,
    # O group 0 behind a full drain -- see the 16-chunk map up top.
    q_mgr, k_mgr, v_mgr = _build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
        elem_dtype=elem_dtype,
        paged=paged,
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
        return (lds_base if base is None else base) + (
            slot_idx >> fx.Int32(1)
        ) * fx.Int32(_GROUP_BYTES) + (slot_idx & fx.Int32(1)) * fx.Int32(slot_bytes)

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
        PVQK_TDM_CARRY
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


schedule_bank.initialized = False
schedule_bank.func = None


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
_SG_VALU, _SG_TDM = 0x002, 0x800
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


def _gemm_tap(desc=None, signal_bar=None, carry=False, issue_views=None):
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
    ``user_data["barrier_signal"]["done_cnt"]`` whether the arrive was placed.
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
                if PVQK_USE_SCHED_GROUPS and not carry:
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
            user_data["issue"]["placed"] = True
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

    return tap, {
        "refill": {"done_cnt": 0},
        "tdm": {"done_cnt": 0},
        "tdm_views": [],
        "issue": {"done_cnt": 0, "placed": False},
        "barrier_signal": {"done_cnt": 0},
        "w": 0,
        "ready_at": 0,
        "ring_due": None,
        "emitted": False,
        "groups": [],
        "has_tdm": has_tdm,
    }


def _attention_core_multi_kv_tiles(
    *,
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
    elem_dtype,  # compile-time fx.BFloat16 / fx.Float16 for Q/K/V/P/O fragments
    paged=None,  # consumed by the prologue; here only so one kwarg dict serves both
):
    """Layout-agnostic m32x8 compute, shared by the THD and BSHD kernel entries.

    Takes over from ``_attention_prologue`` (Q already in VGPR, the first tiles already
    in flight) and hands ``_attention_epilogue`` the finished softmax/O state. The caller
    dispatches on runtime ``warp_type``, tracing this body once per compile-time value;
    the two instantiations differ only in their main-loop phase ordering (LO drives the
    K load, HI shadows it), which is why only this middle part is duplicated.
    """
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    _pvqk_ring = get_pvqk_ring_size(num_q_tiles_per_wave, qk_hdim, v_hdim)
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
    _kv_drain = prologue["kv_counts"][
        WarpType.LO if warp_type.is_lo else WarpType.HI
    ]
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
    _wmma_bound = _is_wmma_bound(qk_hdim, v_hdim, n_block, num_q_tiles)
    # Per-q-tile carried state: [m, d, O, P_0 .. P_{num_kv_frags-1}]. The leading half
    # carries P already narrowed to elem_dtype; the lagging half carries the f32 s_acc in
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
    _carry_narrow = _wmma_bound and not _is_lagging_softmax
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
                    else fx.full(8, 0.0, elem_dtype if _carry_narrow else fx.Float32)
                )
                for _ in range(num_kv_frags)
            ]
        )

    # ---- One ds_load base-pointer set per slot plus the slot's byte base, carried as
    # iter_args and LEFT-ROTATED in the yield, so no runtime "% N_KV_PP" is evaluated. ----
    k_lds_ld = [
        k_mgr.ds_load_ptrs(ptr_lds=_k_lds_bufs(_PHYSICAL_SLOT[i]), lane_idx=lane_idx)
        for i in range(N_KV_PP)
    ]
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
            lazy=USE_TDM_LOADER and (_tdm_carry or not _is_lagging_softmax),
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
            rocdl.sched_barrier(0)
            if _wmma_bound:
                _bare_barrier(NBAR_LO_WMMA)  # event 1
            # softmax-paced: head first, so the narrowing runs in its shadow rather
            # than behind it. wmma-paced: narrow first, so the head's ds_loads are the
            # last thing before the barrier and do not sit across the v_cvt run.
            if _wmma_bound:
                p_list = _convert_vectors(p_f32, elem_dtype)
                _fake_use([v for pt in p_list for v in pt])
                pvqk_head = _pvqk_head()
            else:
                pvqk_head = _pvqk_head()
                p_list = _convert_vectors(p_f32, elem_dtype)
                # Anchor the conversion in THIS block. Its only real use is past the
                # barrier, so MachineSink (which ignores sched_barrier) would otherwise
                # sink every v_cvt_pk_bf16_f32 into the gemm and interleave it with WMMA.
                _fake_use([v for pt in p_list for v in pt])
            _phase_barrier()
            _bar_tap, _bar_ud = _gemm_tap(
                prefetch_desc if _tdm_carry else None,
                signal_bar=NBAR_HI_WMMA if _wmma_bound else None,
                carry=_tdm_carry,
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
                tap=_bar_tap,
                user_data=_bar_ud,
            )
            if _wmma_bound and not _bar_ud["barrier_signal"]["done_cnt"]:
                # The tap places the arrive in the first free gap past the last refill.
                # A gemm that refills to its final gap leaves none, and a missing arrive
                # is a hang, not a slowdown -- so guarantee it here.
                _bar_arrive(NBAR_HI_WMMA)
            carry_next = s_acc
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
                carry_prev = _convert_vectors(carry_prev, elem_dtype)
                _fake_use([v for pt in carry_prev for v in pt])
            rocdl.sched_barrier(0)
            _copy_fence(*_kv_drain, num_dscnt=_num_head_carry)
            pvqk_head = _pvqk_head()
            _tdm_fallback = None
            _tap, _tap_data = _gemm_tap(
                prefetch_desc,
                NBAR_LO_WMMA if _wmma_bound else None,
                carry=_tdm_carry,
                issue_views=tdm_view_prev if _tdm_carry else None,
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
                tap=_tap,
                user_data=_tap_data,
                unfence=PVQK_UNFENCE_GEMM,
                describe=PVQK_USE_SCHED_GROUPS,
            )
            # As on the lagging half: a missing arrive is a hang, not a slowdown.
            if _wmma_bound and not (
                _tap_data and _tap_data["barrier_signal"]["done_cnt"]
            ):
                _bar_arrive(NBAR_LO_WMMA)
            if _tdm_carry:
                tdm_view_next = _resolve_tdm_views(_tap_data, _tdm_fallback)
                if not (_tap_data and _tap_data["issue"]["placed"]):
                    tdm_issue_views(tdm_view_prev)  # no free gap took it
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
                carry_next = _convert_vectors(carry_f32, elem_dtype)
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


def _attention_core_one_kv_tile(
    *,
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
    elem_dtype,
    paged=None,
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
    _pvqk_ring = get_pvqk_ring_size(num_q_tiles_per_wave, qk_hdim, v_hdim)
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave
    )
    _q_scale = softmax_scale * fx.Float32(LOG2E)
    num_q_tiles = num_q_tiles_per_wave

    q_mgr, k_mgr, v_mgr = _build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        elem_dtype=elem_dtype,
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
    )
    p_list = _convert_vectors(p_f32, elem_dtype)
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


def _store_o_lse(
    *,
    o_mgr,
    m_list,
    d_list,
    o_list,
    d_tiles,
    num_q_tiles,
    ptr_O,
    stride_o_seq,
    stride_o_head,
    q_start,
    q_len,
    kv_head,
    m_tile_idx,
    warp_idx,
    lane_idx,
    o_lds_warp,
    seq_idx,
    q_head_idx,
    return_lse,
    ptr_LSE,
    lse_base_elems,
    lse_num_records_bytes,
    stride_lse_seq,
    stride_lse_head,
):
    """Normalize, stage and store O (and optionally LSE) for this wave's num_q_tiles q-tiles.

    Shared tail of both compute cores; ``o_lds_warp`` is the caller's choice of which
    finished KV chunk this wave stages through."""
    for q_tile_idx in range(num_q_tiles):
        # Normalize this q-tile's O by its running denom d, then reshape+store to VRAM.
        # o_final[d_tile_idx] lane l elem si = sum_kv P[q,kv] V[kv, d_tile_idx*16+(l//16)*8+si]
        # (unnormalized); divide by the per-query denom d (peer-consistent across the
        # lane pair) to finish softmax. OManager masks rows with seq >= q_len.
        d_final = d_list[q_tile_idx]
        o_final = o_list[q_tile_idx]
        # Fully-masked row (d_final==0): 1/0=inf, o_final=0, 0*inf=NaN -> guard to O=0.
        inv_denom = (d_final > fx.Float32(0.0)).select(
            fx.Float32(1.0) / d_final, fx.Float32(0.0)
        )
        inv_denom_vec = fx.full(8, fx.Float32(inv_denom), fx.Float32)
        o_norm = [o_final[d_tile_idx] * inv_denom_vec for d_tile_idx in range(d_tiles)]
        if q_tile_idx > 0:
            rocdl.s_wait_dscnt(0)  # drain prev q-tile's O ring/DS ops before reuse
        o_mgr.store_o_to_vram(
            ptr_O=ptr_O,
            o_base_elems=fx.Int32(0),
            stride_o_seq=stride_o_seq,
            stride_o_head=stride_o_head,
            q_start=q_start,
            q_len=q_len,
            kv_head=kv_head,
            block_x=m_tile_idx,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            ptr_lds_warp=o_lds_warp,
            o_frags=o_norm,
            qtile=q_tile_idx,
        )

    # ---- LSE store (optional). LSE = (m_final + log2(d_final)) / LOG2E: m is carried in
    # log2 units of the scaled score and d is domain-free, so one multiply converts both,
    # matching torch.logsumexp(scale * Q @ K^T, dim=kv). The lane pair (l, l^16) holds
    # each query identically, so store once from the kv_half_idx==0 lanes, masked by
    # seq < q_len; buffer_store redirects mask-drops to byte 0x7FFFFFFF.
    if return_lse:
        khalf0 = (lane_idx // fx.Int32(WMMA_M)) == fx.Int32(0)
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        for q_tile_idx in range(num_q_tiles):
            m_final = m_list[q_tile_idx]
            d_final = d_list[q_tile_idx]
            # fx.log2 lowers to the HW v_log_f32 (base-2), matching m's log2 domain.
            lse_val = (m_final + fx.log2(d_final)) * fx.Float32(1.0 / LOG2E)
            lse_mask = khalf0 & (seq_idx[q_tile_idx] < q_len)
            lse_off_el = (
                lse_base_elems
                + seq_idx[q_tile_idx] * stride_lse_seq
                + q_head_idx[q_tile_idx] * stride_lse_head
            )
            # Pre-mask the offset (OOB rows -> 0x7fffffff) and pass mask=None so the
            # store maps 1:1 to a single buffer_store with masking already SSA-visible.
            lse_off_masked = lse_mask.select(
                lse_off_el * fx.Int32(4), fx.Int32(0x7FFFFFFF)
            )
            buffer_ops.buffer_store(
                lse_val, lse_rsrc, lse_off_masked, mask=None, offset_is_bytes=True
            )


# Keys ``_attention_epilogue`` shares with the compute cores' kwarg dict.
_EPILOGUE_KEYS = (
    "v_hdim",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "return_lse",
    "elem_dtype",
    "ptr_O",
    "ptr_LSE",
    "stride_o_seq",
    "stride_o_head",
    "stride_lse_seq",
    "stride_lse_head",
    "lse_base_elems",
    "lse_num_records_bytes",
    "q_start",
    "q_len",
)


def _epi_state_zeros(*, num_q_tiles_per_wave, v_hdim):
    """Type exemplar for the warp-type scf.if. Both branches overwrite it, so the
    constants are dead; the rewriter needs the names bound before the branch."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    return _epi_state(
        m_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        d_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        o_list=[
            [fx.full(8, 0.0, fx.Float32) for _ in range(d_tiles)]
            for _ in range(num_q_tiles)
        ],
        o_lds_warp=fx.Int32(0),
    )


def _attention_epilogue(
    *,
    epi_state,
    rendezvous,  # compile-time: the multi core leaves KV copies in O's chunk
    warp_idx,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    return_lse,
    elem_dtype,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,
    lse_num_records_bytes,
    q_start,
    q_len,
):
    """The O/LSE tail, traced once per build instead of once per warp type.

    Every core hands back the same flat state -- [m, d, O_0..O_{d_tiles-1}] per q-tile
    plus the LDS chunk this wave stages O through -- and everything else here is a pure
    function of the launch, so the warp-type scf.if can close before it."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    _q_epi_slots = 2 + d_tiles
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles
    )
    if rendezvous:
        # O's chunk halves are shared by wave pairs and still hold the trailing dead KV
        # copies; each half drained only its own, so the pair meets before the ds_writes.
        _bare_barrier()
    _store_o_lse(
        o_mgr=_o_manager(
            v_hdim=v_hdim,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles,
            elem_dtype=elem_dtype,
        ),
        m_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ],
        d_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ],
        o_list=[
            [
                fx.Vector(epi_state[q_tile_idx * _q_epi_slots + 2 + d_tile_idx])
                for d_tile_idx in range(d_tiles)
            ]
            for q_tile_idx in range(num_q_tiles)
        ],
        d_tiles=d_tiles,
        num_q_tiles=num_q_tiles,
        ptr_O=ptr_O,
        stride_o_seq=stride_o_seq,
        stride_o_head=stride_o_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        m_tile_idx=_m_tile_idx(),
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        o_lds_warp=fx.Int32(epi_state[num_q_tiles * _q_epi_slots]),
        seq_idx=seq_idx,
        q_head_idx=q_head_idx,
        return_lse=return_lse,
        ptr_LSE=ptr_LSE,
        lse_base_elems=lse_base_elems,
        lse_num_records_bytes=lse_num_records_bytes,
        stride_lse_seq=stride_lse_seq,
        stride_lse_head=stride_lse_head,
    )


def _zero_fill_attention(
    *,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    return_lse,
    has_sink,
    ptr_sink,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_num_records_bytes,
    q_start,
    q_len,
    elem_dtype,
):
    """q_len>0 with kv_len==0 (cross-attention): softmax over an empty KV set, so O=0 for
    this WG's valid query rows and LSE=-inf -- or LSE=sink[head] with a sink, exp(sink)
    being the only surviving term. Flat coalesced b128 write, no WMMA layout."""
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    thread_idx = _warp_id() * fx.Int32(WAVE_SIZE) + _lane_id()
    kv_head = fx.Int32(gpu.block_id("y"))
    row0 = _m_tile_idx() * fx.Int32(BLOCK_M)
    g = fx.Int32(gqa_ratio)
    _chunk_elems = 8  # bf16 per b128 store
    num_chunks_per_row = v_hdim // _chunk_elems  # b128 chunks per O row

    # i64: an i32 product (large total_q * stride) can overflow negative, then the
    # descriptor sign-extends it to a huge bound, defeating the 0x7FFFFFFF OOB drop.
    o_num_records_bytes = fx.Int64(q_start + q_len) * fx.Int64(stride_o_seq) * 2
    o_rsrc = buffer_ops.create_buffer_resource(
        ptr_O, num_records_bytes=o_num_records_bytes
    )
    zero_o = fx.full(_chunk_elems, 0.0, elem_dtype)
    for r in range(BLOCK_M * num_chunks_per_row // BLOCK_SIZE):
        chunk_idx = (
            fx.Int32(r * BLOCK_SIZE) + thread_idx
        )  # flat b128-chunk index this round
        packed_row_idx = row0 + chunk_idx // fx.Int32(num_chunks_per_row)
        d = (chunk_idx % fx.Int32(num_chunks_per_row)) * fx.Int32(_chunk_elems)
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        off = (q_start + seq) * stride_o_seq + head * stride_o_head + d
        off_masked = (seq < q_len).select(off * fx.Int32(2), fx.Int32(0x7FFFFFFF))
        buffer_ops.buffer_store(
            zero_o, o_rsrc, off_masked, mask=None, offset_is_bytes=True
        )

    if return_lse:
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        packed_row_idx = row0 + thread_idx  # one LSE per packed row, one row per thread
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        if has_sink:
            num_heads_q = gpu.grid_dim.y * g
            lse_val = _load_sink_logit(ptr_sink, head, num_heads_q)
        else:
            lse_val = fx.Float32(float("-inf"))
        off = (q_start + seq) * stride_lse_seq + head * stride_lse_head
        off_masked = (seq < q_len).select(off * fx.Int32(4), fx.Int32(0x7FFFFFFF))
        if BLOCK_M < BLOCK_SIZE:
            off_masked = (thread_idx < fx.Int32(BLOCK_M)).select(
                off_masked, fx.Int32(0x7FFFFFFF)
            )
        buffer_ops.buffer_store(
            lse_val, lse_rsrc, off_masked, mask=None, offset_is_bytes=True
        )


# ============================================================================
# Builder — one device kernel per (layout, config)
# ============================================================================


def kv_split_bytes(qk_hdim, v_hdim, n_block, elem_dtype):
    """Bytes one half of a 2-way-split K and V tile occupies, straight from the active
    managers -- n_block//KV_LDS_SPLITS rows of hdim*sizeof(elem) plus their per-row pad
    (16 B for K, 32 B for V)."""
    k_cls = KManagerV2 if USE_TDM_LOADER else KManagerV1
    v_cls = VManagerV2 if USE_TDM_LOADER else VManagerV1
    k_mgr = k_cls(qk_hdim=qk_hdim, n_block=n_block, elem_dtype=elem_dtype)
    v_mgr = v_cls(v_hdim=v_hdim, n_block=n_block, elem_dtype=elem_dtype)
    return (
        k_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
        v_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
    )


def pick_n_block(qk_hdim, v_hdim, elem_dtype):
    """Widest n_block from N_BLOCK_PREF whose split K and V tiles each still fit one
    LDS_CHUNK_BYTES chunk and whose hdim is within N_BLOCK_WIDE_MAX_QK_HDIM. At bf16 that
    is 128 for qk_hdim 128 and 64 for 192/256."""
    for candidate_n_block in N_BLOCK_PREF:
        if candidate_n_block > DEFAULT_N_BLOCK and qk_hdim > N_BLOCK_WIDE_MAX_QK_HDIM:
            continue
        if (
            max(kv_split_bytes(qk_hdim, v_hdim, candidate_n_block, elem_dtype))
            <= LDS_CHUNK_BYTES
        ):
            return candidate_n_block
    raise ValueError(
        f"no n_block in {N_BLOCK_PREF} fits the {LDS_CHUNK_BYTES}B chunk "
        f"(qk_hdim={qk_hdim}, v_hdim={v_hdim})"
    )


@functools.cache
def build_fmha_fwd_prefill_a16w16_m32x8(
    *,
    layout: str = "thd",
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    n_block: int | None = None,
    dtype_str: str = DEFAULT_DTYPE,
    page_size: int | None = None,
    mask_left: bool = False,
    mask_right: bool = False,
    one_kv_tile: bool = False,
    return_lse: bool = False,
    has_sink: bool = False,
    gqa_ratio: int = 1,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    """Build the m32x8 device kernel for a given layout ("thd" varlen or "bshd" batched)
    plus config; every parameter here is compile-time and baked into the trace.
    ``gqa_ratio`` (= ``nheads_q // nheads_kv``) is among them so the per-lane ``% / //``
    fold to shift/and when it is a power of two.
    """
    assert layout in (
        "thd",
        "bshd",
        "paged",
    ), f"layout must be thd|bshd|paged, got {layout!r}"
    assert (page_size is None) == (
        layout != "paged"
    ), "page_size is required for layout='paged' and rejected otherwise"
    # qk_hdim (D_qk) is a WMMA_K multiple; v_hdim (D_v) a WMMA_M multiple. Independent.
    assert (
        qk_hdim in SUPPORTED_QK_HDIM and v_hdim in SUPPORTED_V_HDIM
    ), f"supports qk_hdim in {SUPPORTED_QK_HDIM} x v_hdim in {SUPPORTED_V_HDIM}, got {qk_hdim}/{v_hdim}"
    assert (
        dtype_str in SUPPORTED_DTYPES
    ), f"dtype_str must be in {list(SUPPORTED_DTYPES)}, got {dtype_str!r}"
    ELEM_DTYPE = DTYPE_MAP[dtype_str]
    assert gqa_ratio >= 1, f"gqa_ratio must be >= 1, got {gqa_ratio}"
    assert (
        num_q_tiles_per_wave in NUM_Q_TILES_CHOICES
    ), f"num_q_tiles_per_wave must be in {NUM_Q_TILES_CHOICES}, got {num_q_tiles_per_wave}"
    if n_block is None:
        n_block = pick_n_block(qk_hdim, v_hdim, ELEM_DTYPE)
    assert (
        n_block in N_BLOCK_CHOICES
    ), f"n_block must be in {N_BLOCK_CHOICES}, got {n_block}"

    QK_HDIM = qk_hdim
    V_HDIM = v_hdim
    N_BLOCK = int(n_block)
    MASK_LEFT = bool(mask_left)
    MASK_RIGHT = bool(mask_right)
    PAGE_SIZE = None if page_size is None else int(page_size)
    if PAGE_SIZE is not None:
        assert (
            PAGE_SIZE & (PAGE_SIZE - 1) == 0
        ), f"page_size must be a power of two, got {PAGE_SIZE}"
        assert not one_kv_tile, "paged uses the multi-tile core"
    LOG2_PAGE = None if PAGE_SIZE is None else PAGE_SIZE.bit_length() - 1
    ONE_KV_TILE = bool(one_kv_tile)
    RET_LSE = bool(return_lse)
    HAS_SINK = bool(has_sink)
    GQA_RATIO = int(gqa_ratio)
    NUM_Q_TILES = int(num_q_tiles_per_wave)

    if layout == "paged":

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def kn_fmha_fwd_prefill_a16w16_m32x8_paged(
            ptr_O: fx.Pointer,
            ptr_Q: fx.Pointer,
            ptr_K: fx.Pointer,
            ptr_V: fx.Pointer,
            ptr_LSE: fx.Pointer,
            ptr_sink: fx.Pointer,
            ptr_cu_seqlens_q: fx.Pointer,
            ptr_kv_indptr: fx.Pointer,
            ptr_kv_page_indices: fx.Pointer,
            ptr_kv_last_page_lens: fx.Pointer,
            softmax_scale: fx.Float32,
            stride_q_seq: fx.Int32,
            stride_k_seq: fx.Int32,
            stride_v_seq: fx.Int32,
            stride_o_seq: fx.Int32,
            stride_q_head: fx.Int32,
            stride_k_head: fx.Int32,
            stride_v_head: fx.Int32,
            stride_o_head: fx.Int32,
            stride_lse_seq: fx.Int32,
            stride_lse_head: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            num_page_entries: fx.Int32,
            num_pool_rows: fx.Int32,
        ):
            """Paged entry: Q comes from qo_indptr as in THD, but this batch's KV is a
            page list, so kv_len is derived from the page count and the last page's
            fill. Positions stay sequence-relative (kv_start = 0); the page table
            supplies the pool row."""
            batch = fx.Int32(gpu.block_id("z"))
            q_start, q_end = _load_seqlen_pair(ptr_cu_seqlens_q, batch)
            q_len = q_end - q_start
            page_lo, page_hi = _load_seqlen_pair(ptr_kv_indptr, batch)
            num_pages = page_hi - page_lo
            last_page_len = s_buffer_load(
                ptr_kv_last_page_lens,
                batch,
                1,
                num_records_bytes=fx.Int32(gpu.grid_dim.z) * fx.Int32(4),
            )[0]
            kv_start = fx.Int32(0)
            kv_len = (num_pages > fx.Int32(0)).select(
                ((num_pages - fx.Int32(1)) << fx.Int32(LOG2_PAGE)) + last_page_len,
                fx.Int32(0),
            )

            # LSE is [nheads_q, total_q]. Bound the buffer resource by the last element
            # this batch can touch over BOTH axes; a seq-only bound is exact only when
            # seq is the major axis.
            num_heads_q = gpu.grid_dim.y * fx.Int32(GQA_RATIO)
            lse_base_elems = q_start * stride_lse_seq
            lse_num_records_bytes = (
                fx.Int64(q_start + q_len - fx.Int32(1)) * fx.Int64(stride_lse_seq)
                + fx.Int64(num_heads_q - fx.Int32(1)) * fx.Int64(stride_lse_head)
                + 1
            ) * 4

            # The grid is sized for max_seqlen_q, so in a ragged batch a short sequence
            # leaves whole WGs past its end with no row to compute AND none to zero.
            first_row = _m_tile_idx() * fx.Int32(_block_m(NUM_Q_TILES))
            tile_has_rows = first_row < q_len * fx.Int32(GQA_RATIO)
            # An empty batch must not enter the core: kv_len==0 would write O/0 = NaN.
            if (q_len > fx.Int32(0)) & (kv_len > fx.Int32(0)) & tile_has_rows:
                _core_kwargs = {
                    "qk_hdim": QK_HDIM,
                    "v_hdim": V_HDIM,
                    "n_block": N_BLOCK,
                    "mask_left": MASK_LEFT,
                    "mask_right": MASK_RIGHT,
                    "return_lse": RET_LSE,
                    "has_sink": HAS_SINK,
                    "gqa_ratio": GQA_RATIO,
                    "num_q_tiles_per_wave": NUM_Q_TILES,
                    "ptr_O": ptr_O,
                    "ptr_Q": ptr_Q,
                    "ptr_K": ptr_K,
                    "ptr_V": ptr_V,
                    "ptr_LSE": ptr_LSE,
                    "ptr_sink": ptr_sink,
                    "softmax_scale": softmax_scale,
                    "stride_q_seq": stride_q_seq,
                    "stride_k_seq": stride_k_seq,
                    "stride_v_seq": stride_v_seq,
                    "stride_o_seq": stride_o_seq,
                    "stride_q_head": stride_q_head,
                    "stride_k_head": stride_k_head,
                    "stride_v_head": stride_v_head,
                    "stride_o_head": stride_o_head,
                    "stride_lse_seq": stride_lse_seq,
                    "stride_lse_head": stride_lse_head,
                    "lse_base_elems": lse_base_elems,
                    "lse_num_records_bytes": lse_num_records_bytes,
                    "q_start": q_start,
                    "q_len": q_len,
                    "kv_start": kv_start,
                    "kv_len": kv_len,
                    "window_left": window_left,
                    "window_right": window_right,
                    "elem_dtype": ELEM_DTYPE,
                    "paged": PagedSpec(
                        ptr_page_indices=ptr_kv_page_indices,
                        num_page_entries=num_page_entries,
                        page_base=page_lo,
                        page_size=PAGE_SIZE,
                        num_pool_rows=num_pool_rows,
                    ),
                }
                # Exactly one core reaches the binary: the host decides from the shape (bshd) or
                # from max_seqlen_k (thd) whether every WG sees a single KV tile.
                lds_base = _alloc_lds()
                warp_idx = _warp_id()

                _epi_state_out = _epi_state_zeros(
                    num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
                )
                if ONE_KV_TILE:
                    _epi_state_out = _attention_core_one_kv_tile(
                        warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
                    )
                else:
                    if _is_wmma_bound(QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES):
                        # Once per kernel: a second declaration renumbers the ids.
                        _nbar_declare(2, NUM_WAVES)
                        _bare_barrier()
                    # One traced copy of Q's load and the first KV tiles, outside the
                    # warp-type branch; the two halves differ only under its own branches.
                    _prologue = _attention_prologue(
                        warp_idx=warp_idx,
                        lds_base=lds_base,
                        **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
                    )
                    # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
                    if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.LO,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                    else:
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.HI,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                # One traced copy of the O/LSE tail, outside the warp-type branch.
                _attention_epilogue(
                    epi_state=_epi_state_out,
                    rendezvous=not ONE_KV_TILE,
                    warp_idx=warp_idx,
                    **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
                )
            elif (q_len > fx.Int32(0)) & tile_has_rows:
                # Cross-attention tail: q_len>0 but kv_len==0 -> O=0, LSE=-inf (or sink).
                _zero_fill_attention(
                    v_hdim=V_HDIM,
                    gqa_ratio=GQA_RATIO,
                    num_q_tiles_per_wave=NUM_Q_TILES,
                    return_lse=RET_LSE,
                    has_sink=HAS_SINK,
                    ptr_sink=ptr_sink,
                    ptr_O=ptr_O,
                    ptr_LSE=ptr_LSE,
                    stride_o_seq=stride_o_seq,
                    stride_o_head=stride_o_head,
                    stride_lse_seq=stride_lse_seq,
                    stride_lse_head=stride_lse_head,
                    lse_num_records_bytes=lse_num_records_bytes,
                    q_start=q_start,
                    q_len=q_len,
                    elem_dtype=ELEM_DTYPE,
                )

        return kn_fmha_fwd_prefill_a16w16_m32x8_paged

    if layout == "thd":

        @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
        def kn_fmha_fwd_prefill_a16w16_m32x8_thd(
            ptr_O: fx.Pointer,
            ptr_Q: fx.Pointer,
            ptr_K: fx.Pointer,
            ptr_V: fx.Pointer,
            ptr_LSE: fx.Pointer,
            ptr_sink: fx.Pointer,
            ptr_cu_seqlens_q: fx.Pointer,
            ptr_cu_seqlens_k: fx.Pointer,
            softmax_scale: fx.Float32,
            stride_q_seq: fx.Int32,
            stride_k_seq: fx.Int32,
            stride_v_seq: fx.Int32,
            stride_o_seq: fx.Int32,
            stride_q_head: fx.Int32,
            stride_k_head: fx.Int32,
            stride_v_head: fx.Int32,
            stride_o_head: fx.Int32,
            stride_lse_seq: fx.Int32,
            stride_lse_head: fx.Int32,
            window_left: fx.Int32,
            window_right: fx.Int32,
            max_seqlen_q: fx.Int32,
            max_seqlen_k: fx.Int32,
        ):
            """Varlen THD entry: this batch's token ranges come from cu_seqlens
            (batch = grid.z)."""
            batch = fx.Int32(gpu.block_id("z"))
            q_start, q_end = _load_seqlen_pair(ptr_cu_seqlens_q, batch)
            kv_start, kv_end = _load_seqlen_pair(ptr_cu_seqlens_k, batch)
            q_len = q_end - q_start
            kv_len = kv_end - kv_start

            # LSE is [nheads_q, total_q]. Bound the buffer resource by the last element
            # this batch can touch over BOTH axes; a seq-only bound is exact only when
            # seq is the major axis.
            num_heads_q = gpu.grid_dim.y * fx.Int32(GQA_RATIO)
            lse_base_elems = q_start * stride_lse_seq
            lse_num_records_bytes = (
                fx.Int64(q_start + q_len - fx.Int32(1)) * fx.Int64(stride_lse_seq)
                + fx.Int64(num_heads_q - fx.Int32(1)) * fx.Int64(stride_lse_head)
                + 1
            ) * 4

            # An empty batch must not enter the core: kv_len==0 would write O/0 = NaN.
            # Nor a tile past this batch's queries: grid.x is sized by max_seqlen_q, so a
            # shorter sequence's trailing tiles own no packed row. They would stream the
            # whole KV band with every row masked and store nothing. The condition is
            # uniform across the workgroup's waves, so they skip together.
            first_row = _m_tile_idx() * fx.Int32(_block_m(NUM_Q_TILES))
            tile_has_rows = first_row < q_len * fx.Int32(GQA_RATIO)
            if (q_len > fx.Int32(0)) & (kv_len > fx.Int32(0)) & tile_has_rows:
                _core_kwargs = {
                    "qk_hdim": QK_HDIM,
                    "v_hdim": V_HDIM,
                    "n_block": N_BLOCK,
                    "mask_left": MASK_LEFT,
                    "mask_right": MASK_RIGHT,
                    "return_lse": RET_LSE,
                    "has_sink": HAS_SINK,
                    "gqa_ratio": GQA_RATIO,
                    "num_q_tiles_per_wave": NUM_Q_TILES,
                    "ptr_O": ptr_O,
                    "ptr_Q": ptr_Q,
                    "ptr_K": ptr_K,
                    "ptr_V": ptr_V,
                    "ptr_LSE": ptr_LSE,
                    "ptr_sink": ptr_sink,
                    "softmax_scale": softmax_scale,
                    "stride_q_seq": stride_q_seq,
                    "stride_k_seq": stride_k_seq,
                    "stride_v_seq": stride_v_seq,
                    "stride_o_seq": stride_o_seq,
                    "stride_q_head": stride_q_head,
                    "stride_k_head": stride_k_head,
                    "stride_v_head": stride_v_head,
                    "stride_o_head": stride_o_head,
                    "stride_lse_seq": stride_lse_seq,
                    "stride_lse_head": stride_lse_head,
                    "lse_base_elems": lse_base_elems,
                    "lse_num_records_bytes": lse_num_records_bytes,
                    "q_start": q_start,
                    "q_len": q_len,
                    "kv_start": kv_start,
                    "kv_len": kv_len,
                    "window_left": window_left,
                    "window_right": window_right,
                    "elem_dtype": ELEM_DTYPE,
                    "paged": None,
                }
                # Exactly one core reaches the binary: the host decides from the shape (bshd) or
                # from max_seqlen_k (thd) whether every WG sees a single KV tile.
                lds_base = _alloc_lds()
                warp_idx = _warp_id()

                _epi_state_out = _epi_state_zeros(
                    num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
                )
                if ONE_KV_TILE:
                    _epi_state_out = _attention_core_one_kv_tile(
                        warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
                    )
                else:
                    if _is_wmma_bound(QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES):
                        # Once per kernel: a second declaration renumbers the ids.
                        _nbar_declare(2, NUM_WAVES)
                        _bare_barrier()
                    # One traced copy of Q's load and the first KV tiles, outside the
                    # warp-type branch; the two halves differ only under its own branches.
                    _prologue = _attention_prologue(
                        warp_idx=warp_idx,
                        lds_base=lds_base,
                        **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
                    )
                    # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
                    if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.LO,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                    else:
                        _epi_state_out = _attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=WarpType.HI,
                            lds_base=lds_base,
                            prologue=_prologue,
                            **_core_kwargs,
                        )
                # One traced copy of the O/LSE tail, outside the warp-type branch.
                _attention_epilogue(
                    epi_state=_epi_state_out,
                    rendezvous=not ONE_KV_TILE,
                    warp_idx=warp_idx,
                    **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
                )
            elif (q_len > fx.Int32(0)) & tile_has_rows:
                # Cross-attention tail: q_len>0 but kv_len==0 -> O=0, LSE=-inf (or sink).
                # A tile past the queries has no row to fill, so it skips this too.
                _zero_fill_attention(
                    v_hdim=V_HDIM,
                    gqa_ratio=GQA_RATIO,
                    num_q_tiles_per_wave=NUM_Q_TILES,
                    return_lse=RET_LSE,
                    has_sink=HAS_SINK,
                    ptr_sink=ptr_sink,
                    ptr_O=ptr_O,
                    ptr_LSE=ptr_LSE,
                    stride_o_seq=stride_o_seq,
                    stride_o_head=stride_o_head,
                    stride_lse_seq=stride_lse_seq,
                    stride_lse_head=stride_lse_head,
                    lse_num_records_bytes=lse_num_records_bytes,
                    q_start=q_start,
                    q_len=q_len,
                    elem_dtype=ELEM_DTYPE,
                )

        return kn_fmha_fwd_prefill_a16w16_m32x8_thd

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def kn_fmha_fwd_prefill_a16w16_m32x8_bshd(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        stride_lse_batch: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
    ):
        """Batched BSHD entry: uniform ``seq_len_q``/``seq_len_k`` scalars replace
        cu_seqlens, so nothing is transient and this path is CUDA-graph safe. Token base
        is batch_idx * seq_len (batch = grid.z)."""
        batch = fx.Int32(gpu.block_id("z"))

        # LSE is [B, nheads_q, seq_q]: base = batch*stride_lse_batch; every valid
        # element offset is < base + stride_lse_batch (< the 0x7FFFFFFF drop).
        lse_base_elems = batch * stride_lse_batch
        lse_num_records_bytes = fx.Int64(lse_base_elems + stride_lse_batch) * 4

        _core_kwargs = {
            "qk_hdim": QK_HDIM,
            "v_hdim": V_HDIM,
            "n_block": N_BLOCK,
            "mask_left": MASK_LEFT,
            "mask_right": MASK_RIGHT,
            "return_lse": RET_LSE,
            "has_sink": HAS_SINK,
            "gqa_ratio": GQA_RATIO,
            "num_q_tiles_per_wave": NUM_Q_TILES,
            "ptr_O": ptr_O,
            "ptr_Q": ptr_Q,
            "ptr_K": ptr_K,
            "ptr_V": ptr_V,
            "ptr_LSE": ptr_LSE,
            "ptr_sink": ptr_sink,
            "softmax_scale": softmax_scale,
            "stride_q_seq": stride_q_seq,
            "stride_k_seq": stride_k_seq,
            "stride_v_seq": stride_v_seq,
            "stride_o_seq": stride_o_seq,
            "stride_q_head": stride_q_head,
            "stride_k_head": stride_k_head,
            "stride_v_head": stride_v_head,
            "stride_o_head": stride_o_head,
            "stride_lse_seq": stride_lse_seq,
            "stride_lse_head": stride_lse_head,
            "lse_base_elems": lse_base_elems,
            "lse_num_records_bytes": lse_num_records_bytes,
            "q_start": batch * seq_len_q,
            "q_len": seq_len_q,
            "kv_start": batch * seq_len_k,
            "kv_len": seq_len_k,
            "window_left": window_left,
            "window_right": window_right,
            "elem_dtype": ELEM_DTYPE,
            "paged": None,
        }
        # Exactly one core reaches the binary: the host decides from the shape (bshd) or
        # from max_seqlen_k (thd) whether every WG sees a single KV tile.
        lds_base = _alloc_lds()
        warp_idx = _warp_id()

        _epi_state_out = _epi_state_zeros(
            num_q_tiles_per_wave=NUM_Q_TILES, v_hdim=V_HDIM
        )
        if ONE_KV_TILE:
            _epi_state_out = _attention_core_one_kv_tile(
                warp_idx=warp_idx, lds_base=lds_base, **_core_kwargs
            )
        else:
            if _is_wmma_bound(QK_HDIM, V_HDIM, N_BLOCK, NUM_Q_TILES):
                # Once per kernel: a second declaration renumbers the ids.
                _nbar_declare(2, NUM_WAVES)
                _bare_barrier()
            # One traced copy of Q's load and the first KV tiles, outside the
            # warp-type branch; the two halves differ only under its own branches.
            _prologue = _attention_prologue(
                warp_idx=warp_idx,
                lds_base=lds_base,
                **{k: _core_kwargs[k] for k in _PROLOGUE_KEYS},
            )
            # Warp specialization: LO (waves 0..N/2-1) vs HI (N/2..N-1).
            if warp_idx // fx.Int32(NUM_WAVES // 2) == fx.Int32(0):
                _epi_state_out = _attention_core_multi_kv_tiles(
                    warp_idx=warp_idx,
                    warp_type=WarpType.LO,
                    lds_base=lds_base,
                    prologue=_prologue,
                    **_core_kwargs,
                )
            else:
                _epi_state_out = _attention_core_multi_kv_tiles(
                    warp_idx=warp_idx,
                    warp_type=WarpType.HI,
                    lds_base=lds_base,
                    prologue=_prologue,
                    **_core_kwargs,
                )
        # One traced copy of the O/LSE tail, outside the warp-type branch.
        _attention_epilogue(
            epi_state=_epi_state_out,
            rendezvous=not ONE_KV_TILE,
            warp_idx=warp_idx,
            **{k: _core_kwargs[k] for k in _EPILOGUE_KEYS},
        )

    return kn_fmha_fwd_prefill_a16w16_m32x8_bshd


# ============================================================================
# Launch wrappers + host entries
# ============================================================================

_launch_fns = (
    {}
)  # {(layout, mask_left, mask_right, return_lse, has_sink, gqa_ratio): fn}


def _pick_one_kv_tile(max_seqlen_k, qk_hdim, v_hdim, dtype_str):
    """True when the launch bounds every WG to a single KV tile."""
    n_block = pick_n_block(qk_hdim, v_hdim, DTYPE_MAP[dtype_str])
    return int(max_seqlen_k) <= n_block


def _ensure_thd_kernel(
    mask_left: bool,
    mask_right: bool,
    one_kv_tile: bool,
    return_lse: bool,
    has_sink: bool,
    gqa_ratio: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "thd",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(dtype_str),
        int(num_q_tiles_per_wave),
        bool(one_kv_tile),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a16w16_m32x8(
        layout="thd",
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=one_kv_tile,
        return_lse=return_lse,
        has_sink=has_sink,
        gqa_ratio=gqa_ratio,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_cu_seqlens_q: fx.Pointer,
        ptr_cu_seqlens_k: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(max_seqlen_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
            ptr_O,
            ptr_Q,
            ptr_K,
            ptr_V,
            ptr_LSE,
            ptr_sink,
            ptr_cu_seqlens_q,
            ptr_cu_seqlens_k,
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
            window_left,
            window_right,
            max_seqlen_q,
            max_seqlen_k,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def _ensure_paged_kernel(
    mask_left: bool,
    mask_right: bool,
    return_lse: bool,
    has_sink: bool,
    gqa_ratio: int,
    page_size: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "paged",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(dtype_str),
        int(num_q_tiles_per_wave),
        int(page_size),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a16w16_m32x8(
        layout="paged",
        page_size=page_size,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=False,
        return_lse=return_lse,
        has_sink=has_sink,
        gqa_ratio=gqa_ratio,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        ptr_cu_seqlens_q: fx.Pointer,
        ptr_kv_indptr: fx.Pointer,
        ptr_kv_page_indices: fx.Pointer,
        ptr_kv_last_page_lens: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        num_page_entries: fx.Int32,
        num_pool_rows: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(max_seqlen_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
            ptr_O,
            ptr_Q,
            ptr_K,
            ptr_V,
            ptr_LSE,
            ptr_sink,
            ptr_cu_seqlens_q,
            ptr_kv_indptr,
            ptr_kv_page_indices,
            ptr_kv_last_page_lens,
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
            window_left,
            window_right,
            num_page_entries,
            num_pool_rows,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def _ensure_bshd_kernel(
    mask_left: bool,
    mask_right: bool,
    one_kv_tile: bool,
    return_lse: bool,
    has_sink: bool,
    gqa_ratio: int,
    qk_hdim: int = DEFAULT_QK_HDIM,
    v_hdim: int = DEFAULT_V_HDIM,
    dtype_str: str = DEFAULT_DTYPE,
    num_q_tiles_per_wave: int = WMMA_ROW_PER_WAVE,
):
    key = (
        "bshd",
        bool(mask_left),
        bool(mask_right),
        bool(return_lse),
        bool(has_sink),
        int(gqa_ratio),
        int(qk_hdim),
        int(v_hdim),
        str(dtype_str),
        int(num_q_tiles_per_wave),
        bool(one_kv_tile),
    )
    if key in _launch_fns:
        return
    kernel = build_fmha_fwd_prefill_a16w16_m32x8(
        layout="bshd",
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        mask_left=mask_left,
        mask_right=mask_right,
        one_kv_tile=one_kv_tile,
        return_lse=return_lse,
        has_sink=has_sink,
        gqa_ratio=gqa_ratio,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )
    block_m = _block_m(num_q_tiles_per_wave)

    @flyc.jit
    def _launch(
        ptr_O: fx.Pointer,
        ptr_Q: fx.Pointer,
        ptr_K: fx.Pointer,
        ptr_V: fx.Pointer,
        ptr_LSE: fx.Pointer,
        ptr_sink: fx.Pointer,
        softmax_scale: fx.Float32,
        stride_q_seq: fx.Int32,
        stride_k_seq: fx.Int32,
        stride_v_seq: fx.Int32,
        stride_o_seq: fx.Int32,
        stride_q_head: fx.Int32,
        stride_k_head: fx.Int32,
        stride_v_head: fx.Int32,
        stride_o_head: fx.Int32,
        stride_lse_seq: fx.Int32,
        stride_lse_head: fx.Int32,
        stride_lse_batch: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_k: fx.Int32,
        num_heads_kv: fx.Int32,
        batch_size: fx.Int32,
        stream: fx.Stream,
    ):
        # 3D grid: x = tiles over (seq, q_head_in_group) per kv-head,
        #          y = kv_head, z = batch. block = 256 (8 waves x wave32).
        grid_x = fx.Index(
            fx.ceildiv(fx.Uint32(seq_len_q * gqa_ratio), fx.Uint32(block_m))
        )
        grid_y = fx.Index(num_heads_kv)
        grid_z = fx.Index(batch_size)

        launcher = kernel(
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
            stride_lse_batch,
            window_left,
            window_right,
            seq_len_q,
            seq_len_k,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )

    _launch.compile_hints["llvm_options"] = {
        "amdgpu-expert-scheduling-mode": ENABLE_SCHED_MODE2,
        # "amdgpu-sched-strategy": "coexec",  # gfx1250 co-exec sched for warp specialization
    }
    _launch.compile_hints["waves_per_eu"] = 2
    _launch_fns[key] = _launch


def flash_attn_a16w16_m32x8_supported(
    mode,
    q,
    k,
    v,
    *,
    dropout_p=0.0,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    sink=None,
    block_table=None,
    return_attn_probs=False,
    kv_indptr=None,
    kv_page_indices=None,
    kv_last_page_lens=None,
) -> bool:
    """Can the m32x8 prefill kernel serve this configuration?

    Metadata only -- no allocation, compile or launch -- so a caller can gate before
    preparing buffers. The ARCH is the caller's business: dispatch on it first and call
    this only on gfx1250. ``mode`` is "varlen", "batch" or "paged": the first two share
    one kernel, while "paged" adds the page-pool screens and reads the kv_* arguments.

    Per-call buffer validation (a caller-provided ``out``) stays with the entry points.
    """
    qk_hdim, v_hdim = q.shape[-1], v.shape[-1]
    num_q, num_kv = q.shape[-2], k.shape[-2]
    if mode == "paged":
        if not _is_paged_layout_supported(
            k, v, kv_indptr, kv_page_indices, kv_last_page_lens
        ):
            return False
    elif block_table is not None:
        return False
    sink_supported = sink is None or (
        torch.is_tensor(sink)
        and sink.dtype == torch.float32
        and sink.device == q.device
    )
    return (
        qk_hdim in SUPPORTED_QK_HDIM
        and v_hdim in SUPPORTED_V_HDIM
        and k.shape[-1] == qk_hdim
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and num_kv > 0
        and num_q % num_kv == 0
        and supports_gqa_ratio(num_q // max(num_kv, 1), v_hdim)
        and dropout_p == 0.0
        and (len(window_size) < 3 or window_size[2] == 0)
        and bias is None
        and alibi_slopes is None
        and sink_supported
        and not return_attn_probs
    )


def flash_attn_varlen_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — varlen THD, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, bf16 or fp16.

    ``window_size`` is ``(left, right)`` sliding-window bounds, ``-1`` meaning infinite
    on that side; ``causal`` forces ``right=0``. Only finiteness is baked into the kernel
    (compile-time ``mask_left``/``mask_right``), so one variant serves any magnitude.
    ``sink`` is an optional ``[nheads_q]`` fp32 per-head logit in the scaled-score domain,
    its presence likewise compile-time. ``lse`` is an optional caller-provided
    ``[nheads_q, total_q]`` fp32 buffer, allocated here when ``return_lse`` and None.
    """
    assert q.dtype in SUPPORTED_TORCH_DTYPES, f"Expected bf16 or fp16, got {q.dtype}"
    assert (
        k.dtype == q.dtype and v.dtype == q.dtype
    ), f"q/k/v dtype must match, got {q.dtype}/{k.dtype}/{v.dtype}"
    dtype_str = "bf16" if q.dtype == torch.bfloat16 else "fp16"
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    total_q_tokens = q.shape[0]
    batch = cu_seqlens_q.shape[0] - 1
    nheads_q = q.shape[1]
    nheads_k = k.shape[1]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (total_q_tokens, nheads_q, v_hdim), dtype=q.dtype, device=q.device
        )
    if return_lse:
        if lse is None:
            # [nheads_q, total_q] is the aiter varlen LSE convention, what CK and the
            # gfx1250 ASM varlen kernel both return. The kernel is stride-driven, so the
            # layout lives entirely in the two strides below.
            lse = torch.empty(
                (nheads_q, total_q_tokens), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(1)
        stride_lse_head = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0

    # Q/K/V/O strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(0)
    stride_k_seq = k.stride(0)
    stride_v_seq = v.stride(0)
    stride_o_seq = out.stride(0)
    stride_q_head = q.stride(1)
    stride_k_head = k.stride(1)
    stride_v_head = v.stride(1)
    stride_o_head = out.stride(1)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, max_seqlen_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    one_kv_tile = _pick_one_kv_tile(max_seqlen_k, qk_hdim, v_hdim, dtype_str)

    _ensure_thd_kernel(
        mask_left,
        mask_right,
        one_kv_tile,
        bool(return_lse),
        has_sink,
        gqa,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "thd",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                gqa,
                qk_hdim,
                v_hdim,
                dtype_str,
                num_q_tiles_per_wave,
                one_kv_tile,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
        cu_seqlens_q,
        cu_seqlens_k,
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
        window_left,
        window_right,
        max_seqlen_q,
        max_seqlen_k,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out


def flash_attn_paged_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    kv_last_page_lens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — PAGED KV, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, bf16 or fp16.

    ``k``/``v`` are the page pool, ``[num_blocks, page_size, nheads_k, hdim]`` (or
    ``[num_blocks, nheads_k, hdim]`` at page size 1). ``qo_indptr`` gives this batch's Q
    token ranges, as it does for THD; the KV side is the AITER page triple. ``page_size``
    is compile-time, so one build serves one page size.

    ``window_size`` is ``(left, right)`` sliding-window bounds, ``-1`` meaning infinite
    on that side; ``causal`` forces ``right=0``. Only finiteness is baked into the kernel
    (compile-time ``mask_left``/``mask_right``), so one variant serves any magnitude.
    ``sink`` is an optional ``[nheads_q]`` fp32 per-head logit in the scaled-score domain,
    its presence likewise compile-time. ``lse`` is an optional caller-provided
    ``[nheads_q, total_q]`` fp32 buffer, allocated here when ``return_lse`` and None.
    """
    assert q.dtype in SUPPORTED_TORCH_DTYPES, f"Expected bf16 or fp16, got {q.dtype}"
    assert (
        k.dtype == q.dtype and v.dtype == q.dtype
    ), f"q/k/v dtype must match, got {q.dtype}/{k.dtype}/{v.dtype}"
    dtype_str = "bf16" if q.dtype == torch.bfloat16 else "fp16"
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    total_q_tokens = q.shape[0]
    batch = qo_indptr.shape[0] - 1
    assert k.dim() == v.dim() and k.dim() in (3, 4), (
        f"paged k/v must be [num_blocks, page_size, nheads_k, hdim] or "
        f"[num_blocks, nheads_k, hdim]; got {tuple(k.shape)}"
    )
    page_size = 1 if k.dim() == 3 else k.shape[1]
    assert (
        page_size & (page_size - 1) == 0
    ), f"page_size must be a power of two, got {page_size}"
    # pages contiguous => row p*page_size + o is token o of page p; stride(-3) is the
    # per-token stride at both ranks.
    assert k.stride(0) == page_size * k.stride(-3) and v.stride(
        0
    ) == page_size * v.stride(
        -3
    ), "paged k/v need contiguous pages (stride(0) == page_size * stride(-3))"
    num_pool_rows = k.shape[0] * page_size
    num_page_entries = kv_page_indices.numel()
    # Token-row view: what the gather addresses, and one variant per page_size
    # (dispatch specializes on rank, so 3-D and 4-D pools would not share one).
    k = k.as_strided(
        (num_pool_rows, k.shape[-2], k.shape[-1]),
        (k.stride(-3), k.stride(-2), k.stride(-1)),
    )
    v = v.as_strided(
        (num_pool_rows, v.shape[-2], v.shape[-1]),
        (v.stride(-3), v.stride(-2), v.stride(-1)),
    )
    nheads_q = q.shape[1]
    nheads_k = k.shape[-2]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (total_q_tokens, nheads_q, v_hdim), dtype=q.dtype, device=q.device
        )
    if return_lse:
        if lse is None:
            # [nheads_q, total_q] is the aiter varlen LSE convention, what CK and the
            # gfx1250 ASM varlen kernel both return. The kernel is stride-driven, so the
            # layout lives entirely in the two strides below.
            lse = torch.empty(
                (nheads_q, total_q_tokens), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(1)
        stride_lse_head = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0

    # Q/K/V/O strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(0)
    stride_k_seq = k.stride(-3)  # per-TOKEN stride in the pool
    stride_v_seq = v.stride(-3)
    stride_o_seq = out.stride(0)
    stride_q_head = q.stride(1)
    stride_k_head = k.stride(-2)
    stride_v_head = v.stride(-2)
    stride_o_head = out.stride(1)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, max_seqlen_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    _ensure_paged_kernel(
        mask_left,
        mask_right,
        bool(return_lse),
        has_sink,
        gqa,
        page_size,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "paged",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                gqa,
                qk_hdim,
                v_hdim,
                dtype_str,
                num_q_tiles_per_wave,
                page_size,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
        qo_indptr,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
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
        window_left,
        window_right,
        max_seqlen_q,
        max_seqlen_k,
        num_page_entries,
        num_pool_rows,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out


def flash_attn_batch_m32x8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    out=None,
    return_lse=False,
    sink=None,
    lse=None,
    num_q_tiles_per_wave=None,
):
    """Host entry — batched BSHD ``[B, S, H, D]``, qk_hdim in {64,128,192,256} / v_hdim in {64,128,256}, bf16 or fp16.

    Uses the dedicated BSHD kernel with a uniform ``seq_len`` scalar (no cu_seqlens), so
    there is nothing transient to bake into a CUDA graph. ``window_size``, ``causal``,
    ``sink`` and ``lse`` behave as in ``flash_attn_varlen_m32x8``; the LSE buffer is
    ``[B, nheads_q, S_q]`` here.
    """
    assert q.dtype in SUPPORTED_TORCH_DTYPES, f"Expected bf16 or fp16, got {q.dtype}"
    assert (
        k.dtype == q.dtype and v.dtype == q.dtype
    ), f"q/k/v dtype must match, got {q.dtype}/{k.dtype}/{v.dtype}"
    dtype_str = "bf16" if q.dtype == torch.bfloat16 else "fp16"
    assert q.dim() == 4, f"Expected 4D BSHD tensor, got rank {q.dim()}"
    qk_hdim = q.shape[-1]
    assert (
        qk_hdim in SUPPORTED_QK_HDIM
    ), f"Expected qk_hdim in {SUPPORTED_QK_HDIM}, got {qk_hdim}"
    v_hdim = v.shape[-1]
    assert (
        v_hdim in SUPPORTED_V_HDIM
    ), f"Expected v_hdim in {SUPPORTED_V_HDIM}, got {v_hdim}"

    batch, seq_len_q, nheads_q, _ = q.shape
    seq_len_k = k.shape[1]
    nheads_k = k.shape[2]
    assert (
        nheads_q % nheads_k == 0
    ), f"nheads_q={nheads_q} must be a multiple of nheads_k={nheads_k}"
    gqa = nheads_q // nheads_k

    has_sink = sink is not None
    if has_sink:
        assert sink.dtype == torch.float32, f"sink must be fp32, got {sink.dtype}"
        assert (
            sink.dim() == 1 and sink.shape[0] == nheads_q
        ), f"sink must be [nheads_q={nheads_q}], got {tuple(sink.shape)}"
    # ptr_sink is only read when has_sink; pass q as a valid placeholder otherwise.
    sink_ptr = sink if has_sink else q

    if softmax_scale is None:
        softmax_scale = 1.0 / (q.shape[-1] ** 0.5)

    # Sliding window: causal forces right=0. Finiteness (>=0) is compile-time
    # (mask_left/mask_right); the magnitudes ride along as runtime Int32 args.
    win_left, win_right = int(window_size[0]), int(window_size[1])
    if causal:
        win_right = 0
    mask_left = win_left >= 0
    mask_right = win_right >= 0
    window_left = max(win_left, 0)
    window_right = max(win_right, 0)

    if out is None:
        out = torch.empty(
            (batch, seq_len_q, nheads_q, v_hdim), dtype=q.dtype, device=q.device
        )
    if return_lse:
        if lse is None:
            lse = torch.empty(
                (batch, nheads_q, seq_len_q), dtype=torch.float32, device=q.device
            )
        lse_ptr = lse
        stride_lse_seq = lse.stride(2)
        stride_lse_head = lse.stride(1)
        stride_lse_batch = lse.stride(0)
    else:
        lse_ptr = q
        stride_lse_seq = 0
        stride_lse_head = 0
        stride_lse_batch = 0

    # Empty tensor — skip the launch (host-known dims, no device sync). No queries means
    # no rows to write; no keys means an empty softmax set, so O=0 and LSE=-inf, or
    # LSE=sink[head] with a sink, exp(sink) being the only surviving term.
    if seq_len_q == 0 or seq_len_k == 0:
        if seq_len_q > 0 and seq_len_k == 0:
            out.zero_()
            if return_lse:
                if sink is not None:
                    lse.copy_(
                        sink.to(device=lse.device, dtype=lse.dtype)
                        .view(1, -1, 1)
                        .expand_as(lse)
                    )
                else:
                    lse.fill_(float("-inf"))
        return (out, lse) if return_lse else out

    # BSHD: seq is dim 1, head dim 2; the per-batch base is derived in-kernel as
    # batch_idx * seq_len. Strides in ELEMENTS (TDM loaders consume them directly).
    stride_q_seq = q.stride(1)
    stride_k_seq = k.stride(1)
    stride_v_seq = v.stride(1)
    stride_o_seq = out.stride(1)
    stride_q_head = q.stride(2)
    stride_k_head = k.stride(2)
    stride_v_head = v.stride(2)
    stride_o_head = out.stride(2)

    if num_q_tiles_per_wave is None:
        num_q_tiles_per_wave = _pick_num_q_tiles(
            nheads_k, batch, seq_len_q, gqa, v_hdim
        )
    num_q_tiles_per_wave = int(num_q_tiles_per_wave)

    one_kv_tile = _pick_one_kv_tile(seq_len_k, qk_hdim, v_hdim, dtype_str)

    _ensure_bshd_kernel(
        mask_left,
        mask_right,
        one_kv_tile,
        bool(return_lse),
        has_sink,
        gqa,
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        dtype_str=dtype_str,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
    )

    _run_compiled(
        _launch_fns[
            (
                "bshd",
                mask_left,
                mask_right,
                bool(return_lse),
                has_sink,
                gqa,
                qk_hdim,
                v_hdim,
                dtype_str,
                num_q_tiles_per_wave,
                one_kv_tile,
            )
        ],
        out,
        q,
        k,
        v,
        lse_ptr,
        sink_ptr,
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
        stride_lse_batch,
        window_left,
        window_right,
        seq_len_q,
        seq_len_k,
        nheads_k,
        batch,
        torch.cuda.current_stream(),
    )

    if return_lse:
        return out, lse
    return out
