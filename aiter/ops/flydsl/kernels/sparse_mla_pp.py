# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 FlyDSL absorbed sparse MLA, one query per token, 8-wave ping-pong.

Same math as the BLOCK_Q=1 kernel of ``sparse_mla_qblock.py``, and the same summation
order, so the output is bitwise identical to it. Host wrapper:
``aiter/ops/flydsl/sparse_mla_pp_kernels.py``. Different mapping:

* WG = 8 waves = 4 tokens. Wave w serves token 4 * block + w // 2 and D-half w & 1,
  for both QK and PV. Waves 0-3 are group g0, waves 4-7 group g1.
* Wave (token, h) gathers D-half h of all 16 rows of a KV tile, row per lane: lane
  (r, g) loads 16 B of row idx[r] at d = 256 h + 32 p + 8 g, p = 0..7. Those
  registers are the QK A operands as loaded.
* The PV operands (V^T) are the same registers transposed. Default
  (``mfma_transpose``): 16 identity MFMAs per tile, C = K_block @ I^T, exact for
  bf16. 3 of the 8 Q fragment pairs are parked in LDS to make room for the V^T
  registers, which then stay live across the V phase. Alternative: write the tile
  into a private 8 KiB LDS region and read it back transposed (8 x 8 KiB = the
  whole 64 KiB).
* Chained schedule, two phases per tile:
    M(t): PV(t-1) from V^T / P^T registers, QK(t) from the gather registers,
          [the V^T(t) transposes], and the partial S(t) written into the PEER
          wave's region. MFMA only, apart from the parked-Q reads.
    V(t): peer partial read, [tile write + V^T reads], gather(t + 1), softmax(t)
          (gather(t + 2) with ``prefetch_depth=2``).
  With ``skew`` g0 runs one phase ahead of g1, so the two groups of each SIMD
  alternate matrix and memory/LDS/VALU work (ping-pong). Without it (``skew=False``)
  the kernel is the lockstep control.

Nothing is shared across groups; the phase barriers only schedule.
"""

from __future__ import annotations

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.kernels_common import LOG2E, pin_i32
from aiter.ops.flydsl.kernels.sparse_mla_qblock import (
    HEAD_DIM,
    NEG_INF,
    NUM_HEADS,
    RESCALE_TAU,
    VEC,
    WAVE,
    _colmajor,
    _elem,
    _exp2,
    _ext,
    _halves,
    _head_max,
    _mfma_ssa,
    _py,
    _rescale_all,
    _rowmajor,
    _to_bf16,
    _zero4,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

NWAVE = 8
TOKENS_PER_WG = 4
N_XCD = 8
N_CU = 304  # default CU count (MI300X / MI325X: 8 XCDs x 38 CUs); the wrapper passes the device's
BLOCK_THREADS = NWAVE * WAVE
BLOCK_K = 16
HALF = HEAD_DIM // 2


def _phase_barrier():
    # Not gpu.barrier(): its fence adds lgkmcnt(0); waits are placed by hand.
    fx.rocdl.sched_barrier(0)
    fx.rocdl.s_barrier()
    fx.rocdl.sched_barrier(0)


def _bp_mfma_schedule(pv_blocks, qk_pairs, halves):
    """interleave_bp: static issue order of M's ds_bpermute and PV / QK MFMAs.

    Returns ("bp", k) (k-th bpermute: pair k // 4, dword k % 4), ("pv", g, h) and
    ("qk", pair, h) entries: one bpermute before each MFMA, plus whatever a QK still needs
    of its own pair. Plain Python (outside the kernel: the AST rewriter would turn its
    while loops into scf.while).
    """
    acts, bi, nbp = [], 0, 4 * qk_pairs
    mm = [("pv",) + b for b in pv_blocks]
    mm += [("qk", pr, h) for pr in range(qk_pairs) for h in range(halves)]
    for it in mm:
        if bi < nbp:
            acts.append(("bp", bi))
            bi += 1
        need = 0 if it[0] == "pv" else 4 * it[1] + 4
        while bi < need:
            acts.append(("bp", bi))
            bi += 1
        acts.append(it)
    while bi < nbp:
        acts.append(("bp", bi))
        bi += 1
    return acts


def _pin_here(v):
    """`v` (Int32) out of an empty side-effecting asm: LLVM can neither sink its producer
    past the asm nor move the asm across other side effects (barriers, sched_barrier)."""
    return fx.Int32(
        _llvm.inline_asm(T.i32, [fx.Int32(v).ir_value()], "", "=v,0", has_side_effects=True)
    )


def _with_q_reads(acts, q_reg, q_lds, first):
    """Insert ("q", j) (read parked Q pair q_reg + j from LDS) after MFMA first + j of
    acts (1-based), one per MFMA, and in any case before the first QK of its pair."""
    out, n_mm, j = [], 0, 0
    for it in acts:
        while j < q_lds and it[0] == "qk" and it[1] >= q_reg + j:
            out.append(("q", j))
            j += 1
        out.append(it)
        if it[0] in ("pv", "qk"):
            n_mm += 1
            if j < q_lds and n_mm >= first + j:
                out.append(("q", j))
                j += 1
    return out + [("q", k) for k in range(j, q_lds)]


@lru_cache(maxsize=8)
def compile_sparse_mla_pp(
    has_sink=False,
    skew=True,
    setprio=True,
    mfma_transpose=True,
    q_lds=6,
    gather_split=4,
    slp=False,
    coalesce=True,
    interleave_bp=True,
    prefetch_depth=1,
    q_read_at=2,
    xcd_remap=True,
    gather_in_m=2,
    imm_gather=True,
    pin_vt=False,
    live_mask=True,
    p_fma=False,
    pack_ahead=0,
    pack_in_v=True,
    tail_split=True,
    n_cu=N_CU,
):
    """Launcher of the ping-pong kernel; grid = ceil(T / TOKENS_PER_WG) workgroups.

    ``interleave_bp`` (default; coalesce + mfma_transpose): M issues its parked-Q reads,
    then one sched_barrier-pinned stream that alternates the 32 ds_bpermute of K with the
    16 PV + 16 QK MFMAs (bpermute -> MFMA -> bpermute -> ...; a QK waits only for its own
    pair's 4 bpermutes), then the transposes; off, all bpermutes go out before the MFMAs.

    ``skew=False`` is the lockstep 8-wave control (same schedule, no phase offset).
    ``mfma_transpose`` builds the PV operands with identity MFMAs in the M phase
    instead of an LDS tile write + transposed read in the V phase. Paged T=16384:
    0.96x the LDS path (8.03 vs 9.12 M cycles, at 1.29 vs 1.40 GHz). ``q_lds`` Q pairs
    are parked in LDS. With ``pack_in_v`` V^T crosses V packed (32 VGPR, not 64 fp32), so 3
    suffice (206 VGPR); paged T=16384, MI300X: q_lds 6 / 4 / 3 / 2 = 0.994 / 0.983 / 0.976 /
    1.10x of the pre-pack_in_v default (2 still has no spills). The old default is
    ``imm_gather=False, pack_in_v=False, q_lds=6``.
    """
    HAS_SINK = bool(has_sink)
    SKEW = bool(skew)
    SETPRIO = bool(setprio)
    MFMA_T = bool(mfma_transpose)
    T_BATCH = 2  # MFMA_T: QK pairs transposed per batch (2 MFMAs each)
    # the last Q_LDS of the 8 Q pairs live in LDS, read back at the start of every M phase:
    # frees 4 VGPR per pair (MFMA_T keeps V^T live across the V phase and needs them)
    Q_LDS = int(q_lds)
    # The 8 gather loads of a V phase in G_SPLIT chunks spread through the softmax.
    # One burst per wave makes the 4 waves of a group queue for the CU's one vector
    # memory pipe while their VALU waits behind the stalled load.
    G_SPLIT = int(gather_split)
    # LLVM SLP vectorization pairs fp32 ops into v_pk_*_f32; a packed op waits for BOTH
    # halves' producers (as in the HSTU kernels, where turning it off was a win)
    SLP = bool(slp)
    # Gather in a coalescable lane order (the 4 lanes that read one row's 64 B are adjacent),
    # then ds_bpermute the tile into the MFMA layout. In the MFMA order the 4 lanes of a row
    # are 16 apart, so the address unit cannot merge them: ~58 L1 tag lookups per load
    # instead of ~16, and tag-RAM conflicts stall the L1 (TA busy 95%).
    COALESCE = bool(coalesce)
    INTER_BP = COALESCE and MFMA_T and bool(interleave_bp)
    # interleave_bp: the parked-Q reads go one per MFMA, from MFMA Q_READ_AT of the M stream
    # on (-1: all before it). Up front, M slot 0's 4 x 6 reads (right after the barrier)
    # beat the other group's single partial-S read at the start of V to the LDS: ~250 cy.
    Q_READ_AT = int(q_read_at) if INTER_BP else -1
    # Tiles between a gather and its M phase: 1 (default) = gather(t + 1) in V(t) into the
    # buffer M(t) just drained; 2 = gather(t + 2) in V(t), one register buffer per slot
    # (+32 VGPR). The L1's outstanding misses are full at either depth (the extra requests
    # only queue), yet depth 1 is 0.98x on paged T=16384. Index loads run PD + 2 tiles ahead.
    PD = int(prefetch_depth)
    # tokens -> XCD-contiguous: concurrent WGs on one XCD (one L2) take adjacent tokens
    XCD_REMAP = bool(xcd_remap)
    TAIL_SPLIT = bool(tail_split)
    # one 8-wave WG per CU: the tail split acts on the grid's last partial round of n_cu WGs
    N_CU_B = int(n_cu)
    # gather_in_m: pairs 0 .. GM-1 of the next tile's gather are issued in M, each right after
    # the ds_bpermute that drains its register (one load per few MFMAs, from both groups);
    # the rest stay spread through V's softmax
    GM = int(gather_in_m) if INTER_BP else 0
    # imm_gather (Yash's kernel): one pinned VGPR base per gathered row, the 64-B pair offset
    # in the buffer_load immediate field; drops the per-load v_lshlrev/v_or/v_lshlrev
    IMM_G = bool(imm_gather)
    # pin_vt (MFMA_T): the V^T bf16 packs (2 v_perm per PV block) stay in M right after
    # their transposes. Unpinned, LLVM sinks them into the next M, in front of each PV MFMA
    # (VALU write -> MFMA read: an s_nop 1 per PV MFMA) and carries the fp32 transposes
    # (64 VGPR) across V instead of the packed operands (32).
    # pack_ahead = L > 0 (interleave_bp, Yash's schedule): V^T is carried as the fp32
    # transposes and M packs PV block n + L right after PV MFMA n (pinned there), so no pack
    # sits next to the MFMA that reads it. Overrides pin_vt.
    PACK_AHEAD = int(pack_ahead) if INTER_BP else 0
    # pack_in_v (MFMA_T): the V^T packs (32 v_perm per tile) run pinned in V, which has
    # slack, instead of in M in front of each PV MFMA (with an s_nop 1 each). M is the
    # critical phase: one PV MFMA per ~44 cy, issue-bound on its per-MFMA overhead.
    PACK_V = bool(pack_in_v) and MFMA_T and not PACK_AHEAD
    PIN_VT = bool(pin_vt) and MFMA_T and not PACK_AHEAD and not PACK_V
    # live_mask: select dead tokens' scores / probabilities to -inf / 0 (8 v_cndmask per
    # tile). Their output is never stored and q_row clamps their reads, so it is optional.
    LIVE_MASK = bool(live_mask)
    # p_fma: p = exp2(s * c - m * c) with m * c hoisted (one FMA per score) instead of
    # exp2((s - m) * c) (sub + mul); also Yash's FP32-range-safe order
    P_FMA = bool(p_fma)
    if PD not in (1, 2):
        raise ValueError(f"prefetch_depth must be 1 or 2, got {PD}")
    IDX_AHEAD = PD + 2
    # the last trip (tiles n - 2, n - 1): V(n - 2 + s) gathers n - 2 + s + PD iff that exists
    LAST_PREFETCH = tuple(s + PD < 2 for s in range(2))
    if G_SPLIT not in (1, 2, 4):
        raise ValueError(f"gather_split must be 1, 2 or 4, got {G_SPLIT}")
    if not 0 <= GM <= 8:
        raise ValueError(f"gather_in_m must be in [0, 8], got {GM}")
    # only non-default values are named, so the default build is plain "sparse_mla_pp"
    # (the WaveScope profile's kernelRegex ^sparse_mla_pp$)
    module_name = (
        "sparse_mla_pp"
        + ("_sink" if HAS_SINK else "")
        + ("" if SKEW else "_noskew")
        + ("" if SETPRIO else "_noprio")
        + ("" if MFMA_T else "_nomt")
        + (f"_ql{Q_LDS}" if Q_LDS != 3 else "")
        + (f"_gs{G_SPLIT}" if G_SPLIT != 4 else "")
        + ("_slp" if SLP else "")
        + ("" if COALESCE else "_nocoal")
        + ("" if INTER_BP or not (COALESCE and MFMA_T) else "_nointer")
        + (
            ""
            if not INTER_BP or Q_READ_AT == 2
            else ("_qfront" if Q_READ_AT < 0 else f"_qra{Q_READ_AT}")
        )
        + (f"_pd{PD}" if PD != 1 else "")
        + ("" if XCD_REMAP else "_noxcd")
        + (f"_gm{GM}" if INTER_BP and GM != 4 else "")
        + ("" if IMM_G else "_noimm")
        + ("_pinvt" if PIN_VT else "")
        + (f"_pa{PACK_AHEAD}" if PACK_AHEAD else "")
        + ("" if PACK_V or not MFMA_T or PACK_AHEAD else "_nopackv")
        + ("" if LIVE_MASK else "_nolive")
        + ("_pfma" if P_FMA else "")
        + ("" if TAIL_SPLIT else "_notail")
        + ("" if N_CU_B == N_CU else f"_cu{N_CU_B}")
    )
    BIG = 1 << 24
    CHUNKS = HEAD_DIM // VEC
    # elements of one wave's private LDS region: the KV tile, or only the partial S
    REGION = WAVE * VEC if MFMA_T else BLOCK_K * HALF

    def _lds_load(view, n):
        r = fx.make_rmem_tensor(fx.make_layout(n, 1), fx.BFloat16)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy(16 * n), fx.BFloat16), view, r)
        return r.load()

    def _lds_store(vec, view, n):
        r = fx.make_rmem_tensor(fx.make_layout(n, 1), fx.BFloat16)
        r.store(vec)
        fx.copy(fx.make_copy_atom(fx.UniversalCopy(16 * n), fx.BFloat16), r, view)

    def _swz(layout):
        # the 16-B chunk (offset bits 3..5) XORed with row & 7 (row pitch 256: bits 8..10)
        return fx.make_composed_layout(fx.static(fx.SwizzleType.get(3, 3, 5)), layout)

    @flyc.kernel(name=module_name, known_block_size=[BLOCK_THREADS, 1, 1])
    def sparse_mla_pp_kernel(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        n_unique: fx.Int32,
        scale: fx.Float32,
        sink_ptr: fx.Pointer,
    ):
        # ---- static tilings (one D-half per wave)
        n_d_tiles = _ext(fx.zipped_divide(fx.make_layout(HALF, 1), (16,)), 1)
        qk_tiles = fx.zipped_divide(fx.make_layout(n_d_tiles, 1), (2,))
        pv_tiles = fx.zipped_divide(fx.make_layout(n_d_tiles, 1), (4,))
        QK_PAIRS = _ext(qk_tiles, 1)
        PV_GROUPS = _ext(pv_tiles, 1)
        HALVES = _ext(qk_tiles, 0)
        H4 = _ext(pv_tiles, 0)
        halves = fx.zipped_divide(fx.make_layout(VEC, 1), (H4,))
        acc_l = _colmajor(H4, PV_GROUPS)
        N_ACC = _py(fx.size(acc_l))

        tid = fx.Int32(gpu.thread_id("x"))
        tc = fx.idx2crd(tid, _colmajor(WAVE, NWAVE))
        lane = fx.get_(tc, 0).unpack()
        warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.get_(tc, 1).unpack()))
        # wave -> (D-half, token slot)
        wc = fx.idx2crd(warp, _colmajor(2, TOKENS_PER_WG))
        half = fx.get_(wc, 0).unpack()
        slot = fx.get_(wc, 1).unpack()
        lanes = _colmajor(16, 4)
        lc = fx.idx2crd(lane, lanes)
        lane_row = fx.get_(lc, 0).unpack()
        lane_g = fx.get_(lc, 1).unpack()
        head_xor = [_py(fx.crd2idx((0, b), lanes)) for b in (1, 2)]
        # the lane's gather row and 16-B chunk: MFMA order (row = lane % 16, chunk = lane // 16)
        # or, COALESCE, load order (row = lane // 4, chunk = lane % 4)
        if const_expr(COALESCE):
            lc_ld = fx.idx2crd(lane, _colmajor(4, 16))
            ld_chunk = fx.get_(lc_ld, 0).unpack()
            ld_row = fx.get_(lc_ld, 1).unpack()
            # MFMA lane (r, g) takes load lane 4 r + g; ds_bpermute addresses are bytes
            perm_addr = fx.get_scalar(
                fx.crd2idx((lane_g, lane_row), _colmajor(4, 16))
            ) * fx.Int32(4)
        else:
            ld_row, ld_chunk = lane_row, lane_g
        block = fx.Int32(gpu.block_id("x"))
        # ---- tail split: the last (partial) grid round's tiles become 2 WGs each, every WG
        # 2 tokens with each token's KV range halved over 2 slots (slot // 2), merged in LDS
        nt_all = fx.get_(
            fx.idx2crd(
                fx.Int32(n_tok) + fx.Int32(TOKENS_PER_WG - 1),
                _colmajor(TOKENS_PER_WG, BIG),
            ),
            1,
        ).unpack()
        rc = fx.idx2crd(nt_all, _colmajor(N_CU_B, BIG))
        n_full = fx.get_(rc, 1).unpack() * fx.Int32(N_CU_B)
        n_tail = fx.get_(rc, 0).unpack()
        nkc = fx.idx2crd(fx.Int32(n_unique) + fx.Int32(BLOCK_K - 1), _colmajor(BLOCK_K, BIG))
        n_kt_e = fx.get_(nkc, 1).unpack()
        k4 = fx.idx2crd(n_kt_e, _colmajor(4, BIG))
        can_split = (
            (n_full > fx.Int32(0))
            & (n_tail * fx.Int32(2) <= fx.Int32(N_CU_B))
            & (fx.get_(k4, 0).unpack() == fx.Int32(0))
            & (n_kt_e >= fx.Int32(8))
        )
        if const_expr(TAIL_SPLIT):
            is_split = can_split & (block >= n_full)
        else:
            is_split = block < fx.Int32(0)
        kpart = fx.get_(fx.idx2crd(slot, _colmajor(2, 2)), 1).unpack()
        tk = fx.get_(fx.idx2crd(slot, _colmajor(2, 2)), 0).unpack()
        if const_expr(TAIL_SPLIT):
            n_tiles_x = is_split.select(
                n_tail * fx.Int32(2), can_split.select(n_full, nt_all)
            )
        else:
            n_tiles_x = nt_all
        blk_x = is_split.select(block - n_full, block)
        block = blk_x
        if const_expr(XCD_REMAP):
            # workgroups go round-robin over the XCDs (XCD = block % N_XCD): give XCD x the
            # contiguous tiles [x q + min(x, r), +q + (x < r)), q, r = divmod(n_tiles, N_XCD)
            # full WGs: the n_full whole-round tiles (or all tiles); split WGs: 2 n_tail
            n_tiles = n_tiles_x
            nc = fx.idx2crd(n_tiles, _colmajor(N_XCD, BIG))
            xcd_r, xcd_q = fx.get_(nc, 0).unpack(), fx.get_(nc, 1).unpack()
            bc = fx.idx2crd(block, _colmajor(N_XCD, BIG))
            xcd, xcd_i = fx.get_(bc, 0).unpack(), fx.get_(bc, 1).unpack()
            block = xcd * xcd_q + (xcd < xcd_r).select(xcd, xcd_r) + xcd_i
        t_idx_f = fx.get_scalar(fx.crd2idx((slot, block), _colmajor(TOKENS_PER_WG, BIG)))
        t_idx_s = n_full * fx.Int32(TOKENS_PER_WG) + block * fx.Int32(2) + tk
        t_idx = is_split.select(t_idx_s, t_idx_f)
        n_loop = is_split.select(fx.get_(fx.idx2crd(n_kt_e, _colmajor(2, BIG)), 1).unpack(), n_kt_e)
        k_base = (is_split & (kpart == fx.Int32(1))).select(fx.Int32(1), fx.Int32(0))
        k_mul = is_split.select(fx.Int32(2), fx.Int32(1))
        is_sec = is_split & (kpart == fx.Int32(1))
        n_tok_i = fx.Int32(n_tok)
        live = t_idx < n_tok_i
        q_row = live.select(t_idx, fx.Int32(0))
        is_g0 = warp < fx.Int32(NWAVE // 2)

        # ---- global views (elements)
        q_g = fx.make_view(
            fx.rocdl.make_buffer_ptr(q_ptr),
            _rowmajor(BIG, NUM_HEADS, 2, QK_PAIRS, 4, VEC),
        )
        out_g = fx.make_view(
            fx.rocdl.make_buffer_ptr(out_ptr),
            _rowmajor(BIG, NUM_HEADS, 2, PV_GROUPS, 4, 4, H4),
        )
        # MFMA_T: PV block (pair p, half hf) row i is d = 32 p + 8 (i // 4) + 4 hf + i % 4,
        # so a lane's two blocks of pair p hold 8 adjacent d: out[t, head, half, p, k-group, 8]
        out_t = fx.make_view(
            fx.rocdl.make_buffer_ptr(out_ptr),
            _rowmajor(BIG, NUM_HEADS, 2, QK_PAIRS, 4, VEC),
        )
        n_u = fx.Int32(n_unique)
        idx_tiles = fx.zipped_divide(_rowmajor(BIG, n_u), (1, BLOCK_K))
        n_kt = fx.get_scalar(fx.size(fx.get_(fx.get_shape(idx_tiles), [1, 1])))
        idx_lane = fx.make_view(
            fx.rocdl.make_buffer_ptr(idx_ptr), _rowmajor(BLOCK_K, 1)
        )[ld_row, None]
        idx_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        kv_g = fx.make_view(
            fx.rocdl.make_buffer_ptr(kv_ptr), _rowmajor(BIG, CHUNKS, VEC)
        )
        # lane (r, g), pair p: 16-B chunk (half, p, g) of row idx[r]
        g_chunks = _rowmajor(2, QK_PAIRS, 4)
        if const_expr(IMM_G):
            # byte offsets fit uint32: the pool is below 2^31 bf16 elements
            kv_rsrc = fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(kv_ptr))
            lane_bytes = fx.get_scalar(fx.crd2idx((half, 0, ld_chunk), g_chunks)) * fx.Int32(VEC * 2)
            frag_ty = fx.Vector.make_type(4, fx.Int32)

        def _row_loader(idx_v):
            """pr -> the lane's 16 B of pair pr of row idx_v (one base per row with IMM_G)."""
            if const_expr(IMM_G):
                # opaque, so LLVM cannot fold a pair offset back into this VGPR
                base = pin_i32(idx_v * fx.Int32(HEAD_DIM * 2) + lane_bytes)

                def load(pr):
                    off = _py(fx.crd2idx((0, pr, 0), g_chunks)) * VEC * 2
                    raw = fx.rocdl.raw_ptr_buffer_load(
                        frag_ty, kv_rsrc, (base + fx.Int32(off)).ir_value(),
                        fx.Int32(0).ir_value(), aux=0,
                    )  # fmt: skip
                    return fx.Vector(raw).bitcast(fx.BFloat16)

                return load
            return lambda pr: kv_g[idx_v, _chunk(pr), None].load()

        # ---- LDS: 8 private regions [16 rows][256 d], swizzled
        @fx.struct
        class SharedStorage:
            kv: fx.Array[fx.BFloat16, NWAVE * REGION, 16]
            q: fx.Array[fx.BFloat16, max(1, NWAVE * Q_LDS * WAVE * VEC), 16]

        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        regions = _colmajor(REGION, NWAVE)
        own_base = fx.get_scalar(fx.crd2idx((0, warp), regions))
        peer_base = fx.get_scalar(fx.crd2idx((0, warp ^ fx.Int32(1)), regions))
        own_ptr = fx.add_offset(storage.kv.ptr, own_base)
        peer_ptr = fx.add_offset(storage.kv.ptr, peer_base)
        tile_l = fx.make_layout((BLOCK_K, HALF // VEC, VEC), (HALF, VEC, 1))
        own_tile = own_ptr.view(_swz(tile_l))
        rows = fx.make_layout(BLOCK_K, HALF)
        vt_tok = fx.flat_divide(rows, (4,))
        vt_rows = _swz(
            fx.make_layout((fx.get_shape(vt_tok), 16, 4), (fx.get_stride(vt_tok), 4, 1))
        )
        # partial S [(lane % 32, lane // 32), 8] over rows 0-1 of a region
        part_l = fx.make_ordered_layout(((32, 2), VEC), ((1, 2), 0))
        part_peer = peer_ptr.view(part_l)
        part_own = own_ptr.view(part_l)

        qk_scale = fx.Float32(scale) * fx.Float32(LOG2E)
        neg_inf = fx.Float32(arith.constant(NEG_INF, type=T.f32))
        zero_f = fx.Float32(arith.constant(0.0, type=T.f32))
        one_f = fx.Float32(arith.constant(1.0, type=T.f32))
        mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))

        # identity B operand: lane (r, g) holds I[r][4 g + e], e = 0..3
        eye = fx.Vector.from_elements(
            [
                (lane_row == lane_g * fx.Int32(4) + fx.Int32(e)).select(one_f, zero_f)
                for e in range_constexpr(4)
            ],
            fx.Float32,
        ).to(fx.BFloat16)
        # PV block of the MFMA_T path: (half within the 8 loaded bf16, pair) -> acc index
        blk_l = _colmajor(HALVES, QK_PAIRS)

        # Q pairs [wave, pair, lane, 8] parked in LDS (each wave reads back only its own)
        q_park = storage.q.view(_rowmajor(NWAVE, max(1, Q_LDS), WAVE, VEC))
        Q_REG = QK_PAIRS - Q_LDS
        q_frags = []
        for pr in range_constexpr(QK_PAIRS):
            raw = q_g[q_row, lane_row, half, pr, lane_g, None].load()
            if const_expr(pr < Q_REG):
                q_frags.append(_halves(raw, halves))
            else:
                q_park[warp, pr - Q_REG, lane, None].store(fx.Vector(raw))

        def _load_idx(kt):
            kt = (kt < n_loop).select(kt, fx.Int32(0)) * k_mul + k_base
            off = fx.get_scalar(fx.crd2idx(((0, 0), (q_row, kt)), idx_tiles))
            atom = fx.atom_set_value(idx_atom, "soffset", off)
            r = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
            fx.copy(atom, idx_lane, r)
            return fx.Int32(fx.Vector(r.load())[0])

        def _chunk(pr):
            return fx.get_scalar(fx.crd2idx((half, pr, ld_chunk), g_chunks))

        def _to_mfma(frags):
            # load order -> MFMA order, one ds_bpermute per dword (in place: the value is
            # read at issue)
            out = []
            for v in frags:
                d = fx.Vector(v).bitcast(fx.Int32)
                moved = [
                    fx.Int32(fx.rocdl.ds_bpermute(T.i32, perm_addr, fx.Int32(d[i])))
                    for i in range_constexpr(4)
                ]
                out.append(
                    fx.Vector.from_elements(moved, fx.Int32).bitcast(fx.BFloat16)
                )
            return out

        def _gather(idx_v):
            load = _row_loader(idx_v)
            return [load(pr) for pr in range_constexpr(QK_PAIRS)]

        def _store_tile(frags):
            lane_chunks = _rowmajor(QK_PAIRS, 4)
            for pr in range_constexpr(QK_PAIRS):
                c = fx.get_scalar(fx.crd2idx((pr, lane_g), lane_chunks))
                _lds_store(fx.Vector(frags[pr]), own_tile[lane_row, c, None], VEC)

        def _read_vt():
            # V^T A operands of tiles (h, g): row r is d = 64 g + 4 r + h
            ops = []
            for g in range_constexpr(PV_GROUPS):
                vt_op = fx.add_offset(own_ptr, g * 64).view(vt_rows)
                rows_g = [
                    fx.Vector(_lds_load(vt_op[(e, lane_g), lane_row, None], 4))
                    for e in range_constexpr(4)
                ]
                ops += [
                    fx.Vector.from_elements(
                        [rows_g[e][h] for e in range_constexpr(4)], fx.BFloat16
                    )
                    for h in range_constexpr(H4)
                ]
            return ops

        def _pack_vt(c):
            # fp32 transpose -> PV A operand: the high bf16 of each fp32, pinned in place
            hi = fx.Vector(c).bitcast(fx.BFloat16)
            w = fx.Vector.from_elements(
                [hi[2 * i + 1] for i in range_constexpr(4)], fx.BFloat16
            ).bitcast(fx.Int32)
            return fx.Vector.from_elements(
                [_pin_here(w[j]) for j in range_constexpr(2)], fx.Int32
            ).bitcast(fx.BFloat16)

        def _pv(acc, vt, p_b):
            acc = list(acc)
            for g in range_constexpr(PV_GROUPS):
                for h in range_constexpr(H4):
                    t = _py(fx.crd2idx((h, g), acc_l))
                    a = _pack_vt(vt[t]) if const_expr(PACK_AHEAD) else vt[t]
                    acc[t] = _mfma_ssa(mma, a, p_b, acc[t])
            return acc

        def _qk(frags, q_all):
            s_accs = [_zero4() for _ in range_constexpr(HALVES)]
            for pr in range_constexpr(QK_PAIRS):
                k = _halves(frags[pr], halves)
                for h in range_constexpr(HALVES):
                    s_accs[h] = _mfma_ssa(mma, k[h], q_all[pr][h], s_accs[h])
            s_acc = s_accs[0]
            for a in s_accs[1:]:
                s_acc = fx.Vector.from_elements(
                    [_elem(s_acc, i) + _elem(a, i) for i in range_constexpr(4)],
                    fx.Float32,
                )
            return s_acc

        def _transpose(frags):
            # C = K_block @ I^T: lane (r, g) gets K[token 4 g + c][d(r)] for c = 0..3, the
            # PV A layout. x * 1.0 in fp32 is exact, so the bf16 repack is too.
            # Batches of T_BATCH pairs, each packed before the next is issued: left to the
            # scheduler, all 16 fp32 results (64 VGPR) are live at once and the kernel spills.
            ops = [None] * N_ACC
            for b0 in range_constexpr(0, QK_PAIRS, T_BATCH):
                cs = []
                for pr in range_constexpr(b0, b0 + T_BATCH):
                    k = _halves(frags[pr], halves)
                    for hf in range_constexpr(HALVES):
                        cs.append((pr, hf, _mfma_ssa(mma, k[hf], eye, _zero4())))
                for pr, hf, c in cs:
                    if const_expr(PACK_AHEAD or PACK_V):
                        ops[_py(fx.crd2idx((hf, pr), blk_l))] = c  # packed later
                        continue
                    # the high bf16 of each fp32 is the transposed value
                    hi = fx.Vector(c).bitcast(fx.BFloat16)
                    op = fx.Vector.from_elements(
                        [hi[2 * i + 1] for i in range_constexpr(4)], fx.BFloat16
                    )
                    if const_expr(PIN_VT):
                        w = op.bitcast(fx.Int32)
                        op = fx.Vector.from_elements(
                            [_pin_here(w[j]) for j in range_constexpr(2)], fx.Int32
                        ).bitcast(fx.BFloat16)
                    ops[_py(fx.crd2idx((hf, pr), blk_l))] = op
                fx.rocdl.sched_barrier(0)
            return ops

        def _m_phase_bp(acc, vt, p_b, frags, idx_next, prefetch):
            # interleave_bp: bpermute / MFMA alternating (the parked-Q reads spread through
            # it from MFMA Q_READ_AT on, or all up front), then transposes
            q_all = q_frags + [None] * Q_LDS
            if const_expr(Q_READ_AT < 0):
                for j in range_constexpr(Q_LDS):
                    q_all[Q_REG + j] = _halves(q_park[warp, j, lane, None].load(), halves)
            fx.rocdl.sched_barrier(0)
            if const_expr(SETPRIO):
                fx.rocdl.s_setprio(1)
            dw = [fx.Vector(v).bitcast(fx.Int32) for v in frags]
            moved = [[None] * 4 for _ in range_constexpr(QK_PAIRS)]
            acc = list(acc)
            s_accs = [_zero4() for _ in range_constexpr(HALVES)]
            kops = [None] * QK_PAIRS
            m_new = {}
            load_next = None
            sched = _bp_mfma_schedule(
                [(g, h) for g in range(PV_GROUPS) for h in range(H4)], QK_PAIRS, HALVES
            )
            if const_expr(Q_READ_AT >= 0):
                sched = _with_q_reads(sched, Q_REG, Q_LDS, Q_READ_AT)
            pv_ts = [_py(fx.crd2idx((a[2], a[1]), acc_l)) for a in sched if a[0] == "pv"]
            packed = {}
            pv_n = 0
            for n in range_constexpr(len(sched)):
                act = sched[n]
                if const_expr(act[0] == "q"):
                    j = act[1]
                    q_all[Q_REG + j] = _halves(q_park[warp, j, lane, None].load(), halves)
                elif const_expr(act[0] == "bp"):
                    pr, i = act[1] // 4, act[1] % 4
                    moved[pr][i] = fx.Int32(
                        fx.rocdl.ds_bpermute(T.i32, perm_addr, fx.Int32(dw[pr][i]))
                    )
                    if const_expr(prefetch and i == 3 and pr < GM):
                        # the pair's register is drained (read at issue): refill it now
                        if const_expr(load_next is None):
                            load_next = _row_loader(idx_next)
                        m_new[pr] = load_next(pr)
                elif const_expr(act[0] == "pv"):
                    t = _py(fx.crd2idx((act[2], act[1]), acc_l))
                    if const_expr(PACK_AHEAD):
                        if const_expr(pv_n == 0):
                            for u in pv_ts[:PACK_AHEAD]:
                                packed[u] = _pack_vt(vt[u])
                        acc[t] = _mfma_ssa(mma, packed.pop(t), p_b, acc[t])
                        if const_expr(pv_n + PACK_AHEAD < len(pv_ts)):
                            u = pv_ts[pv_n + PACK_AHEAD]
                            packed[u] = _pack_vt(vt[u])
                    else:
                        acc[t] = _mfma_ssa(mma, vt[t], p_b, acc[t])
                    pv_n += 1
                else:
                    pr, h = act[1], act[2]
                    if const_expr(kops[pr] is None):
                        kops[pr] = _halves(
                            fx.Vector.from_elements(moved[pr], fx.Int32).bitcast(
                                fx.BFloat16
                            ),
                            halves,
                        )
                    s_accs[h] = _mfma_ssa(mma, kops[pr][h], q_all[pr][h], s_accs[h])
                fx.rocdl.sched_barrier(0)
            s_acc = s_accs[0]
            for a in s_accs[1:]:
                s_acc = fx.Vector.from_elements(
                    [_elem(s_acc, i) + _elem(a, i) for i in range_constexpr(4)],
                    fx.Float32,
                )
            frags = [
                fx.Vector.from_elements(moved[pr], fx.Int32).bitcast(fx.BFloat16)
                for pr in range_constexpr(QK_PAIRS)
            ]
            vt = _transpose(frags)
            if const_expr(SETPRIO):
                fx.rocdl.s_setprio(0)
            part_peer[lane, None].store(fx.Vector(s_acc).bitcast(fx.BFloat16))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _phase_barrier()
            return acc, s_acc, vt, m_new

        def _m_phase(acc, vt, p_b, frags, idx_next, prefetch):
            if const_expr(INTER_BP):
                return _m_phase_bp(acc, vt, p_b, frags, idx_next, prefetch)
            if const_expr(COALESCE):
                # issued before the PV burst, which covers their latency
                frags = _to_mfma(frags)
            # parked Q pairs: read first, so the PV burst covers the LDS latency
            q_all = q_frags + [
                _halves(q_park[warp, j, lane, None].load(), halves)
                for j in range_constexpr(Q_LDS)
            ]
            if const_expr(SETPRIO):
                fx.rocdl.s_setprio(1)
            acc = _pv(acc, vt, p_b)
            if const_expr(MFMA_T):
                # PV retires the old V^T operands before the transposes build new ones;
                # interleaved, both sets (2 x 32 VGPR) are live and the kernel spills
                fx.rocdl.sched_barrier(0)
            s_acc = _qk(frags, q_all)
            if const_expr(MFMA_T):
                vt = _transpose(frags)
            if const_expr(SETPRIO):
                fx.rocdl.s_setprio(0)
            part_peer[lane, None].store(fx.Vector(s_acc).bitcast(fx.BFloat16))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _phase_barrier()
            return acc, s_acc, vt, {}

        def _at(hooks, point):
            # a gather chunk pinned at this point of the softmax (G_SPLIT > 1)
            if const_expr(point in hooks):
                fx.rocdl.sched_barrier(0)
                hooks[point]()
                fx.rocdl.sched_barrier(0)

        def _softmax(s_acc, m_i, l_i, acc, hooks):
            if const_expr(LIVE_MASK):
                scores = [live.select(_elem(s_acc, i), neg_inf) for i in range_constexpr(4)]
            else:
                scores = [_elem(s_acc, i) for i in range_constexpr(4)]
            m_w = scores[0]
            for i in range_constexpr(1, 4):
                m_w = (m_w > scores[i]).select(m_w, scores[i])
            _at(hooks, 1)
            moved = fx.Int64(
                fx.rocdl.ballot(
                    fx.Int64.ir_type, (m_w - m_i) * qk_scale > fx.Float32(RESCALE_TAU)
                )
            )
            m_n = m_i
            alpha = one_f
            if moved != fx.Int64(0):
                m_h = _head_max(m_w, head_xor)
                m_n = (m_h > m_i).select(m_h, m_i)
                alpha = (m_n == neg_inf).select(zero_f, _exp2((m_i - m_n) * qk_scale))
                acc = _rescale_all(acc, alpha)
            _at(hooks, 2)
            empty = m_n == neg_inf
            p_t = []
            neg_mc = -(m_n * qk_scale)
            for i in range_constexpr(4):
                if const_expr(P_FMA):
                    e = _exp2(fx.fma(scores[i], qk_scale, neg_mc))
                else:
                    e = _exp2((scores[i] - m_n) * qk_scale)
                p = empty.select(zero_f, e)
                p_t.append(live.select(p, zero_f) if const_expr(LIVE_MASK) else p)
            l_i = l_i * alpha + ((p_t[0] + p_t[1]) + (p_t[2] + p_t[3]))
            _at(hooks, 3)
            p_b = fx.Vector.from_elements([_to_bf16(p) for p in p_t], fx.BFloat16)
            return m_n, l_i, acc, p_b

        def _v_phase(t, s_acc, m_i, l_i, acc, vt, frags, idx_s, prefetch, m_new):
            peer = fx.Vector(part_own[lane, None].load()).bitcast(fx.Float32)
            if const_expr(not MFMA_T):
                _store_tile(frags)
            # prefetch is static: a runtime skip would merge a gather-free path into the
            # loop's waitcnt state and drain the next tile's gather one phase early.
            new_frags = frags
            hooks = {}
            # pairs GM .. 7 of the next tile (M issued the rest): spread evenly over
            # G_SPLIT softmax points; the index load (tile t + IDX_AHEAD) stays last so the
            # M-phase vmcnt counts keep their meaning
            n_rem = QK_PAIRS - GM
            got = dict(m_new)
            if const_expr(prefetch and G_SPLIT == 1):
                load = _row_loader(idx_s)
                for pr in range_constexpr(GM, QK_PAIRS):
                    got[pr] = load(pr)
                got["idx"] = _load_idx(t + fx.Int32(IDX_AHEAD))
            elif const_expr(prefetch):
                points = (0, 3) if G_SPLIT == 2 else (0, 1, 2, 3)
                idx_cur = idx_s
                loaders = {}

                def _chunk_loads(c):
                    def go():
                        lo = GM + c * n_rem // G_SPLIT
                        hi = GM + (c + 1) * n_rem // G_SPLIT
                        if const_expr(lo < hi and "row" not in loaders):
                            loaders["row"] = _row_loader(idx_cur)
                        for pr in range_constexpr(lo, hi):
                            got[pr] = loaders["row"](pr)
                        if const_expr(c == G_SPLIT - 1):
                            got["idx"] = _load_idx(t + fx.Int32(IDX_AHEAD))

                    return go

                hooks = {pt: _chunk_loads(c) for c, pt in enumerate(points)}
            _at(hooks, 0)
            if const_expr(PACK_V):
                vt = [_pack_vt(c) for c in vt]
                fx.rocdl.sched_barrier(0)
            s_acc = fx.Vector.from_elements(
                [_elem(s_acc, i) + peer[i] for i in range_constexpr(4)], fx.Float32
            )
            m_i, l_i, acc, p_b = _softmax(s_acc, m_i, l_i, acc, hooks)
            if const_expr(prefetch):
                new_frags = [got[pr] for pr in range_constexpr(QK_PAIRS)]
                idx_s = got["idx"]
            if const_expr(not MFMA_T):
                vt = _read_vt()
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _phase_barrier()
            return m_i, l_i, acc, p_b, vt, new_frags, idx_s

        # ---- prologue: gathers 0 and 1 in flight, index tiles 2 and 3 queued
        m_i = neg_inf
        l_i = zero_f
        acc = [_zero4() for _ in range_constexpr(N_ACC)]
        # PV(-1) adds 0 x 0: zero operands keep uninitialised registers (NaN) out of acc
        if const_expr(PACK_AHEAD):
            vt = [_zero4() for _ in range_constexpr(N_ACC)]
        else:
            vt = [
                fx.Vector.filled(4, 0.0, fx.Float32).to(fx.BFloat16)
                for _ in range_constexpr(N_ACC)
            ]
        p_b = fx.Vector.filled(4, 0.0, fx.Float32).to(fx.BFloat16)
        # idxs[j] holds the index of the next tile = j (mod 2) to gather: PD + 0 / PD + 1
        if const_expr(PD == 2):
            # Same issue order as the loop (gather t, index t + 2, gather t + 1, index t + 3):
            # the loop's waits are merged with the prologue's, and vmcnt counts in order.
            i0 = _load_idx(fx.Int32(0))
            i1 = _load_idx(fx.Int32(1))
            bufs0 = _gather(i0)
            idx0 = _load_idx(fx.Int32(2))
            bufs1 = _gather(i1)
            idx1 = _load_idx(fx.Int32(3))
            bufs = [bufs0, bufs1]
        else:
            i0 = _load_idx(fx.Int32(0))
            idx1 = _load_idx(fx.Int32(1))
            bufs = [_gather(i0)]
            idx0 = _load_idx(fx.Int32(2))
        # const_expr is resolved at trace time, is_g0 at run time: the two cannot be one `if`
        if const_expr(SKEW):  # noqa: SIM102
            if is_g0:
                _phase_barrier()

        NB = QK_PAIRS
        NBUF = PD

        NS = 5

        def _unflat(state):
            m_i, l_i, p_b, idx0, idx1 = state[:NS]
            rest = state[NS:]
            acc = [fx.Vector(a) for a in rest[:N_ACC]]
            vt = [fx.Vector(a) for a in rest[N_ACC : 2 * N_ACC]]
            bufs = [
                [fx.Vector(a) for a in rest[2 * N_ACC + b * NB : 2 * N_ACC + (b + 1) * NB]]
                for b in range_constexpr(NBUF)
            ]
            return [
                fx.Float32(m_i), fx.Float32(l_i), fx.Vector(p_b), [fx.Int32(idx0), fx.Int32(idx1)],
                acc, vt, bufs,
            ]  # fmt: skip

        def _trip(t0, state, prefetch):
            # tiles t0 (slot 0) and t0 + 1 (slot 1). PD = 2: each slot keeps its own buffer;
            # PD = 1: V(t) gathers t + 1 into the buffer M(t) drained. Either way the
            # registers return to place after the trip: the loop carries no copies of
            # in-flight loads. prefetch[s]: whether V(t0 + s) gathers.
            m_i, l_i, p_b, idxs, acc, vt, bufs = _unflat(state)
            for s in range_constexpr(2):
                b, j = s % NBUF, (s + PD) % 2
                acc, s_acc, vt, m_new = _m_phase(acc, vt, p_b, bufs[b], idxs[j], prefetch[s])
                m_i, l_i, acc, p_b, vt, bufs[b], idxs[j] = _v_phase(
                    t0 + fx.Int32(s), s_acc, m_i, l_i, acc, vt, bufs[b], idxs[j], prefetch[s],
                    m_new,
                )
            return [m_i, l_i, p_b] + idxs + acc + vt + [v for bb in bufs for v in bb]

        loop_init = [m_i, l_i, p_b, idx0, idx1] + acc + vt + [v for bb in bufs for v in bb]
        last = n_loop - fx.Int32(2)
        for kt, state in range(fx.Int32(0), last, fx.Int32(2), init=loop_init):
            results = yield _trip(fx.Int32(kt), state, (True, True))
        m_i, l_i, p_b, _idxs, acc, vt, _bufs = _unflat(
            _trip(last, list(results), LAST_PREFETCH)
        )
        # the last tile's PV (the M phase the rotation left over)
        acc = _pv(acc, vt, p_b)
        if const_expr(SKEW):  # noqa: SIM102
            if not is_g0:
                _phase_barrier()

        if const_expr(TAIL_SPLIT):
            # merge the two KV halves of a split token: the secondary slot (2, 3) of D-half h
            # parks m, l and acc (fp32 bits as bf16 pairs) in the Q-park LDS, the primary
            # merges. One pass per D-half: 2 writers x 17 slots of [64 lanes][16 B].
            NSL = N_ACC + 1
            mrg = storage.q.view(_rowmajor(NWAVE * max(1, Q_LDS), WAVE, VEC))
            for h in range_constexpr(2):
                gpu.barrier()
                if is_sec & (half == fx.Int32(h)):
                    for i in range_constexpr(N_ACC):
                        mrg[tk * fx.Int32(NSL) + fx.Int32(i), lane, None].store(
                            fx.Vector(acc[i]).bitcast(fx.BFloat16)
                        )
                    ml = fx.Vector.from_elements(
                        [m_i, l_i, m_i, l_i], fx.Float32
                    ).bitcast(fx.BFloat16)
                    mrg[tk * fx.Int32(NSL) + fx.Int32(N_ACC), lane, None].store(ml)
                gpu.barrier()
                rd = is_split & (kpart == fx.Int32(0)) & (half == fx.Int32(h))
                ml1 = fx.Vector(
                    mrg[tk * fx.Int32(NSL) + fx.Int32(N_ACC), lane, None].load()
                ).bitcast(fx.Float32)
                m1 = rd.select(fx.Float32(ml1[0]), neg_inf)
                l1 = rd.select(fx.Float32(ml1[1]), zero_f)
                m_n = (m1 > m_i).select(m1, m_i)
                a0 = (m_i == neg_inf).select(zero_f, _exp2((m_i - m_n) * qk_scale))
                a1 = (m1 == neg_inf).select(zero_f, _exp2((m1 - m_n) * qk_scale))
                a0 = rd.select(a0, one_f)
                a1 = rd.select(a1, zero_f)
                l_i = l_i * a0 + l1 * a1
                new_acc = []
                for i in range_constexpr(N_ACC):
                    o = fx.Vector(
                        mrg[tk * fx.Int32(NSL) + fx.Int32(i), lane, None].load()
                    ).bitcast(fx.Float32)
                    a = fx.Vector(acc[i])
                    new_acc.append(
                        fx.Vector.from_elements(
                            [
                                rd.select(
                                    fx.Float32(a[e]) * a0 + fx.Float32(o[e]) * a1,
                                    fx.Float32(a[e]),
                                )
                                for e in range_constexpr(4)
                            ],
                            fx.Float32,
                        )
                    )
                acc = new_acc
                m_i = rd.select(m_n, m_i)
            live = is_sec.select(t_idx < fx.Int32(0), live)

        for sh in head_xor:
            l_i = l_i + l_i.shuffle_xor(sh, WAVE)
        tiny = fx.Float32(1.0e-30)
        head = lane_row
        denom = l_i
        alpha_q = fx.Float32(1.0)
        if const_expr(HAS_SINK):
            sink = fx.make_view(
                fx.rocdl.make_buffer_ptr(sink_ptr), fx.make_layout(NUM_HEADS, 1)
            )[head]
            # no `contract`: with SLP off the backend would fuse m_i * scale - m_final into
            # one FMA (one rounding), unlike the one-query kernel; keep the two roundings
            with arith.fastmath(arith.FastMathFlags.none):
                m_scaled = m_i * fx.Float32(scale)
                m_final = (sink > m_scaled).select(sink, m_scaled)
                alpha_q = _exp2((m_scaled - m_final) * fx.Float32(LOG2E))
                sink_term = _exp2((sink - m_final) * fx.Float32(LOG2E))
                denom = denom * alpha_q + sink_term
        denom = (denom > tiny).select(denom, tiny)
        inv = alpha_q / denom
        if const_expr(MFMA_T):
            if live:
                for pr in range_constexpr(QK_PAIRS):
                    vals = [
                        _to_bf16(_elem(acc[_py(fx.crd2idx((hf, pr), blk_l))], i) * inv)
                        for hf in range_constexpr(HALVES)
                        for i in range_constexpr(4)
                    ]
                    out_t[t_idx, head, half, pr, lane_g, None].store(
                        fx.Vector.from_elements(vals, fx.BFloat16)
                    )
        elif live:
            for g in range_constexpr(PV_GROUPS):
                for i in range_constexpr(4):
                    vals = [
                        _to_bf16(_elem(acc[_py(fx.crd2idx((h, g), acc_l))], i) * inv)
                        for h in range_constexpr(H4)
                    ]
                    out_g[t_idx, head, half, g, lane_g, i, None].store(
                        fx.Vector.from_elements(vals, fx.BFloat16)
                    )

    @flyc.jit
    def launch_sparse_mla_pp(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        n_unique: fx.Int32,
        scale: fx.Float32,
        sink_ptr: fx.Pointer,
        n_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        g = n_tiles
        if const_expr(TAIL_SPLIT):
            rc = fx.idx2crd(fx.Int32(n_tiles), _colmajor(N_CU_B, BIG))
            n_full = fx.get_(rc, 1).unpack() * fx.Int32(N_CU_B)
            n_tail = fx.get_(rc, 0).unpack()
            nkc = fx.idx2crd(fx.Int32(n_unique) + fx.Int32(BLOCK_K - 1), _colmajor(BLOCK_K, BIG))
            n_kt_e = fx.get_(nkc, 1).unpack()
            k4 = fx.idx2crd(n_kt_e, _colmajor(4, BIG))
            can_split = (
                (n_full > fx.Int32(0))
                & (n_tail * fx.Int32(2) <= fx.Int32(N_CU_B))
                & (fx.get_(k4, 0).unpack() == fx.Int32(0))
                & (n_kt_e >= fx.Int32(8))
            )
            g = fx.Int32(n_tiles) + can_split.select(n_tail, fx.Int32(0))
        sparse_mla_pp_kernel(
            q_ptr, kv_ptr, idx_ptr, out_ptr, n_tok, n_unique, scale, sink_ptr
        ).launch(
            grid=(fx.Int64(g), 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    launch_sparse_mla_pp.compile_hints = {
        "waves_per_eu": 1,
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
            "vectorize-slp": SLP,
        },
    }
    return launch_sparse_mla_pp
