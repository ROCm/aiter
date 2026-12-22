"""Optimized decode=3 Routing Sort + Dual-Map Placement (Cnt=uint16, Rank=uint8, compact LDS, int32 placement scan)."""
from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from aiter.ops.triton.moe.moe_routing.routing import ExptData, RoutingData, _compute_expt_data_internal
from .route_device import (
    _add,
    _bcnt,
    _max_i,
    _tile_map,
    routing_sigmoid_decode_gluon,
)
from .routing_gluon import _cdiv, _launch, _npow2


@gluon.jit
def _tile_map_shared(texc, nt1, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP_USE: gl.constexpr, NUM_WARPS: gl.constexpr, s_t, s_e):
    """Same exact _tile_map algorithm using caller-provided shared s_t/s_e (saves 20 KB LDS on dual-map!)."""
    LT: gl.constexpr = gl.BlockedLayout([max(MTP_USE // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0])
    s_t.slice(0, 2 * MTP_USE).store(gl.zeros([2 * MTP_USE], gl.int32, LT))
    s_e.store(texc)
    s_t.scatter(e1, gl.where(em & (nt1 > 0), gl.minimum(texc, MTP_USE - 1), MTP_USE + gl.minimum(e1, MTP_USE - 1)), 0)
    t = gl.arange(0, MTP_USE, layout=LT)
    own = gl.associative_scan(s_t.slice(0, MTP_USE).load(LT), 0, _max_i)
    val = ((t - s_e.gather(own, 0)) << 16) + own
    gl.store(BlockPidMap + t, gl.where(t < n_tiles, val, -1), mask=t < max_n_tiles)


@gluon.jit
def routing_sort_blocks_v2_gluon(
    TopkIds,       # [T, K] int16
    Wscr,          # [T * K] row-order weights
    Cnt,           # [n_blk, EP] uint16 (2x smaller than int32 -> 2x less L2 traffic across all placement WGs!)
    Rank,          # [T * K] uint8 (4x smaller than int32 -> 4x less global R/W traffic for CB<=256!)
    Hist,          # [E] int32
    TokenOffsRaw,  # [E + 1] int32
    TokenOffsPad,  # [E + 1] int32
    BlockPidMap,   # [max_n_tiles] int32
    GatherIndx,    # [T * K]
    ScatterIndx,   # [T * K]
    GateScal,      # [T * K]
    T,
    max_n_tiles,
    n_blk,
    E: gl.constexpr,
    EP: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    CB: gl.constexpr,
    NBP: gl.constexpr,
    MTP: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PHASE: gl.constexpr,
    QPT: gl.constexpr = 2,
    FOLD_TAIL: gl.constexpr = 0,
    TokenOffsPad2=None,
    BlockPidMap2=None,
    max_n_tiles2=0,
    HAS_MAP2: gl.constexpr = False,
    BLOCK_M2_LOG2: gl.constexpr = 7,
    FOLD_TAIL2: gl.constexpr = 0,
    MTP2: gl.constexpr = 1,
    DEDICATED_MAP_WGS: gl.constexpr = False,  # If True: pid==0/1 ONLY build maps, pid>=2 do placement!
):
    NWORDS: gl.constexpr = CB // 32
    G: gl.constexpr = CB * K
    out_ty: gl.constexpr = GateScal.dtype.element_ty
    idx_ty: gl.constexpr = GatherIndx.dtype.element_ty
    cnt_ty: gl.constexpr = Cnt.dtype.element_ty
    rank_ty: gl.constexpr = Rank.dtype.element_ty
    SH1: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LW: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, NUM_WARPS], [1, 0])

    if PHASE == 1:
        LC: gl.constexpr = gl.BlockedLayout([NBP, 1], [1, 32], [1, NUM_WARPS], [1, 0])
        bb = gl.arange(0, NBP, layout=gl.SliceLayout(1, LC))[:, None]
        ee = gl.arange(0, EP, layout=gl.SliceLayout(0, LC))[None, :]
        cv = gl.where(bb < n_blk, gl.load(Cnt + gl.minimum(bb, n_blk - 1) * EP + ee).to(gl.int32), 0)
        cnt = gl.sum(cv, axis=0)
        cnt1 = gl.convert_layout(cnt, L1)
        offs = gl.associative_scan(cnt1, 0, _add) - cnt1
        e1 = gl.arange(0, EP, layout=L1)
        em = e1 < E

        pid = gl.program_id(0)
        map_wgs: gl.constexpr = (2 if HAS_MAP2 else 1) if DEDICATED_MAP_WGS else 0
        s_t_sh = gl.allocate_shared_memory(gl.int32, [2 * MTP], SH1)
        s_e_sh = gl.allocate_shared_memory(gl.int32, [EP], SH1)

        if pid == 0:
            if FOLD_TAIL > 0:
                ntl = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M_LOG2) - 1 - FOLD_TAIL)) >> BLOCK_M_LOG2), 0)
            else:
                ntl = (cnt1 + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
            texc = gl.associative_scan(ntl, 0, _add) - ntl
            n_tiles = gl.sum(gl.where(em, ntl, 0), axis=0)
            gl.store(Hist + e1, cnt1, mask=em)
            gl.store(TokenOffsRaw + e1, offs, mask=em)
            gl.store(TokenOffsPad + e1, texc, mask=em)
            gl.store(TokenOffsRaw + E, T * K)
            gl.store(TokenOffsPad + E, n_tiles)
            _tile_map_shared(texc, ntl, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP, NUM_WARPS, s_t_sh, s_e_sh)
        if HAS_MAP2:
            if pid == 1:
                if FOLD_TAIL2 > 0:
                    ntl2 = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M2_LOG2) - 1 - FOLD_TAIL2)) >> BLOCK_M2_LOG2), 0)
                else:
                    ntl2 = (cnt1 + ((1 << BLOCK_M2_LOG2) - 1)) >> BLOCK_M2_LOG2
                texc2 = gl.associative_scan(ntl2, 0, _add) - ntl2
                n_tiles2 = gl.sum(gl.where(em, ntl2, 0), axis=0)
                gl.store(TokenOffsPad2 + e1, texc2, mask=em)
                gl.store(TokenOffsPad2 + E, n_tiles2)
                _tile_map_shared(texc2, ntl2, em, e1, n_tiles2, BlockPidMap2, max_n_tiles2, MTP2, NUM_WARPS, s_t_sh, s_e_sh)

        if DEDICATED_MAP_WGS:
            if pid < map_wgs:
                return

        place_pid = pid - map_wgs
        NQ: gl.constexpr = 32 * NUM_WARPS * QPT
        NBQ: gl.constexpr = (NQ + G - 1) // G
        q0 = place_pid * NQ
        bq0 = q0 // G
        s_base = gl.allocate_shared_memory(gl.int32, [NBQ, EP], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]))
        offs_lc = gl.convert_layout(offs, gl.SliceLayout(0, LC))[None, :]
        if NBQ == 1:
            # Skip full [NBP, EP] associative_scan when all gates belong to one block bq0!
            pre = gl.sum(gl.where(bb < bq0, cv, 0), axis=0)[None, :]
            s_base.slice(0, 1, 0).store(offs_lc + pre)
        else:
            cex = gl.associative_scan(cv, 0, _add) - cv
            for j in gl.static_range(NBQ):
                s_base.slice(j, 1, 0).store(
                    offs_lc + gl.sum(gl.where(bb == bq0 + j, cex, 0), axis=0)[None, :])
        gl.barrier()
        LP: gl.constexpr = gl.BlockedLayout([QPT], [32], [NUM_WARPS], [0])
        qid = q0 + gl.arange(0, NQ, layout=LP)
        qm = qid < T * K
        qc = gl.minimum(qid, T * K - 1)
        qe = gl.load(TopkIds + qc).to(gl.int32)
        if NBQ == 1:
            base_val = s_base.reshape([EP]).gather(qe, 0)
        else:
            base_val = s_base.reshape([NBQ * EP]).gather(gl.minimum(qc // G - bq0, NBQ - 1) * EP + qe, 0)
        pos = base_val + gl.load(Rank + qc).to(gl.int32)
        gw = gl.load(Wscr + qc)
        gl.store(ScatterIndx + qid, pos.to(idx_ty), mask=qm)
        gl.store(GatherIndx + pos, qid.to(idx_ty), mask=qm)
        gl.store(GateScal + pos, gw.to(out_ty), mask=qm)
    elif PHASE == 0:
        blk = gl.program_id(0)
        LG: gl.constexpr = gl.BlockedLayout([max(G // (32 * NUM_WARPS), 1)], [32], [NUM_WARPS], [0])
        s_mask = gl.allocate_shared_memory(gl.uint32, [NWORDS * EP], SH1)
        s_cnt = gl.allocate_shared_memory(gl.int32, [NWORDS * EP], SH1)
        s_mask.store(gl.zeros([NWORDS * EP], gl.uint32, L1))
        g = gl.arange(0, G, layout=LG)
        gid = blk * G + g
        gm = gid < T * K
        gc = gl.where(gm, gl.load(TopkIds + gl.minimum(gid, T * K - 1)).to(gl.int32), 0)
        gr = g // K
        s_mask.atomic_scatter_or(gl.full([G], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32), (gr // 32) * EP + gc, 0, mask=gm)
        gl.barrier()
        pc = _bcnt(s_mask.reshape([NWORDS, EP]).load(LW))
        gl.store(Cnt + blk * EP + gl.arange(0, EP, layout=gl.SliceLayout(0, LW)), gl.sum(pc, axis=0).to(cnt_ty))
        wi = (gr // 32) * EP + gc
        low = (gl.full([G], 1, gl.uint32, LG) << (gr % 32).to(gl.uint32)) - 1
        if NWORDS == 1:
            gl.store(Rank + gid, _bcnt(s_mask.gather(wi, 0) & low).to(rank_ty), mask=gm)
        else:
            s_cnt.reshape([NWORDS, EP]).store(gl.associative_scan(pc, 0, _add) - pc)
            gl.store(Rank + gid, (s_cnt.gather(wi, 0) + _bcnt(s_mask.gather(wi, 0) & low)).to(rank_ty), mask=gm)


@gluon.jit
def routing_tile_map_only_gluon(
    Cnt,
    Hist,
    TokenOffsRaw,
    TokenOffsPad,
    BlockPidMap,
    TokenOffsPad2,
    BlockPidMap2,
    T,
    max_n_tiles,
    max_n_tiles2,
    n_blk,
    E: gl.constexpr,
    EP: gl.constexpr,
    K: gl.constexpr,
    NBP: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    FOLD_TAIL: gl.constexpr,
    MTP: gl.constexpr,
    HAS_MAP2: gl.constexpr,
    BLOCK_M2_LOG2: gl.constexpr,
    FOLD_TAIL2: gl.constexpr,
    MTP2: gl.constexpr,
):
    """Dedicated 1-2 WG map builder (keeps placement WGs at 4KB LDS -> 16+ WGs/CU!)."""
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LC: gl.constexpr = gl.BlockedLayout([NBP, 1], [1, 32], [1, NUM_WARPS], [1, 0])
    bb = gl.arange(0, NBP, layout=gl.SliceLayout(1, LC))[:, None]
    ee = gl.arange(0, EP, layout=gl.SliceLayout(0, LC))[None, :]
    cv = gl.where(bb < n_blk, gl.load(Cnt + gl.minimum(bb, n_blk - 1) * EP + ee).to(gl.int32), 0)
    cnt1 = gl.convert_layout(gl.sum(cv, axis=0), L1)
    e1 = gl.arange(0, EP, layout=L1)
    em = e1 < E
    pid = gl.program_id(0)
    if pid == 0:
        offs = gl.associative_scan(cnt1, 0, _add) - cnt1
        if FOLD_TAIL > 0:
            ntl = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M_LOG2) - 1 - FOLD_TAIL)) >> BLOCK_M_LOG2), 0)
        else:
            ntl = (cnt1 + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
        texc = gl.associative_scan(ntl, 0, _add) - ntl
        n_tiles = gl.sum(gl.where(em, ntl, 0), axis=0)
        gl.store(Hist + e1, cnt1, mask=em)
        gl.store(TokenOffsRaw + e1, offs, mask=em)
        gl.store(TokenOffsPad + e1, texc, mask=em)
        gl.store(TokenOffsRaw + E, T * K)
        gl.store(TokenOffsPad + E, n_tiles)
        _tile_map(texc, ntl, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP, NUM_WARPS)
    elif HAS_MAP2:
        if pid == 1:
            if FOLD_TAIL2 > 0:
                ntl2 = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M2_LOG2) - 1 - FOLD_TAIL2)) >> BLOCK_M2_LOG2), 0)
            else:
                ntl2 = (cnt1 + ((1 << BLOCK_M2_LOG2) - 1)) >> BLOCK_M2_LOG2
            texc2 = gl.associative_scan(ntl2, 0, _add) - ntl2
            n_tiles2 = gl.sum(gl.where(em, ntl2, 0), axis=0)
            gl.store(TokenOffsPad2 + e1, texc2, mask=em)
            gl.store(TokenOffsPad2 + E, n_tiles2)
            _tile_map(texc2, ntl2, em, e1, n_tiles2, BlockPidMap2, max_n_tiles2, MTP2, NUM_WARPS)


@gluon.jit
def routing_scan_and_maps_gluon(
    Cnt,          # [n_blk, EP] uint16
    Base,         # [n_blk, EP] int32 output: offs[e] + exclusive_scan(Cnt[:, e])
    Hist,
    TokenOffsRaw,
    TokenOffsPad,
    BlockPidMap,
    TokenOffsPad2,
    BlockPidMap2,
    T,
    max_n_tiles,
    max_n_tiles2,
    n_blk,
    E: gl.constexpr,
    EP: gl.constexpr,
    K: gl.constexpr,
    NBP: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    BLOCK_M_LOG2: gl.constexpr,
    FOLD_TAIL: gl.constexpr,
    MTP: gl.constexpr,
    HAS_MAP2: gl.constexpr,
    BLOCK_M2_LOG2: gl.constexpr,
    FOLD_TAIL2: gl.constexpr,
    MTP2: gl.constexpr,
):
    """2-WG scan + Base[n_blk, EP] + dual tile-map builder (runs ONCE instead of 224x!)."""
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    LC: gl.constexpr = gl.BlockedLayout([NBP, 1], [1, 32], [1, NUM_WARPS], [1, 0])
    bb = gl.arange(0, NBP, layout=gl.SliceLayout(1, LC))[:, None]
    ee = gl.arange(0, EP, layout=gl.SliceLayout(0, LC))[None, :]
    cv = gl.where(bb < n_blk, gl.load(Cnt + gl.minimum(bb, n_blk - 1) * EP + ee).to(gl.int32), 0)
    cnt1 = gl.convert_layout(gl.sum(cv, axis=0), L1)
    e1 = gl.arange(0, EP, layout=L1)
    em = e1 < E
    pid = gl.program_id(0)
    if pid == 0:
        offs = gl.associative_scan(cnt1, 0, _add) - cnt1
        cex = gl.associative_scan(cv, 0, _add) - cv
        base_mat = gl.convert_layout(offs, gl.SliceLayout(0, LC))[None, :] + cex
        gl.store(Base + bb * EP + ee, base_mat, mask=(bb < n_blk) & (ee < EP))
        if FOLD_TAIL > 0:
            ntl = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M_LOG2) - 1 - FOLD_TAIL)) >> BLOCK_M_LOG2), 0)
        else:
            ntl = (cnt1 + ((1 << BLOCK_M_LOG2) - 1)) >> BLOCK_M_LOG2
        texc = gl.associative_scan(ntl, 0, _add) - ntl
        n_tiles = gl.sum(gl.where(em, ntl, 0), axis=0)
        gl.store(Hist + e1, cnt1, mask=em)
        gl.store(TokenOffsRaw + e1, offs, mask=em)
        gl.store(TokenOffsPad + e1, texc, mask=em)
        gl.store(TokenOffsRaw + E, T * K)
        gl.store(TokenOffsPad + E, n_tiles)
        _tile_map(texc, ntl, em, e1, n_tiles, BlockPidMap, max_n_tiles, MTP, NUM_WARPS)
    elif HAS_MAP2:
        if pid == 1:
            if FOLD_TAIL2 > 0:
                ntl2 = gl.where(cnt1 > 0, gl.maximum(1, (cnt1 + ((1 << BLOCK_M2_LOG2) - 1 - FOLD_TAIL2)) >> BLOCK_M2_LOG2), 0)
            else:
                ntl2 = (cnt1 + ((1 << BLOCK_M2_LOG2) - 1)) >> BLOCK_M2_LOG2
            texc2 = gl.associative_scan(ntl2, 0, _add) - ntl2
            n_tiles2 = gl.sum(gl.where(em, ntl2, 0), axis=0)
            gl.store(TokenOffsPad2 + e1, texc2, mask=em)
            gl.store(TokenOffsPad2 + E, n_tiles2)
            _tile_map(texc2, ntl2, em, e1, n_tiles2, BlockPidMap2, max_n_tiles2, MTP2, NUM_WARPS)


@gluon.jit
def routing_place_only_gluon(
    TopkIds,       # [T, K] int16
    Wscr,          # [T * K]
    Base,          # [n_blk, EP] int32 (fits 100% in L2!)
    Rank,          # [T * K] uint8
    GatherIndx,    # [T * K]
    ScatterIndx,   # [T * K]
    GateScal,      # [T * K]
    T,
    EP: gl.constexpr,
    K: gl.constexpr,
    CB: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    QPT: gl.constexpr,
):
    """0-LDS, 0-barrier, 0-scan pure coalesced gate placement!"""
    G: gl.constexpr = CB * K
    NQ: gl.constexpr = 32 * NUM_WARPS * QPT
    out_ty: gl.constexpr = GateScal.dtype.element_ty
    idx_ty: gl.constexpr = GatherIndx.dtype.element_ty
    LP: gl.constexpr = gl.BlockedLayout([QPT], [32], [NUM_WARPS], [0])
    qid = gl.program_id(0) * NQ + gl.arange(0, NQ, layout=LP)
    qm = qid < T * K
    qc = gl.minimum(qid, T * K - 1)
    qe = gl.load(TopkIds + qc).to(gl.int32)
    rk = gl.load(Rank + qc).to(gl.int32)
    gw = gl.load(Wscr + qc)
    base_val = gl.load(Base + (qc // G) * EP + qe)
    pos = base_val + rk
    gl.store(ScatterIndx + qid, pos.to(idx_ty), mask=qm)
    gl.store(GatherIndx + pos, qid.to(idx_ty), mask=qm)
    gl.store(GateScal + pos, gw.to(out_ty), mask=qm)


def routing_sigmoid_d3_v2(
    logits: torch.Tensor,
    n_expts_act: int,
    *,
    bias: torch.Tensor | None = None,
    block_m: int = 64,
    fold_tail: int = 0,
    block_m2: int | None = None,
    fold_tail2: int = 0,
    hidden: torch.Tensor | None = None,
    num_warps: int = 4,
    R: int = 4,
    cb: int = 256,
    sort_warps: int = 16,
    place_warps: int = 8,
    qpt: int = 2,
    nc64: bool = True,
    compact_dtypes: bool = True,
    dedicated_map_wgs: bool = False,
    split_scan_place: bool = False,
    map_warps: int = 16,
    low_id_ties: bool = True,
):
    """Fast decode=3 routing+sort+quant with uint16 Cnt, uint8 Rank, int32 placement scan."""
    n_tokens, n_expts_tot = logits.shape
    k = n_expts_act
    n_gates = n_tokens * k
    ep = _npow2(n_expts_tot)
    device = logits.device
    tree = 0 if n_tokens <= 256 else (1 if bias is not None else (2 if logits.dtype == torch.float32 else 3))

    topk_ids = torch.empty((n_tokens, k), dtype=torch.int16, device=device)
    hist = torch.empty((n_expts_tot,), dtype=torch.int32, device=device)
    idx_dtype = torch.uint16 if n_gates <= (65535 if n_tokens > 16 else 65536) else torch.int32
    combined_indx = torch.empty(n_gates * 2, dtype=idx_dtype, device=device)
    gather_indx = combined_indx[:n_gates]
    scatter_indx = combined_indx[n_gates:]
    gate_scal = torch.empty(n_gates, dtype=logits.dtype, device=device)
    token_offs_raw, token_offs_pad, block_pid_map, _, _, block_m_log2 = (
        _compute_expt_data_internal(n_expts_tot, n_gates, block_m, device)
    )
    kidx = gather_indx.view(torch.int16) if idx_dtype == torch.uint16 else gather_indx
    kscat = scatter_indx.view(torch.int16) if idx_dtype == torch.uint16 else scatter_indx

    if hidden is not None:
        hidden_q = torch.empty((n_tokens, hidden.shape[1] // 2), dtype=torch.uint8, device=device)
        hidden_s = torch.empty((n_tokens, hidden.shape[1] // 32), dtype=torch.uint8, device=device)
        qargs = (hidden, hidden.stride(0), hidden_q, hidden_s, hidden.shape[1], 3)
    else:
        qargs = (logits, 0, logits, logits, 0, 0)

    outs = (topk_ids, hist, token_offs_raw, token_offs_pad, block_pid_map, kidx, kscat, gate_scal)
    head = (logits, logits.stride(0), bias if bias is not None else logits) + outs
    dargs = head + (n_tokens, block_pid_map.shape[0])
    tail = dict(zip(("Hidden", "stride_h", "HiddenQ", "HiddenS", "QD", "QUANT_X"), qargs))
    meta = {
        "E": n_expts_tot, "EP": ep, "K": k,
        "HAS_BIAS": bias is not None,
        "ROUND_W": bias is not None and logits.dtype != torch.float32,
        "TREE": tree, "ROUTED_SCALING": 1.0,
        "BLOCK_M_LOG2": block_m_log2, "R": R,
        "NUM_WARPS": num_warps, "MTP": _npow2(block_pid_map.shape[0]),
        "CAP": 64, "LOW_ID_TIES": low_id_ties, "RPP_PAD": R,
    }
    wscr = torch.empty(n_gates, dtype=logits.dtype, device=device)
    n_rt = _cdiv(n_tokens, R)
    _launch(routing_sigmoid_decode_gluon, n_rt, dargs, meta,
            {**tail, "Wscr": wscr, "NC64": nc64, "MODE": 1, "FOLD_TAIL": 0}, num_warps, device)

    n_blk = _cdiv(n_tokens, cb)
    cnt_dt = torch.uint16 if (compact_dtypes and cb <= 65535) else torch.int32
    rank_dt = torch.uint8 if (compact_dtypes and cb <= 256) else torch.int32
    cnt = torch.empty((n_blk, ep), dtype=cnt_dt, device=device)
    rank = torch.empty(n_gates, dtype=rank_dt, device=device)
    sargs = (topk_ids, wscr, cnt, rank, hist, token_offs_raw, token_offs_pad, block_pid_map, kidx, kscat, gate_scal,
             n_tokens, block_pid_map.shape[0], n_blk)
    smeta = {"E": n_expts_tot, "EP": ep, "K": k, "BLOCK_M_LOG2": block_m_log2, "CB": cb,
             "NBP": _npow2(n_blk), "MTP": _npow2(block_pid_map.shape[0]), "NUM_WARPS": sort_warps}
    _launch(
        routing_sort_blocks_v2_gluon, n_blk, sargs, smeta,
        {"PHASE": 0, "QPT": qpt, "FOLD_TAIL": 0,
         "TokenOffsPad2": token_offs_pad, "BlockPidMap2": block_pid_map, "max_n_tiles2": 0,
         "HAS_MAP2": False, "BLOCK_M2_LOG2": 7, "FOLD_TAIL2": 0, "MTP2": 1, "DEDICATED_MAP_WGS": False},
        sort_warps, device,
    )

    n_place = _cdiv(n_gates, 32 * place_warps * qpt)
    if block_m2 is not None:
        _, token_offs_pad2, block_pid_map2, _, _, block_m2_log2 = (
            _compute_expt_data_internal(n_expts_tot, n_gates, block_m2, device)
        )
        has_map2 = True
        max_n_tiles2 = block_pid_map2.shape[0]
        mtp2 = _npow2(max_n_tiles2)
    else:
        token_offs_pad2, block_pid_map2, block_m2_log2 = token_offs_pad, block_pid_map, 7
        has_map2, max_n_tiles2, mtp2 = False, 0, 1

    if split_scan_place:
        base_buf = torch.empty((n_blk, ep), dtype=torch.int32, device=device)
        m_args = (cnt, base_buf, hist, token_offs_raw, token_offs_pad, block_pid_map, token_offs_pad2, block_pid_map2,
                  n_tokens, block_pid_map.shape[0], max_n_tiles2, n_blk)
        m_meta = {
            "E": n_expts_tot, "EP": ep, "K": k, "NBP": _npow2(n_blk), "NUM_WARPS": map_warps,
            "BLOCK_M_LOG2": block_m_log2, "FOLD_TAIL": fold_tail, "MTP": _npow2(block_pid_map.shape[0]),
            "HAS_MAP2": has_map2, "BLOCK_M2_LOG2": block_m2_log2, "FOLD_TAIL2": fold_tail2, "MTP2": mtp2,
        }
        _launch(routing_scan_and_maps_gluon, 2 if has_map2 else 1, m_args, m_meta, {}, map_warps, device)
        p_args = (topk_ids, wscr, base_buf, rank, kidx, kscat, gate_scal, n_tokens)
        p_meta = {"EP": ep, "K": k, "CB": cb, "NUM_WARPS": place_warps, "QPT": qpt}
        _launch(routing_place_only_gluon, n_place, p_args, p_meta, {}, place_warps, device)
    else:
        map_extra = (2 if has_map2 else 1) if dedicated_map_wgs else 0
        _launch(
            routing_sort_blocks_v2_gluon, n_place + map_extra, sargs, {**smeta, "NUM_WARPS": place_warps},
            {"PHASE": 1, "QPT": qpt, "FOLD_TAIL": fold_tail,
             "TokenOffsPad2": token_offs_pad2, "BlockPidMap2": block_pid_map2, "max_n_tiles2": max_n_tiles2,
             "HAS_MAP2": has_map2, "BLOCK_M2_LOG2": block_m2_log2, "FOLD_TAIL2": fold_tail2, "MTP2": mtp2,
             "DEDICATED_MAP_WGS": dedicated_map_wgs},
            place_warps, device,
        )

    ed = ExptData(hist, token_offs_raw, token_offs_pad, block_pid_map)
    rd = RoutingData(block_m=block_m, gate_scal=gate_scal, expt_hist=hist, n_expts_tot=n_expts_tot, n_expts_act=k, expt_data=ed, topk_ids=topk_ids)
    if block_m2 is not None:
        ed2 = ExptData(hist, token_offs_raw, token_offs_pad2, block_pid_map2)
        rd2 = RoutingData(block_m=block_m2, gate_scal=gate_scal, expt_hist=hist, n_expts_tot=n_expts_tot, n_expts_act=k, expt_data=ed2, topk_ids=topk_ids)
        return (rd, gather_indx, scatter_indx, hidden_q, hidden_s, rd2) if hidden is not None else (rd, gather_indx, scatter_indx, rd2)
    return (rd, gather_indx, scatter_indx, hidden_q, hidden_s) if hidden is not None else (rd, gather_indx, scatter_indx)
