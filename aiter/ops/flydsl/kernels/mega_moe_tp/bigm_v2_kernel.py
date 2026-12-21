# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Persistent occupancy-2 (512 x 256, 2 CTAs x 4 waves/CU) fused asymmetric D-band
compute + MORI SDMA communication kernel for MegaMoeTP BigM v2 on gfx950.

Pipeline overview (for ``W = len(windows)`` in ``{1, 2, 3}``):
- **Phase 1 (all 512 WGs, barrier-free)**:
  ``G1 + G2(win 0)`` via per-XCD contiguous cursors with ring-order stealing,
  publishing per-tile ``HRDY`` flags and window-level ``WIN_READY[0]``.
- **Phase 2 (per-XCD role split ``slot = bid // 8``)**:
  - Producer band (``slot < P``): immediately streams ``G2(win 1)`` -> ``G2(win 2)``
    with per-tile ``HRDY`` acquire, then immediately joins Consumer/Comm work
    (``E(W-1) -> E(0..W-2) -> R -> [G_raw | tail]``) with zero idle CUs.
  - Consumer band (``slot >= P``): as soon as ``WIN_READY[0]`` arrives, executes
    ``E(0)`` (peer-rotated ksum + wire encode -> ONE contiguous MORI CCO SDMA RS
    put per peer on dedicated queue ``Q_RS[0]``), then ``E(1) -> RS(1)``, ``R(0)``
    (-> ``AR(0)`` in ``ar`` mode), ``R(1)`` (-> ``AR(1)``), ``E(2) -> RS(2)``,
    ``[G_raw(0..1)]``, ``R(2)`` (-> ``AR(2)``), ``[G_raw(2) | tail_norm]``.
- **Device-resident synchronization**:
  2-page device-cleared control buffer (zero host memset), 31-bit wrap-safe
  per-CTA monotonic launch epochs, dedicated per-(window, phase) MORI queues
  ``0..7`` (at most 1 put per ``(peer, queue)`` per launch -> zero ``take_turn``
  spinlocks), and 2 s watchdog setting sticky ``C_ERR``.
"""

from __future__ import annotations

import functools
import hashlib
import os
import struct
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..communication_ops_utils import fence_acquire
from ..kernels_common import ceildiv
from .bigm_v2_frontend import AG_CTRL_WORDS
from .bigm_v2_gemm import (
    AUX_NONE,
    AUX_SC1_NT,
    CTRL_CUR_STRIDE,
    DEFAULT_GRID_OCC2,
    DROP_OFF,
    THREADS_PER_CTA,
    TILE_M,
    XCD_COUNT,
    BigMV2LdsLayout,
    _lds_ld_i64,
    _lds_st_i64,
    build_bigm_v2_producers,
    default_d_windows,
    g_ld_agent_acq,
    g_st_agent_rel,
    hw_xcc_id,
    opaque_tid,
    s8_row_stride,
)
from .bigm_v2_wire import (
    VALID_WIRE_FMTS,
    decode_wire_blk,
    encode_wire_blk,
    wire_row_bytes,
)
from .common import (
    AUX_SC1,
    AUX_SYS,
    MAX_TP,
    V2I,
    V4I,
    alive,
    amax,
    before,
    bf16x8_to_f32,
    bld,
    bst,
    e8_scale,
    f32_bits_add,
    f32_bits_max,
    fp8x4_pack,
    fp8x4_unpack,
    g_add_agent,
    g_ld_sys,
    g_or_agent,
    g_st_sys,
    i32,
    lds_ld_i32,
    lds_st,
    now,
    pack_bf16x8,
    rsrc,
    uni,
    uni64,
    wait_lgkm0,
    wait_vm,
    wave_red,
)

__all__ = [
    "BIGM_V2_NQ",
    "DEFAULT_PRODUCER_SLOTS",
    "Q_AR",
    "Q_RS",
    "Q_TQ",
    "Q_TQS",
    "Q_XQ",
    "Q_XS",
    "BigMV2FusedCtrlLayout",
    "compile_bigm_v2_kernel",
]

# Dedicated MORI SDMA queues per peer (NQ = 8):
#   0, 2, 4: RS windows (all modes)
#   1, 3, 5: AR windows (tailq == 3)
#   1, 3:    fused tail gather q/qs (tailq == 1, mutually exclusive with tailq == 3)
#   6, 7:    input AG x_q/x_scale (dedicated; disjoint from RS, AR, and tail!)
# Every (peer, queue) sees at most 1 put per launch -> zero take_turn spinlocks!
BIGM_V2_NQ = 8
Q_RS = (0, 2, 4)
Q_AR = (1, 3, 5)
Q_TQ = 1
Q_TQS = 3
Q_XQ = 6
Q_XS = 7

DEFAULT_PRODUCER_SLOTS = (
    40  # out of 64 resident slots/XCD (24 consumer slots/XCD = 192 WGs)
)
GR_MAX_BLOCKS = 256  # gather_rows per-CTA monotonic epoch slots

ERR_WIN_WAIT_TIMEOUT = 4
ERR_SDMA_WAIT_TIMEOUT = 8


@dataclass(frozen=True)
class BigMV2FusedCtrlLayout:
    """2-page device-cleared control layout + persistent tail (epochs, watchdog, ag/gr)."""

    num_windows: int
    max_tiles: int
    grid: int = DEFAULT_GRID_OCC2

    # ---- Per-page words (duck-types BigMV2CtrlLayout for build_bigm_v2_producers) ----
    @property
    def p1_wgs_done(self) -> int:
        return 0

    @property
    def err(self) -> int:
        return 1

    @property
    def win_ready_base(self) -> int:
        return 32  # [32 + w] for w in 0..W-1

    @property
    def own_y_ready_base(self) -> int:
        return 64  # [64 + w] for w in 0..W-1

    @property
    def red_wins_done(self) -> int:
        return 96

    @property
    def p1_cur_base(self) -> int:
        return 128  # [128 + 32 * xcd]

    def g2_cur_base(self, win: int) -> int:
        assert win >= 1
        return (
            self.p1_cur_base
            + XCD_COUNT * CTRL_CUR_STRIDE
            + (win - 1) * XCD_COUNT * CTRL_CUR_STRIDE
        )

    @property
    def _after_g2_cur(self) -> int:
        return self.p1_cur_base + self.num_windows * XCD_COUNT * CTRL_CUR_STRIDE

    def enc_claim(self, win: int, peer: int) -> int:
        return self._after_g2_cur + (win * MAX_TP + peer) * CTRL_CUR_STRIDE

    def enc_done(self, win: int, peer: int) -> int:
        base = self._after_g2_cur + (self.num_windows * MAX_TP) * CTRL_CUR_STRIDE
        return base + (win * MAX_TP + peer) * CTRL_CUR_STRIDE

    def red_claim(self, win: int) -> int:
        base = self._after_g2_cur + 2 * (self.num_windows * MAX_TP) * CTRL_CUR_STRIDE
        return base + win * CTRL_CUR_STRIDE

    def red_done(self, win: int) -> int:
        base = (
            self._after_g2_cur
            + (2 * self.num_windows * MAX_TP + self.num_windows) * CTRL_CUR_STRIDE
        )
        return base + win * CTRL_CUR_STRIDE

    def graw_claim(self, win: int) -> int:
        base = (
            self._after_g2_cur
            + (2 * self.num_windows * MAX_TP + 2 * self.num_windows) * CTRL_CUR_STRIDE
        )
        return base + win * CTRL_CUR_STRIDE

    @property
    def tail_claim(self) -> int:
        return (
            self._after_g2_cur
            + (2 * self.num_windows * MAX_TP + 3 * self.num_windows) * CTRL_CUR_STRIDE
        )

    @property
    def tail_done(self) -> int:
        return self.tail_claim + CTRL_CUR_STRIDE

    @property
    def hrdy_base(self) -> int:
        return (
            ceildiv(self.tail_done + CTRL_CUR_STRIDE, CTRL_CUR_STRIDE) * CTRL_CUR_STRIDE
        )

    @property
    def page_words(self) -> int:
        # Multiple of 64 words (256 B) for clean V4I cooperative zeroing across 512 WGs
        return ceildiv(self.hrdy_base + self.max_tiles, 64) * 64

    # ---- Persistent tail (never zeroed per launch; zeroed at __init__ and reset()) ----
    @property
    def c_err(self) -> int:
        return 2 * self.page_words

    @property
    def c_epb(self) -> int:
        return self.c_err + CTRL_CUR_STRIDE

    @property
    def c_ag_ctrl(self) -> int:
        return self.c_epb + self.grid

    @property
    def c_gr_ent(self) -> int:
        return (
            ceildiv(self.c_ag_ctrl + AG_CTRL_WORDS, CTRL_CUR_STRIDE) * CTRL_CUR_STRIDE
        )

    @property
    def c_gr_go(self) -> int:
        return self.c_gr_ent + CTRL_CUR_STRIDE

    @property
    def c_gr_ext(self) -> int:
        return self.c_gr_go + CTRL_CUR_STRIDE

    @property
    def c_gr_rdy(self) -> int:
        return self.c_gr_ext + CTRL_CUR_STRIDE

    @property
    def c_gr_epb(self) -> int:
        return self.c_gr_rdy + CTRL_CUR_STRIDE

    @property
    def total_words(self) -> int:
        return ceildiv(self.c_gr_epb + GR_MAX_BLOCKS, 64) * 64


def _src_digest() -> str:
    h = hashlib.sha1(usedforsecurity=False)
    here = os.path.dirname(os.path.abspath(__file__))
    for fname in (
        "bigm_v2_kernel.py",
        "bigm_v2_gemm.py",
        "bigm_v2_wire.py",
        "common.py",
    ):
        with open(os.path.join(here, fname), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:8]


def _fb(v: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:x}"


@functools.cache
def compile_bigm_v2_kernel(
    *,
    model_dim: int,
    inter_dim: int,
    num_experts: int,
    topk: int,
    tp: int,
    windows: tuple[int, ...] | None = None,
    a_dtype: str = "fp8",
    h_dtype: str = "fp4",
    rs_fmt: str = "fp8",
    ar_fmt: str = "fp8",
    act: str = "silu",
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    tailq: int = 0,
    eps: float = 1e-6,
    gemma: bool = True,
    sh8: bool = False,
    input_ag: bool = False,
    producer_slots: int = DEFAULT_PRODUCER_SLOTS,
    max_tiles: int = 32768,
    grid: int = DEFAULT_GRID_OCC2,
    dev: int = 0,
):
    """Compile the persistent ``512 x 256`` (``occ=2``) fused compute + SDMA comm kernel.

    ``tailq`` modes (matching ``MegaMoeTPBigM.tailq``):
      - ``0``: ``ag_rs`` plain (MoE output ``[m, D]`` BF16)
      - ``1``: ``ag_rs`` with fused residual-add + (Gemma)RMSNorm + FP8 quant + TP gather
      - ``2``: ``ag_rs`` with local fused tail (own ``q / qs`` rows only, no gather)
      - ``3``: ``ar`` (RS + 2nd-hop AR output gather -> bit-identical ``[T, D]`` BF16)
    """
    del dev
    if not (1 <= tp <= MAX_TP):
        raise ValueError(f"tp={tp} out of range 1..{MAX_TP}")
    if tailq not in (0, 1, 2, 3):
        raise ValueError(f"tailq={tailq} must be in 0..3")
    if rs_fmt not in VALID_WIRE_FMTS:
        raise ValueError(f"rs_fmt={rs_fmt!r} not in {VALID_WIRE_FMTS}")
    if ar_fmt not in VALID_WIRE_FMTS:
        raise ValueError(f"ar_fmt={ar_fmt!r} not in {VALID_WIRE_FMTS}")

    wins = (
        default_d_windows(model_dim, early_first=(tailq == 3 and h_dtype == "fp8"))
        if windows is None
        else tuple(int(w) for w in windows)
    )
    n_wins = len(wins)
    if not (1 <= n_wins <= 3):
        raise ValueError(f"windows={wins} must have 1..3 windows")

    slots_per_xcd = grid // XCD_COUNT
    if grid % XCD_COUNT != 0 or slots_per_xcd < 2:
        raise ValueError(f"grid={grid} must be a multiple of {XCD_COUNT} (>= 16)")
    p_slots = max(1, min(int(producer_slots), slots_per_xcd - 1))

    lds_layout = BigMV2LdsLayout(
        model_dim=model_dim,
        inter_dim=inter_dim,
        max_d_win=max(wins),
        a_dtype=a_dtype,
        h_dtype=h_dtype,
    )
    ctrl_layout = BigMV2FusedCtrlLayout(
        num_windows=n_wins, max_tiles=max_tiles, grid=grid
    )
    prods = build_bigm_v2_producers(
        model_dim=model_dim,
        inter_dim=inter_dim,
        topk=topk,
        windows=wins,
        a_dtype=a_dtype,
        h_dtype=h_dtype,
        act=act,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        ctrl_layout=ctrl_layout,
        lds_layout=lds_layout,
        p8_last_win_nt=False,
        sh8=sh8,
    )
    claim_xcd_tile = prods["claim_xcd_tile"]
    wait_tile_hrdy = prods["wait_tile_hrdy"]
    g1_tile = prods["g1_tile"]
    g2_wins = prods["g2_wins"]
    g1_tile_w8 = prods["g1_tile_w8"]
    g2_wins_w8 = prods["g2_wins_w8"]

    is_ar = tailq == 3
    has_tail = tailq in (1, 2)
    tail_gather = tailq == 1
    ne = int(num_experts)
    sh_expert_id = ne - 1

    # Cumulative wire row bytes per window (runtime offset = m * tp * prefix_rb[w])
    rs_rbs = tuple(wire_row_bytes(w, rs_fmt) for w in wins)
    ar_rbs = tuple(wire_row_bytes(w, ar_fmt) for w in wins)
    rs_prefix = tuple(sum(rs_rbs[:i]) for i in range(n_wins))
    ar_prefix = tuple(sum(ar_rbs[:i]) for i in range(n_wins))
    win_col_offs = tuple(sum(wins[:i]) for i in range(n_wins))

    # Dedicated input-AG MORI queues (disjoint from Q_RS, Q_AR, and Q_TQ/Q_TQS!)
    q_xq = Q_XQ
    q_xs = Q_XS

    # Active MORI queues used by this launch variant (for consumed[cpar^1] advance)
    used_queues: set[int] = set()
    if tp > 1:
        if input_ag:
            used_queues.add(q_xq)
            used_queues.add(q_xs)
        for w_i in range(n_wins):
            used_queues.add(Q_RS[w_i])
            if is_ar:
                used_queues.add(Q_AR[w_i])
        if tail_gather:
            used_queues.add(Q_TQ)
            used_queues.add(Q_TQS)

    # Link MORI CCO SDMA device functions when tp > 1
    put_ptr = None
    sig_slot = None
    if tp > 1:
        from flydsl.compiler.extern_link import link_extern
        from flydsl.expr.extern import ffi

        from ....communication import sdma_bitcode

        bc = sdma_bitcode()
        put_ptr = link_extern(
            ffi(
                "cco_sdma_put_ptr_rsig__thread",
                ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
                "int32",
            ),
            bitcode_path=bc,
        )
        sig_slot = link_extern(
            ffi("cco_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"),
            bitcode_path=bc,
        )

    Shared = fx.struct(
        type(
            "Shared",
            (),
            {
                "__annotations__": {
                    "raw": fx.Array[fx.Uint8, lds_layout.total_bytes, 16]
                }
            },
        )
    )

    OFF_CLAIM = lds_layout.off_claim
    OFF_ARGS = lds_layout.off_args
    PAGE_WORDS = ctrl_layout.page_words

    trace_ptr = int(os.environ.get("AITER_BIGM_V2_TRACE_PTR", "0"))
    win_s = "x".join(str(w) for w in wins)
    lim_s = "inf" if swiglu_limit is None else _fb(swiglu_limit)
    situ_s = f"_b{_fb(situ_beta)}_{_fb(situ_linear_beta)}" if act == "situv2" else ""
    tail_s = f"_e{_fb(eps)}{'_g' if gemma else '_r'}" if has_tail else ""
    kname = (
        f"bigm_v2_fused_d{model_dim}_i{inter_dim}_e{ne}_k{topk}_tp{tp}"
        f"_w{win_s}_{a_dtype}_{h_dtype}_rs{rs_fmt}"
        + (f"_ar{ar_fmt}" if is_ar else "")
        + f"_{act}_{lim_s}{situ_s}_t{tailq}{tail_s}"
        + ("_sh8" if sh8 else "")
        + ("_iag" if (input_ag and tp > 1) else "")
        + f"_p{p_slots}_g{grid}"
        + ("_tr" if trace_ptr else "")
        + f"_{_src_digest()}"
    )

    @flyc.kernel(name=kname, known_block_size=[THREADS_PER_CTA, 1, 1])
    def kernel(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        w1: fx.Int64,
        w1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        w1h: fx.Int64,
        w1hs: fx.Int64,
        w2h: fx.Int64,
        w2hs: fx.Int64,
        topk_ids: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        h_q: fx.Int64,
        h_ss: fx.Int64,
        p8_ptrs: fx.Int64,
        s8_ptrs: fx.Int64,
        ybuf: fx.Int64,
        yout: fx.Int64,
        res_in: fx.Int64,
        res_out: fx.Int64,
        norm_w: fx.Int64,
        ss_part: fx.Int64,
        own_base: fx.Int64,
        pbases: fx.Int64,
        dc: fx.Int64,
        consumed: fx.Int64,
        offs: fx.Int64,
        ctrl: fx.Int64,
        rank: fx.Int32,
        m: fx.Int32,
    ):
        st = fx.SharedAllocator().allocate(Shared).peek()
        L = fx.Int32(fx.ptrtoint(st.raw.ptr))
        tid0 = i32(gpu.thread_id("x"))
        bid0 = i32(gpu.block_id("x"))

        # Park all kernel arguments in LDS once so SGPRs/VGPRs stay completely dead across phases
        if tid0 == i32(0):
            ep0 = g_ld_sys(
                ctrl + fx.Int64((i32(ctrl_layout.c_epb) + bid0) * i32(4))
            ) + i32(1)
            cpar0 = (ep0 - i32(1)) & i32(1)
            ctrl_cur0 = ctrl + fx.Int64(cpar0 * i32(PAGE_WORDS) * i32(4))
            err_ptr0 = ctrl + fx.Int64(ctrl_layout.c_err * 4)
            n_tiles0 = (
                i32(bld(rsrc(num_valid_ids, 8), 0, 0, T.i32, AUX_SC1)) + i32(TILE_M - 1)
            ).shrui(i32(6))
            tokens0 = m * i32(tp)
            _lds_st_i64(L, OFF_ARGS + 0 * 8, x_q)
            _lds_st_i64(L, OFF_ARGS + 1 * 8, x_scale)
            _lds_st_i64(L, OFF_ARGS + 2 * 8, w1)
            _lds_st_i64(L, OFF_ARGS + 3 * 8, w1_scale)
            _lds_st_i64(L, OFF_ARGS + 4 * 8, w2)
            _lds_st_i64(L, OFF_ARGS + 5 * 8, w2_scale)
            _lds_st_i64(L, OFF_ARGS + 6 * 8, sorted_ids)
            _lds_st_i64(L, OFF_ARGS + 7 * 8, sorted_weights)
            _lds_st_i64(L, OFF_ARGS + 8 * 8, sorted_expert_ids)
            _lds_st_i64(L, OFF_ARGS + 9 * 8, h_q)
            _lds_st_i64(L, OFF_ARGS + 10 * 8, h_ss)
            _lds_st_i64(L, OFF_ARGS + 11 * 8, p8_ptrs)
            _lds_st_i64(L, OFF_ARGS + 12 * 8, s8_ptrs)
            _lds_st_i64(L, OFF_ARGS + 13 * 8, ctrl_cur0)
            lds_st(L, OFF_ARGS + 14 * 8, tokens0)
            lds_st(L, OFF_ARGS + 14 * 8 + 4, n_tiles0)
            lds_st(L, OFF_ARGS + 15 * 8, hw_xcc_id() & i32(7))
            lds_st(L, OFF_ARGS + 15 * 8 + 4, m)
            _lds_st_i64(L, OFF_ARGS + 18 * 8, topk_ids)
            _lds_st_i64(L, OFF_ARGS + 19 * 8, ybuf)
            _lds_st_i64(L, OFF_ARGS + 20 * 8, yout)
            _lds_st_i64(L, OFF_ARGS + 21 * 8, pbases)
            _lds_st_i64(L, OFF_ARGS + 22 * 8, dc)
            _lds_st_i64(L, OFF_ARGS + 23 * 8, consumed)
            _lds_st_i64(L, OFF_ARGS + 24 * 8, own_base)
            _lds_st_i64(L, OFF_ARGS + 25 * 8, offs)
            lds_st(L, OFF_ARGS + 26 * 8, rank)
            lds_st(L, OFF_ARGS + 26 * 8 + 4, cpar0)
            _lds_st_i64(L, OFF_ARGS + 27 * 8, err_ptr0)
            _lds_st_i64(L, OFF_ARGS + 28 * 8, ctrl)
            _lds_st_i64(L, OFF_ARGS + 29 * 8, res_in)
            _lds_st_i64(L, OFF_ARGS + 30 * 8, res_out)
            _lds_st_i64(L, OFF_ARGS + 31 * 8, norm_w)
            _lds_st_i64(L, OFF_ARGS + 32 * 8, ss_part)
            _lds_st_i64(L, OFF_ARGS + 33 * 8, w1h)
            _lds_st_i64(L, OFF_ARGS + 34 * 8, w1hs)
            _lds_st_i64(L, OFF_ARGS + 35 * 8, w2h)
            _lds_st_i64(L, OFF_ARGS + 36 * 8, w2hs)
            lds_st(L, OFF_ARGS + 37 * 8, ep0)
        wait_lgkm0()
        gpu.barrier()

        def arg_p64(idx: int) -> fx.Int64:
            return _lds_ld_i64(L, OFF_ARGS + idx * 8)

        def arg_i32(slot_idx: int, hi: bool = False) -> fx.Int32:
            return uni(lds_ld_i32(L, OFF_ARGS + slot_idx * 8 + (4 if hi else 0)))

        def arg_tokens() -> fx.Int32:
            return arg_i32(14, False)

        def arg_ntiles() -> fx.Int32:
            return arg_i32(14, True)

        def arg_xcd() -> fx.Int32:
            return arg_i32(15, False)

        def arg_m() -> fx.Int32:
            return arg_i32(15, True)

        def arg_rank() -> fx.Int32:
            return arg_i32(26, False)

        def arg_cpar() -> fx.Int32:
            return arg_i32(26, True)

        def arg_ep() -> fx.Int32:
            return arg_i32(37, False)

        def load_tbl64(tbl_ptr: fx.Int64, idx_i32: fx.Int32, n_ent: int) -> fx.Int64:
            tbl = rsrc(tbl_ptr, n_ent * 8)
            lo = i32(bld(tbl, idx_i32 * i32(8), 0, T.i32))
            hi = i32(bld(tbl, idx_i32 * i32(8) + i32(4), 0, T.i32))
            return uni64(
                (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
            )

        def region_off(reg_idx: int) -> fx.Int64:
            return load_tbl64(arg_p64(25), i32(reg_idx), 8)

        def peer_base(p_i32: fx.Int32) -> fx.Int64:
            return load_tbl64(arg_p64(21), p_i32, tp)

        def peer_base_lane(p_i32: fx.Int32) -> fx.Int64:
            """Per-lane peer arena base (no readfirstlane) for parallel multi-peer SDMA puts."""
            rpb = rsrc(arg_p64(21), tp * 8)
            return fx.Int64(bld(rpb, p_i32 * i32(8), 0, T.i64))

        def cache_win_ptrs(win_idx: int) -> None:
            t_c = opaque_tid()
            if uni(t_c.shrui(i32(6))) == i32(0):
                if (t_c & i32(63)) == i32(0):
                    _lds_st_i64(
                        L,
                        OFF_ARGS + 16 * 8,
                        load_tbl64(arg_p64(11), i32(win_idx), n_wins),
                    )
                    _lds_st_i64(
                        L,
                        OFF_ARGS + 17 * 8,
                        load_tbl64(arg_p64(12), i32(win_idx), n_wins),
                    )
                wait_lgkm0()
            gpu.barrier()

        @flyc.jit
        def wait_ctrl_ge(word_idx: int, target: fx.Int32):
            t_w = opaque_tid()
            if uni(t_w.shrui(i32(6))) == i32(0):  # noqa: SIM102
                if (t_w & i32(63)) == i32(0):
                    addr = arg_p64(13) + fx.Int64(word_idx * 4)
                    cur = g_ld_agent_acq(addr)
                    if cur < target:
                        t0 = now()
                        while (cur < target) & alive(t0):
                            rocdl.s_sleep(1)
                            cur = g_ld_agent_acq(addr)
                        if cur < target:
                            g_or_agent(arg_p64(27), i32(ERR_WIN_WAIT_TIMEOUT))
            rocdl.sched_barrier(0)
            gpu.barrier()
            rocdl.sched_barrier(0)

        @flyc.jit
        def claim_word(word_idx_i32: fx.Int32) -> fx.Int32:
            t_c = opaque_tid()
            rocdl.sched_barrier(0)
            gpu.barrier()
            rocdl.sched_barrier(0)
            if uni(t_c.shrui(i32(6))) == i32(0):
                if (t_c & i32(63)) == i32(0):
                    v = g_add_agent(
                        arg_p64(13) + fx.Int64(word_idx_i32 * i32(4)), i32(1)
                    )
                    lds_st(L, OFF_CLAIM, v)
                wait_lgkm0()
            rocdl.sched_barrier(0)
            gpu.barrier()
            rocdl.sched_barrier(0)
            return uni(lds_ld_i32(L, OFF_CLAIM))

        @flyc.jit
        def wait_sdma_q(q_idx: int):
            if const_expr(tp > 1):
                t_w = opaque_tid()
                if uni(t_w.shrui(i32(6))) == i32(0):
                    lane_w = t_w & i32(63)
                    rk = arg_rank()
                    if lane_w < i32(tp):  # noqa: SIM102
                        if lane_w != rk:
                            dc_p = arg_p64(22)
                            rcons = rsrc(arg_p64(23), 2 * tp * BIGM_V2_NQ * 4)
                            sb = i32(
                                bld(
                                    rcons,
                                    (
                                        arg_cpar() * i32(tp * BIGM_V2_NQ)
                                        + lane_w * i32(BIGM_V2_NQ)
                                        + i32(q_idx)
                                    )
                                    * i32(4),
                                    0,
                                    T.i32,
                                    AUX_SYS,
                                )
                            )
                            tgt = sb + i32(1)
                            slot_a = fx.Int64(sig_slot(dc_p, lane_w, i32(q_idx)))
                            cur = g_ld_sys(slot_a)
                            t0 = now()
                            while before(cur, tgt) & alive(t0):
                                rocdl.s_sleep(2)
                                cur = g_ld_sys(slot_a)
                            if before(cur, tgt):
                                g_or_agent(arg_p64(27), i32(ERR_SDMA_WAIT_TIMEOUT))
                rocdl.sched_barrier(0)
                gpu.barrier()
                rocdl.sched_barrier(0)

        # ---- E(w): weighted ksum from P8+S8(w) + wire encode + per-peer MORI SDMA RS put ----

        def make_e_win(w_idx: int):
            d_win = wins[w_idx]
            col_off = win_col_offs[w_idx]
            s8_str = s8_row_stride(d_win)
            rb_w = rs_rbs[w_idx]
            pref_rb = rs_prefix[w_idx]
            n_blk = d_win // 512
            has_half = (d_win % 512) == 256
            pipe = min(4, topk)
            q_rs_w = Q_RS[w_idx]

            @flyc.jit
            def run_e_win():
                tid = opaque_tid()
                lane = tid & i32(63)
                w_id = uni(tid.shrui(i32(6)))
                m_loc = arg_m()
                rk = arg_rank()
                cpar = arg_cpar()
                own_b = arg_p64(24)
                p8_w_ptr = load_tbl64(arg_p64(11), i32(w_idx), n_wins)
                s8_w_ptr = load_tbl64(arg_p64(12), i32(w_idx), n_wins)
                ids_ptr = arg_p64(18)
                ybuf_ptr = arg_p64(19)
                rs_send_off = region_off(0)
                rs_recv_off = (cpar == i32(0)).select(region_off(1), region_off(2))
                win_rs_base = fx.Int64(m_loc) * fx.Int64(tp * pref_rb)
                peer_slice_b = fx.Int64(m_loc) * fx.Int64(rb_w)

                # CTA-level claiming (4 waves x 4 rows = 16 rows/chunk for m>=512, else 4 rows)
                use16 = m_loc >= i32(512)
                rpc = uni(use16.select(i32(16), i32(4)))
                n_chunks = uni(
                    use16.select(
                        (m_loc + i32(15)).shrui(i32(4)),
                        (m_loc + i32(3)).shrui(i32(2)),
                    )
                )

                rybuf = rsrc(ybuf_ptr, fx.Int64(m_loc) * fx.Int64(model_dim * 2))

                # Peer-rotated order: remote peers FIRST (zero incast, launches RS early!), own LAST
                for p_step in range_constexpr(tp):
                    p = (rk + i32(1 + p_step)) % i32(tp)
                    is_own = p == rk
                    claim_w = i32(ctrl_layout.enc_claim(w_idx, 0)) + p * i32(
                        CTRL_CUR_STRIDE
                    )
                    done_w = i32(ctrl_layout.enc_done(w_idx, 0)) + p * i32(
                        CTRL_CUR_STRIDE
                    )

                    p_tok_base = p * m_loc
                    p8_p_ptr = p8_w_ptr + fx.Int64(p_tok_base) * fx.Int64(topk * d_win)
                    s8_p_ptr = s8_w_ptr + fx.Int64(p_tok_base) * fx.Int64(topk * s8_str)
                    rp8_p = rsrc(p8_p_ptr, fx.Int64(m_loc) * fx.Int64(topk * d_win))
                    rs8_p = rsrc(s8_p_ptr, fx.Int64(m_loc) * fx.Int64(topk * s8_str))
                    rids_p = rsrc(
                        ids_ptr + fx.Int64(p_tok_base) * fx.Int64(topk * 4),
                        fx.Int64(m_loc) * fx.Int64(topk * 4),
                    )
                    src_p_ptr = (
                        own_b + rs_send_off + win_rs_base + fx.Int64(p) * peer_slice_b
                    )
                    r_rs_p = rsrc(src_p_ptr, peer_slice_b)

                    c_done = i32(0)
                    e_act = i32(1)
                    while e_act != i32(0):
                        ch = claim_word(claim_w)
                        if ch >= n_chunks:
                            e_act = i32(0)
                        else:
                            r_base = ch * rpc
                            for r_off_ in range(i32(0), rpc, i32(4)):
                                r = r_base + i32(r_off_) + w_id
                                if r < m_loc:
                                    l_k = fx.min(lane, i32(topk - 1))
                                    eid_k = i32(
                                        bld(
                                            rids_p,
                                            (r * i32(topk) + l_k) * i32(4),
                                            0,
                                            T.i32,
                                            AUX_SC1,
                                        )
                                    )
                                    vmask = fx.Int64(
                                        rocdl.ballot(
                                            T.i64,
                                            (lane < i32(topk))
                                            & (eid_k >= i32(0))
                                            & (eid_k < i32(ne)),
                                        )
                                    )

                                    def _ksum_encode_blk(
                                        blk_i: int,
                                        half_256: bool,
                                        _r=r,
                                        _vmask=vmask,
                                        _rp8=rp8_p,
                                        _rs8=rs8_p,
                                        _is_own=is_own,
                                        _r_rs=r_rs_p,
                                    ):
                                        lane_c = (
                                            (lane & i32(31))
                                            if const_expr(half_256)
                                            else lane
                                        )

                                        def _ld_slot(s_i: int):
                                            v_s = (
                                                (_vmask >> fx.Int64(s_i)) & fx.Int64(1)
                                            ) != fx.Int64(0)
                                            rt_i = _r * i32(topk) + i32(s_i)
                                            po = v_s.select(
                                                rt_i * i32(d_win)
                                                + i32(blk_i * 512)
                                                + lane_c * i32(8),
                                                i32(DROP_OFF),
                                            )
                                            so = v_s.select(
                                                rt_i * i32(s8_str)
                                                + i32(blk_i * 16)
                                                + lane_c.shrui(i32(4)) * i32(4),
                                                i32(DROP_OFF),
                                            )
                                            return (
                                                v_s,
                                                bld(_rp8, po, 0, V2I, AUX_SC1_NT),
                                                i32(
                                                    bld(_rs8, so, 0, T.i32, AUX_SC1_NT)
                                                ),
                                            )

                                        ring = [_ld_slot(s_i) for s_i in range(pipe)]
                                        acc = [fx.Float32(0.0)] * 8
                                        b_sh = ((lane_c.shrui(i32(2))) & i32(3)) * i32(
                                            8
                                        )
                                        for s_i in range_constexpr(topk):
                                            if const_expr(s_i + pipe < topk):
                                                ring.append(_ld_slot(s_i + pipe))
                                            v_s, dv, sw = ring[s_i]
                                            sc = e8_scale(sw.shrui(b_sh))
                                            dv_v = fx.Vector(dv)
                                            f8 = fp8x4_unpack(
                                                i32(dv_v[0]), sc
                                            ) + fp8x4_unpack(i32(dv_v[1]), sc)
                                            acc = [
                                                v_s.select(acc[u] + f8[u], acc[u])
                                                for u in range_constexpr(8)
                                            ]

                                        if _is_own:
                                            yb = pack_bf16x8(acc)
                                            y_off = (
                                                _r * i32(model_dim)
                                                + i32(col_off + blk_i * 512)
                                            ) * i32(2) + lane_c * i32(16)
                                            if const_expr(half_256):
                                                if lane < i32(32):
                                                    bst(yb, rybuf, y_off, 0, AUX_SC1)
                                            else:
                                                bst(yb, rybuf, y_off, 0, AUX_SC1)
                                        else:
                                            encode_wire_blk(
                                                acc,
                                                lane,
                                                _r_rs,
                                                _r * i32(rb_w),
                                                blk_i,
                                                d_win,
                                                rs_fmt,
                                                AUX_SYS,
                                                half_256=half_256,
                                            )

                                    for blk_i in range_constexpr(n_blk):
                                        _ksum_encode_blk(blk_i, False)
                                    if const_expr(has_half):
                                        _ksum_encode_blk(n_blk, True)

                            c_done = c_done + i32(1)

                    if c_done > i32(0):
                        wait_vm(0)
                        gpu.barrier()
                        if w_id == i32(0):  # noqa: SIM102
                            if lane == i32(0):
                                prev = g_add_agent(
                                    arg_p64(13) + fx.Int64(done_w * i32(4)), c_done
                                )
                                if prev + c_done == n_chunks:
                                    if is_own:
                                        g_st_agent_rel(
                                            arg_p64(13)
                                            + fx.Int64(
                                                (ctrl_layout.own_y_ready_base + w_idx)
                                                * 4
                                            ),
                                            i32(1),
                                        )
                                    elif const_expr(tp > 1):
                                        dst_p = (
                                            peer_base(p)
                                            + rs_recv_off
                                            + win_rs_base
                                            + fx.Int64(rk) * peer_slice_b
                                        )
                                        put_ptr(
                                            arg_p64(22),
                                            p,
                                            dst_p,
                                            src_p_ptr,
                                            peer_slice_b,
                                            i32(q_rs_w),
                                        )

            return run_e_win

        # ---- R(w): RS reduce -> yout (+ direct CU P2P AR fanout, or tail res_out + ss_part) ----

        def make_r_win(w_idx: int):
            d_win = wins[w_idx]
            col_off = win_col_offs[w_idx]
            rb_w = rs_rbs[w_idx]
            pref_rb = rs_prefix[w_idx]
            ar_rb_w = ar_rbs[w_idx]
            ar_pref_rb = ar_prefix[w_idx]
            n_blk = d_win // 512
            has_half = (d_win % 512) == 256
            q_rs_w = Q_RS[w_idx]
            q_ar_w = Q_AR[w_idx]

            @flyc.jit
            def run_r_win():
                wait_ctrl_ge(ctrl_layout.own_y_ready_base + w_idx, i32(1))
                wait_sdma_q(q_rs_w)

                tid = opaque_tid()
                lane = tid & i32(63)
                w_id = uni(tid.shrui(i32(6)))
                m_loc = arg_m()
                rk = arg_rank()
                cpar = arg_cpar()
                own_b = arg_p64(24)

                rs_recv_off = (cpar == i32(0)).select(region_off(1), region_off(2))
                win_rs_base = (
                    own_b + rs_recv_off + fx.Int64(m_loc) * fx.Int64(tp * pref_rb)
                )
                peer_slice_b = fx.Int64(m_loc) * fx.Int64(rb_w)
                r_rs_srcs = [
                    rsrc(
                        win_rs_base + fx.Int64(src) * peer_slice_b,
                        peer_slice_b,
                    )
                    for src in range(tp)
                ]
                rybuf = rsrc(arg_p64(19), fx.Int64(m_loc) * fx.Int64(model_dim * 2))
                ryout = rsrc(
                    arg_p64(20),
                    fx.Int64(m_loc * (tp if is_ar else 1)) * fx.Int64(model_dim * 2),
                )

                if const_expr(is_ar and tp > 1):
                    ar_send_off = region_off(3)
                    ar_recv_off = (cpar == i32(0)).select(region_off(4), region_off(5))
                    ar_slice_b = fx.Int64(m_loc) * fx.Int64(ar_rb_w)
                    ar_src_ptr = (
                        own_b + ar_send_off + fx.Int64(m_loc) * fx.Int64(ar_pref_rb)
                    )
                    r_ar_send = rsrc(ar_src_ptr, ar_slice_b)
                if const_expr(has_tail):
                    r_rin = rsrc(arg_p64(29), fx.Int64(m_loc) * fx.Int64(model_dim * 2))
                    r_rout = rsrc(
                        arg_p64(30), fx.Int64(m_loc) * fx.Int64(model_dim * 2)
                    )
                    r_ss = rsrc(arg_p64(32), fx.Int64(m_loc * n_wins) * fx.Int64(4))

                use16 = m_loc >= i32(512)
                rpc = uni(use16.select(i32(16), i32(4)))
                n_chunks = uni(
                    use16.select(
                        (m_loc + i32(15)).shrui(i32(4)),
                        (m_loc + i32(3)).shrui(i32(2)),
                    )
                )
                c_done = i32(0)

                r_act = i32(1)
                while r_act != i32(0):
                    ch = claim_word(i32(ctrl_layout.red_claim(w_idx)))
                    if ch >= n_chunks:
                        r_act = i32(0)
                    else:
                        r_base = ch * rpc
                        for r_off_ in range(i32(0), rpc, i32(4)):
                            r = r_base + i32(r_off_) + w_id
                            if r < m_loc:
                                row_ss = fx.Float32(0.0)

                                def _reduce_blk(
                                    blk_i: int, half_256: bool, cur_ss, _r=r
                                ):
                                    lane_c = (
                                        (lane & i32(31))
                                        if const_expr(half_256)
                                        else lane
                                    )
                                    col_b_off = i32(col_off + blk_i * 512) * i32(
                                        2
                                    ) + lane_c * i32(16)
                                    own_off = _r * i32(model_dim * 2) + col_b_off
                                    acc = bf16x8_to_f32(
                                        bld(rybuf, own_off, 0, V4I, AUX_SC1)
                                    )
                                    for src_i in range_constexpr(tp):
                                        if i32(src_i) != rk:
                                            pv = decode_wire_blk(
                                                lane,
                                                r_rs_srcs[src_i],
                                                _r * i32(rb_w),
                                                blk_i,
                                                d_win,
                                                rs_fmt,
                                                AUX_SYS | 2,
                                                half_256=half_256,
                                            )
                                            acc = [
                                                acc[u] + pv[u]
                                                for u in range_constexpr(8)
                                            ]

                                    if const_expr(is_ar):
                                        if const_expr(tp > 1):
                                            rt_v = encode_wire_blk(
                                                acc,
                                                lane,
                                                r_ar_send,
                                                _r * i32(ar_rb_w),
                                                blk_i,
                                                d_win,
                                                ar_fmt,
                                                AUX_SYS,
                                                half_256=half_256,
                                                return_rt=True,
                                            )
                                            yb = pack_bf16x8(rt_v)
                                        else:
                                            yb = pack_bf16x8(acc)
                                        out_off = (rk * m_loc + _r) * i32(
                                            model_dim * 2
                                        ) + col_b_off
                                        if const_expr(half_256):
                                            if lane < i32(32):
                                                bst(yb, ryout, out_off, 0, AUX_NONE)
                                        else:
                                            bst(yb, ryout, out_off, 0, AUX_NONE)
                                        return cur_ss

                                    yb = pack_bf16x8(acc)
                                    if const_expr(half_256):
                                        if lane < i32(32):
                                            bst(yb, ryout, own_off, 0, AUX_NONE)
                                    else:
                                        bst(yb, ryout, own_off, 0, AUX_NONE)

                                    if const_expr(has_tail):
                                        y_bf = bf16x8_to_f32(yb)
                                        res_v = bf16x8_to_f32(
                                            bld(r_rin, own_off, 0, V4I, AUX_SC1)
                                        )
                                        rb = pack_bf16x8(
                                            [
                                                y_bf[u] + res_v[u]
                                                for u in range_constexpr(8)
                                            ]
                                        )
                                        if const_expr(half_256):
                                            if lane < i32(32):
                                                bst(rb, r_rout, own_off, 0, AUX_SC1)
                                        else:
                                            bst(rb, r_rout, own_off, 0, AUX_SC1)
                                        r_bf = bf16x8_to_f32(rb)
                                        b_ss = fx.Float32(0.0)
                                        for u in range_constexpr(8):
                                            b_ss = fmath.fma(r_bf[u], r_bf[u], b_ss)
                                        if const_expr(half_256):
                                            b_ss = (lane < i32(32)).select(
                                                b_ss, fx.Float32(0.0)
                                            )
                                        return cur_ss + b_ss
                                    return cur_ss

                                for blk_i in range_constexpr(n_blk):
                                    row_ss = _reduce_blk(blk_i, False, row_ss)
                                if const_expr(has_half):
                                    row_ss = _reduce_blk(n_blk, True, row_ss)

                                if const_expr(has_tail):
                                    ss_tot = wave_red(
                                        row_ss.bitcast(fx.Int32), lane, f32_bits_add
                                    )
                                    if lane == i32(0):
                                        bst(
                                            ss_tot,
                                            r_ss,
                                            (r * i32(n_wins) + i32(w_idx)) * i32(4),
                                            0,
                                            AUX_SC1,
                                        )

                        c_done = c_done + i32(1)

                if c_done > i32(0):
                    wait_vm(0)
                    gpu.barrier()
                    if const_expr((is_ar and tp > 1) or has_tail):
                        if w_id == i32(0):
                            if lane == i32(0):
                                prev = g_add_agent(
                                    arg_p64(13)
                                    + fx.Int64(ctrl_layout.red_done(w_idx) * 4),
                                    c_done,
                                )
                                lds_st(
                                    L,
                                    OFF_CLAIM + 16,
                                    (prev + c_done == n_chunks).select(i32(1), i32(0)),
                                )
                            wait_lgkm0()
                        gpu.barrier()
                        is_last = uni(lds_ld_i32(L, OFF_CLAIM + 16))
                        if is_last != i32(0):
                            if const_expr(is_ar and tp > 1):  # noqa: SIM102
                                if tid < i32(tp):  # noqa: SIM102
                                    if tid != rk:
                                        dst_ar = (
                                            peer_base_lane(tid)
                                            + ar_recv_off
                                            + fx.Int64(m_loc)
                                            * fx.Int64(tp * ar_pref_rb)
                                            + fx.Int64(rk) * ar_slice_b
                                        )
                                        put_ptr(
                                            arg_p64(22),
                                            tid,
                                            dst_ar,
                                            ar_src_ptr,
                                            ar_slice_b,
                                            i32(q_ar_w),
                                        )
                            if const_expr(has_tail):  # noqa: SIM102
                                if tid == i32(0):
                                    g_add_agent(
                                        arg_p64(13)
                                        + fx.Int64(ctrl_layout.red_wins_done * 4),
                                        i32(1),
                                    )

            return run_r_win

        # ---- G_raw(w): AR 2nd-hop unpack ar_recv[cpar, w, peer != rank] -> yout ----

        def make_graw_win(w_idx: int):
            d_win = wins[w_idx]
            col_off = win_col_offs[w_idx]
            ar_rb_w = ar_rbs[w_idx]
            ar_pref_rb = ar_prefix[w_idx]
            n_blk = d_win // 512
            has_half = (d_win % 512) == 256
            q_ar_w = Q_AR[w_idx]

            @flyc.jit
            def run_graw_win():
                if const_expr(is_ar and tp > 1):
                    wait_sdma_q(q_ar_w)
                    tid = opaque_tid()
                    lane = tid & i32(63)
                    w_id = uni(tid.shrui(i32(6)))
                    m_loc = arg_m()
                    rk = arg_rank()
                    cpar = arg_cpar()
                    own_b = arg_p64(24)

                    ar_recv_off = (cpar == i32(0)).select(region_off(4), region_off(5))
                    win_ar_base = (
                        own_b
                        + ar_recv_off
                        + fx.Int64(m_loc) * fx.Int64(tp * ar_pref_rb)
                    )
                    ar_slice_b = fx.Int64(m_loc) * fx.Int64(ar_rb_w)
                    ryout = rsrc(
                        arg_p64(20),
                        fx.Int64(m_loc * tp) * fx.Int64(model_dim * 2),
                    )

                    use16 = m_loc >= i32(512)
                    rpc = uni(use16.select(i32(16), i32(4)))
                    chunks_per_peer = uni(
                        use16.select(
                            (m_loc + i32(15)).shrui(i32(4)),
                            (m_loc + i32(3)).shrui(i32(2)),
                        )
                    )
                    total_chunks = chunks_per_peer * i32(tp - 1)

                    g_act = i32(1)
                    while g_act != i32(0):
                        ch = claim_word(i32(ctrl_layout.graw_claim(w_idx)))
                        if ch >= total_chunks:
                            g_act = i32(0)
                        else:
                            p_idx = uni(ch // chunks_per_peer)
                            c_in_p = ch - p_idx * chunks_per_peer
                            src_p = p_idx + (p_idx >= rk).select(i32(1), i32(0))
                            r_src = rsrc(
                                win_ar_base + fx.Int64(src_p) * ar_slice_b, ar_slice_b
                            )
                            r_base = c_in_p * rpc
                            for r_off_ in range(i32(0), rpc, i32(4)):
                                r = r_base + i32(r_off_) + w_id
                                if r < m_loc:
                                    g_row = src_p * m_loc + r
                                    for blk_i in range_constexpr(n_blk):
                                        vals = decode_wire_blk(
                                            lane,
                                            r_src,
                                            r * i32(ar_rb_w),
                                            blk_i,
                                            d_win,
                                            ar_fmt,
                                            AUX_SYS | 2,
                                            half_256=False,
                                        )
                                        out_off = (
                                            g_row * i32(model_dim)
                                            + i32(col_off + blk_i * 512)
                                        ) * i32(2) + lane * i32(16)
                                        bst(
                                            pack_bf16x8(vals),
                                            ryout,
                                            out_off,
                                            0,
                                            AUX_NONE,
                                        )
                                    if const_expr(has_half):
                                        vals = decode_wire_blk(
                                            lane,
                                            r_src,
                                            r * i32(ar_rb_w),
                                            n_blk,
                                            d_win,
                                            ar_fmt,
                                            AUX_SYS | 2,
                                            half_256=True,
                                        )
                                        if lane < i32(32):
                                            out_off = (
                                                g_row * i32(model_dim)
                                                + i32(col_off + n_blk * 512)
                                            ) * i32(2) + lane * i32(16)
                                            bst(
                                                pack_bf16x8(vals),
                                                ryout,
                                                out_off,
                                                0,
                                                AUX_NONE,
                                            )

            return run_graw_win

        # ---- Fused Tail: (Gemma)RMSNorm(res_out) -> FP8 q + f32 scale qs (+ SDMA gather) ----

        @flyc.jit
        def run_tail_norm():
            if const_expr(has_tail):
                wait_ctrl_ge(ctrl_layout.red_wins_done, i32(n_wins))
                tid = opaque_tid()
                lane = tid & i32(63)
                w_id = uni(tid.shrui(i32(6)))
                m_loc = arg_m()
                rk = arg_rank()
                own_b = arg_p64(24)
                q_off = region_off(6)
                qs_off = region_off(7)
                r_rout = rsrc(arg_p64(30), fx.Int64(m_loc) * fx.Int64(model_dim * 2))
                r_nw = rsrc(arg_p64(31), model_dim * 2)
                r_ss = rsrc(arg_p64(32), fx.Int64(m_loc * n_wins) * fx.Int64(4))
                r_q = rsrc(own_b + q_off, fx.Int64(m_loc * tp) * fx.Int64(model_dim))
                r_qs = rsrc(own_b + qs_off, fx.Int64(m_loc * tp) * fx.Int64(4))

                n_blk_d = model_dim // 512
                has_half_d = (model_dim % 512) == 256
                q_aux = AUX_SYS if const_expr(tail_gather and tp > 1) else AUX_SC1
                one = fx.Float32(1.0)
                inv_d_f = fx.Float32(1.0 / float(model_dim))
                eps_f = fx.Float32(float(eps))

                use16 = m_loc >= i32(512)
                rpc = uni(use16.select(i32(16), i32(4)))
                n_chunks = uni(
                    use16.select(
                        (m_loc + i32(15)).shrui(i32(4)),
                        (m_loc + i32(3)).shrui(i32(2)),
                    )
                )
                c_done = i32(0)

                t_act = i32(1)
                while t_act != i32(0):
                    ch = claim_word(i32(ctrl_layout.tail_claim))
                    if ch >= n_chunks:
                        t_act = i32(0)
                    else:
                        r_base = ch * rpc
                        for r_off_ in range(i32(0), rpc, i32(4)):
                            r = r_base + i32(r_off_) + w_id
                            if r < m_loc:
                                ss = fx.Float32(0.0)
                                for w_i in range_constexpr(n_wins):
                                    ss = ss + i32(
                                        bld(
                                            r_ss,
                                            (r * i32(n_wins) + i32(w_i)) * i32(4),
                                            0,
                                            T.i32,
                                            AUX_SC1,
                                        )
                                    ).bitcast(fx.Float32)
                                rcp = fx.Float32(fmath.rsqrt(ss * inv_d_f + eps_f))

                                # Pass 1: row absmax of BF16-rounded norm(res_out)
                                row_am = fx.Float32(0.0)
                                for blk_i in range_constexpr(n_blk_d):
                                    c_off = i32(blk_i * 512) * i32(2) + lane * i32(16)
                                    rv = bf16x8_to_f32(
                                        bld(
                                            r_rout,
                                            r * i32(model_dim * 2) + c_off,
                                            0,
                                            V4I,
                                            AUX_SC1,
                                        )
                                    )
                                    nw = bf16x8_to_f32(bld(r_nw, c_off, 0, V4I))
                                    xk = bf16x8_to_f32(
                                        pack_bf16x8(
                                            [
                                                rv[u]
                                                * rcp
                                                * ((nw[u] + one) if gemma else nw[u])
                                                for u in range_constexpr(8)
                                            ]
                                        )
                                    )
                                    row_am = row_am.maximumf(amax(xk))
                                if const_expr(has_half_d):
                                    lc = lane & i32(31)
                                    c_off = i32(n_blk_d * 512) * i32(2) + lc * i32(16)
                                    rv = bf16x8_to_f32(
                                        bld(
                                            r_rout,
                                            r * i32(model_dim * 2) + c_off,
                                            0,
                                            V4I,
                                            AUX_SC1,
                                        )
                                    )
                                    nw = bf16x8_to_f32(bld(r_nw, c_off, 0, V4I))
                                    xk = bf16x8_to_f32(
                                        pack_bf16x8(
                                            [
                                                rv[u]
                                                * rcp
                                                * ((nw[u] + one) if gemma else nw[u])
                                                for u in range_constexpr(8)
                                            ]
                                        )
                                    )
                                    row_am = row_am.maximumf(
                                        (lane < i32(32)).select(
                                            amax(xk), fx.Float32(0.0)
                                        )
                                    )

                                am_w = wave_red(
                                    row_am.bitcast(fx.Int32), lane, f32_bits_max
                                ).bitcast(fx.Float32)
                                scl = am_w.maximumf(fx.Float32(1e-10)) / fx.Float32(
                                    448.0
                                )
                                inv_s = one / scl
                                g_row = rk * m_loc + r

                                # Pass 2: quantize L2-hot res_out -> FP8 q + f32 scale qs
                                for blk_i in range_constexpr(n_blk_d):
                                    c_off = i32(blk_i * 512) * i32(2) + lane * i32(16)
                                    rv = bf16x8_to_f32(
                                        bld(
                                            r_rout,
                                            r * i32(model_dim * 2) + c_off,
                                            0,
                                            V4I,
                                            AUX_SC1,
                                        )
                                    )
                                    nw = bf16x8_to_f32(bld(r_nw, c_off, 0, V4I))
                                    xk = bf16x8_to_f32(
                                        pack_bf16x8(
                                            [
                                                rv[u]
                                                * rcp
                                                * ((nw[u] + one) if gemma else nw[u])
                                                for u in range_constexpr(8)
                                            ]
                                        )
                                    )
                                    qv = [xk[u] * inv_s for u in range_constexpr(8)]
                                    dv = fx.Vector.from_elements(
                                        [
                                            fp8x4_pack(qv[0:4], one),
                                            fp8x4_pack(qv[4:8], one),
                                        ],
                                        fx.Int32,
                                    )
                                    bst(
                                        dv,
                                        r_q,
                                        g_row * i32(model_dim)
                                        + i32(blk_i * 512)
                                        + lane * i32(8),
                                        0,
                                        q_aux,
                                    )
                                if const_expr(has_half_d):
                                    lc = lane & i32(31)
                                    c_off = i32(n_blk_d * 512) * i32(2) + lc * i32(16)
                                    rv = bf16x8_to_f32(
                                        bld(
                                            r_rout,
                                            r * i32(model_dim * 2) + c_off,
                                            0,
                                            V4I,
                                            AUX_SC1,
                                        )
                                    )
                                    nw = bf16x8_to_f32(bld(r_nw, c_off, 0, V4I))
                                    xk = bf16x8_to_f32(
                                        pack_bf16x8(
                                            [
                                                rv[u]
                                                * rcp
                                                * ((nw[u] + one) if gemma else nw[u])
                                                for u in range_constexpr(8)
                                            ]
                                        )
                                    )
                                    qv = [xk[u] * inv_s for u in range_constexpr(8)]
                                    dv = fx.Vector.from_elements(
                                        [
                                            fp8x4_pack(qv[0:4], one),
                                            fp8x4_pack(qv[4:8], one),
                                        ],
                                        fx.Int32,
                                    )
                                    if lane < i32(32):
                                        bst(
                                            dv,
                                            r_q,
                                            g_row * i32(model_dim)
                                            + i32(n_blk_d * 512)
                                            + lc * i32(8),
                                            0,
                                            q_aux,
                                        )
                                if lane == i32(0):
                                    bst(
                                        scl.bitcast(fx.Int32),
                                        r_qs,
                                        g_row * i32(4),
                                        0,
                                        q_aux,
                                    )

                        c_done = c_done + i32(1)

                if const_expr(tail_gather and tp > 1):
                    if c_done > i32(0):
                        wait_vm(0)
                        gpu.barrier()
                        if w_id == i32(0):
                            if lane == i32(0):
                                prev = g_add_agent(
                                    arg_p64(13) + fx.Int64(ctrl_layout.tail_done * 4),
                                    c_done,
                                )
                                lds_st(
                                    L,
                                    OFF_CLAIM + 16,
                                    (prev + c_done == n_chunks).select(i32(1), i32(0)),
                                )
                            wait_lgkm0()
                        gpu.barrier()
                        is_last = uni(lds_ld_i32(L, OFF_CLAIM + 16))
                        if is_last != i32(0):  # noqa: SIM102
                            if tid < i32(tp):  # noqa: SIM102
                                if tid != rk:
                                    q_bytes = fx.Int64(m_loc) * fx.Int64(model_dim)
                                    qs_bytes = fx.Int64(m_loc) * fx.Int64(4)
                                    q_row_o = fx.Int64(rk) * q_bytes
                                    qs_row_o = fx.Int64(rk) * qs_bytes
                                    pb = peer_base_lane(tid)
                                    put_ptr(
                                        arg_p64(22),
                                        tid,
                                        pb + q_off + q_row_o,
                                        own_b + q_off + q_row_o,
                                        q_bytes,
                                        i32(Q_TQ),
                                    )
                                    put_ptr(
                                        arg_p64(22),
                                        tid,
                                        pb + qs_off + qs_row_o,
                                        own_b + qs_off + qs_row_o,
                                        qs_bytes,
                                        i32(Q_TQS),
                                    )
                    wait_sdma_q(Q_TQ)
                    wait_sdma_q(Q_TQS)

        e_wins = tuple(make_e_win(w_i) for w_i in range(n_wins))
        r_wins = tuple(make_r_win(w_i) for w_i in range(n_wins))
        graw_wins = tuple(make_graw_win(w_i) for w_i in range(n_wins))

        # ---- Dispatch helpers for routed (MXFP4) vs shared (MXFP8 when sh8=True) ----

        def run_g1_and_g2w0(tile, expert):
            if const_expr(sh8):
                if expert == i32(sh_expert_id):
                    g1_tile_w8(
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(0),
                        arg_p64(1),
                        arg_p64(33),
                        arg_p64(34),
                        arg_p64(6),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(13),
                        n_wins > 1,
                    )
                    g2_wins_w8[0](
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(35),
                        arg_p64(36),
                        arg_p64(6),
                        arg_p64(7),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(16),
                        arg_p64(17),
                        arg_p64(13),
                    )
                else:
                    g1_tile(
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(0),
                        arg_p64(1),
                        arg_p64(2),
                        arg_p64(3),
                        arg_p64(6),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(13),
                        n_wins > 1,
                    )
                    g2_wins[0](
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(4),
                        arg_p64(5),
                        arg_p64(6),
                        arg_p64(7),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(16),
                        arg_p64(17),
                        arg_p64(13),
                    )
            else:
                g1_tile(
                    L,
                    tile,
                    expert,
                    arg_tokens(),
                    arg_p64(0),
                    arg_p64(1),
                    arg_p64(2),
                    arg_p64(3),
                    arg_p64(6),
                    arg_p64(9),
                    arg_p64(10),
                    arg_p64(13),
                    n_wins > 1,
                )
                g2_wins[0](
                    L,
                    tile,
                    expert,
                    arg_tokens(),
                    arg_p64(4),
                    arg_p64(5),
                    arg_p64(6),
                    arg_p64(7),
                    arg_p64(9),
                    arg_p64(10),
                    arg_p64(16),
                    arg_p64(17),
                    arg_p64(13),
                )

        def run_g2_win_w(w_idx: int, tile, expert):
            if const_expr(sh8):
                if expert == i32(sh_expert_id):
                    g2_wins_w8[w_idx](
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(35),
                        arg_p64(36),
                        arg_p64(6),
                        arg_p64(7),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(16),
                        arg_p64(17),
                        arg_p64(13),
                    )
                else:
                    g2_wins[w_idx](
                        L,
                        tile,
                        expert,
                        arg_tokens(),
                        arg_p64(4),
                        arg_p64(5),
                        arg_p64(6),
                        arg_p64(7),
                        arg_p64(9),
                        arg_p64(10),
                        arg_p64(16),
                        arg_p64(17),
                        arg_p64(13),
                    )
            else:
                g2_wins[w_idx](
                    L,
                    tile,
                    expert,
                    arg_tokens(),
                    arg_p64(4),
                    arg_p64(5),
                    arg_p64(6),
                    arg_p64(7),
                    arg_p64(9),
                    arg_p64(10),
                    arg_p64(16),
                    arg_p64(17),
                    arg_p64(13),
                )

        def tr_mark(slot_idx: int) -> None:
            if const_expr(trace_ptr != 0):
                t_tr = opaque_tid()
                if t_tr == i32(0):
                    b_tr = i32(gpu.block_id("x"))
                    g_st_sys(
                        fx.Int64(trace_ptr)
                        + fx.Int64((b_tr * i32(32) + i32(slot_idx)) * i32(4)),
                        fx.Int32(now()),
                    )

        # ==================== INPUT AG WAIT (ag_rs SDMA overlapped with sort) ====================
        tr_mark(0)
        if const_expr(input_ag and tp > 1):
            wait_sdma_q(q_xq)
            wait_sdma_q(q_xs)
            # Single L2 invalidate before Phase 1 so G1 caches fresh SDMA-written x_q/x_scale
            # without evicting W1/W2/H during Phase 2/3 (rs_recv/ar_recv use AUX_SYS|2 directly).
            fence_acquire(fx.rocdl.SyncScope.OneAs)

        # ==================== PHASE 1: ALL 512 WGs -> G1 + G2(win 0) ====================
        cache_win_ptrs(0)
        cur_xcd = arg_xcd()
        xcd_left = i32(XCD_COUNT)
        p1_done = i32(0)
        p1_active = i32(1)
        while p1_active != i32(0):
            tile, cur_xcd, xcd_left = claim_xcd_tile(
                L,
                opaque_tid(),
                arg_p64(13),
                ctrl_layout.p1_cur_base,
                arg_ntiles(),
                cur_xcd,
                xcd_left,
            )
            if tile < i32(0):
                p1_active = i32(0)
            else:
                expert = uni(i32(bld(rsrc(arg_p64(8)), tile * i32(4), 0, T.i32)))
                run_g1_and_g2w0(tile, expert)
                p1_done = p1_done + i32(1)

        wait_vm(0)
        gpu.barrier()
        tid_p1e = opaque_tid()
        if uni(tid_p1e.shrui(i32(6))) == i32(0):  # noqa: SIM102
            if (tid_p1e & i32(63)) == i32(0):  # noqa: SIM102
                if p1_done > i32(0):
                    g_add_agent(
                        arg_p64(13) + fx.Int64(ctrl_layout.win_ready_base * 4),
                        p1_done,
                    )
        tr_mark(1)

        # ==================== PHASE 2 + 3: BARRIER-FREE FORWARD-ORDERED D-BAND OVERLAP ====================
        if const_expr(n_wins == 1):
            wait_ctrl_ge(ctrl_layout.win_ready_base, arg_ntiles())
            tr_mark(8)
            e_wins[0]()
            tr_mark(9)
            r_wins[0]()
            if const_expr(is_ar and tp > 1):
                graw_wins[0]()
            if const_expr(has_tail):
                run_tail_norm()
        else:
            slot = uni(i32(gpu.block_id("x")).shrui(i32(3)))
            if slot < i32(p_slots):
                # --- PRODUCER BAND (barrier-free): stream G2(1..W-1) via per-tile HRDY ---
                for w_idx in range_constexpr(1, n_wins):
                    cache_win_ptrs(w_idx)
                    cur_xcd = arg_xcd()
                    xcd_left = i32(XCD_COUNT)
                    w_done = i32(0)
                    w_active = i32(1)
                    while w_active != i32(0):
                        tile, cur_xcd, xcd_left = claim_xcd_tile(
                            L,
                            opaque_tid(),
                            arg_p64(13),
                            ctrl_layout.g2_cur_base(w_idx),
                            arg_ntiles(),
                            cur_xcd,
                            xcd_left,
                        )
                        if tile < i32(0):
                            w_active = i32(0)
                        else:
                            wait_tile_hrdy(opaque_tid(), arg_p64(13), tile)
                            expert = uni(
                                i32(bld(rsrc(arg_p64(8)), tile * i32(4), 0, T.i32))
                            )
                            run_g2_win_w(w_idx, tile, expert)
                            w_done = w_done + i32(1)
                    wait_vm(0)
                    gpu.barrier()
                    tid_we = opaque_tid()
                    if uni(tid_we.shrui(i32(6))) == i32(0):  # noqa: SIM102
                        if (tid_we & i32(63)) == i32(0):  # noqa: SIM102
                            if w_done > i32(0):
                                g_add_agent(
                                    arg_p64(13)
                                    + fx.Int64(
                                        (ctrl_layout.win_ready_base + w_idx) * 4
                                    ),
                                    w_done,
                                )
                    tr_mark(1 + w_idx)

                # --- TAIL REALLOCATION: strict forward order E(0)->E(1)->E(last) prevents
                # reverse-order SDMA head-of-line blocking on the single per-peer engine! ---
                for w_i in range_constexpr(0, n_wins):
                    wait_ctrl_ge(ctrl_layout.win_ready_base + w_i, arg_ntiles())
                    if const_expr(w_i == n_wins - 1):
                        tr_mark(4)
                    e_wins[w_i]()
                    if const_expr(w_i == n_wins - 1):
                        tr_mark(5)
                for w_i in range_constexpr(0, n_wins - 1):
                    r_wins[w_i]()
                tr_mark(6)
            else:
                # --- CONSUMER / COMM BAND: pipelined E(w)->R(w) per window so RS(0)+AR(0)
                # both complete inside G2(1) instead of idling between E(0) and WIN_READY[1]! ---
                for w_i in range_constexpr(0, n_wins - 1):
                    wait_ctrl_ge(ctrl_layout.win_ready_base + w_i, arg_ntiles())
                    tr_mark(8 + 2 * w_i)
                    e_wins[w_i]()
                    tr_mark(9 + 2 * w_i)
                    r_wins[w_i]()
                tr_mark(12)
                wait_ctrl_ge(ctrl_layout.win_ready_base + (n_wins - 1), arg_ntiles())
                e_wins[n_wins - 1]()
                tr_mark(13)

            # --- PHASE 3 (ALL 512 WGs): hide RS(last) behind G_raw(0), fire AR(last) in R(last),
            # then hide AR(last) behind G_raw(1..W-2) before final G_raw(last)! ---
            tr_mark(14)
            if const_expr(is_ar and tp > 1):
                graw_wins[0]()
                tr_mark(15)
                r_wins[n_wins - 1]()
                tr_mark(16)
                for w_i in range_constexpr(1, n_wins - 1):
                    graw_wins[w_i]()
                tr_mark(17)
                graw_wins[n_wins - 1]()
                tr_mark(18)
            else:
                r_wins[n_wins - 1]()
                tr_mark(16)
            if const_expr(has_tail):
                run_tail_norm()
        tr_mark(19)

        # ==================== EXIT: CLEAR NEXT CTRL PAGE + ADVANCE EPOCH & SDMA BASES ====================
        wait_vm(0)
        gpu.barrier()
        tid_ex = opaque_tid()
        bid_ex = i32(gpu.block_id("x"))
        cpar_ex = arg_cpar()
        ctrl_b = arg_p64(28)

        # Propagate any per-page HRDY timeout into sticky C_ERR
        if (bid_ex == i32(0)) & (tid_ex == i32(0)):
            page_err = g_ld_agent_acq(arg_p64(13) + fx.Int64(ctrl_layout.err * 4))
            if page_err != i32(0):
                g_or_agent(arg_p64(27), page_err)

        # Advance consumed[cpar ^ 1] once on WG 0 (after all SDMA waits completed)
        if const_expr(tp > 1):  # noqa: SIM102
            if (bid_ex == i32(0)) & (tid_ex < i32(tp)):
                rk_ex = arg_rank()
                if tid_ex != rk_ex:
                    cons_p = arg_p64(23)
                    rcons_ex = rsrc(cons_p, 2 * tp * BIGM_V2_NQ * 4)
                    nxt_p = cpar_ex ^ i32(1)
                    for q_i in range_constexpr(BIGM_V2_NQ):
                        sb = i32(
                            bld(
                                rcons_ex,
                                (
                                    cpar_ex * i32(tp * BIGM_V2_NQ)
                                    + tid_ex * i32(BIGM_V2_NQ)
                                    + i32(q_i)
                                )
                                * i32(4),
                                0,
                                T.i32,
                                AUX_SYS,
                            )
                        )
                        inc = i32(1) if const_expr(q_i in used_queues) else i32(0)
                        g_st_sys(
                            cons_p
                            + fx.Int64(
                                (
                                    nxt_p * i32(tp * BIGM_V2_NQ)
                                    + tid_ex * i32(BIGM_V2_NQ)
                                    + i32(q_i)
                                )
                                * i32(4)
                            ),
                            sb + inc,
                        )

        # Cooperatively zero the OTHER ctrl page (cpar ^ 1) across all 512 WGs (< 0.5 us)
        nxt_page_ptr = ctrl_b + fx.Int64((cpar_ex ^ i32(1)) * i32(PAGE_WORDS) * i32(4))
        rnxt = rsrc(nxt_page_ptr, PAGE_WORDS * 4)
        n_v4 = PAGE_WORDS // 4
        z4 = fx.full(4, 0, fx.Int32)
        for v_i_ in range(
            bid_ex * i32(THREADS_PER_CTA) + tid_ex,
            i32(n_v4),
            i32(grid * THREADS_PER_CTA),
        ):
            bst(z4, rnxt, i32(v_i_) * i32(16), 0, AUX_SC1)

        if tid_ex == i32(0):
            g_st_sys(
                ctrl_b + fx.Int64((i32(ctrl_layout.c_epb) + bid_ex) * i32(4)),
                arg_ep(),
            )
        wait_vm(0)

    @flyc.jit
    def launch(
        x_q: fx.Int64,
        x_scale: fx.Int64,
        w1: fx.Int64,
        w1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        w1h: fx.Int64,
        w1hs: fx.Int64,
        w2h: fx.Int64,
        w2hs: fx.Int64,
        topk_ids: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        sorted_expert_ids: fx.Int64,
        num_valid_ids: fx.Int64,
        h_q: fx.Int64,
        h_ss: fx.Int64,
        p8_ptrs: fx.Int64,
        s8_ptrs: fx.Int64,
        ybuf: fx.Int64,
        yout: fx.Int64,
        res_in: fx.Int64,
        res_out: fx.Int64,
        norm_w: fx.Int64,
        ss_part: fx.Int64,
        own_base: fx.Int64,
        pbases: fx.Int64,
        dc: fx.Int64,
        consumed: fx.Int64,
        offs: fx.Int64,
        ctrl: fx.Int64,
        rank: fx.Int32,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x_q,
            x_scale,
            w1,
            w1_scale,
            w2,
            w2_scale,
            w1h,
            w1hs,
            w2h,
            w2hs,
            topk_ids,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            h_q,
            h_ss,
            p8_ptrs,
            s8_ptrs,
            ybuf,
            yout,
            res_in,
            res_out,
            norm_w,
            ss_part,
            own_base,
            pbases,
            dc,
            consumed,
            offs,
            ctrl,
            rank,
            m,
        ).launch(grid=(grid, 1, 1), block=(THREADS_PER_CTA, 1, 1), stream=stream)

    launch.compile_hints["waves_per_eu"] = 2
    return launch, lds_layout, ctrl_layout
