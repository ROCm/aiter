# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Local MXFP8 shared experts inside the megakernel (aiter.ops.flydsl
.shared_expert.SharedExperts' FFNs): every shared expert reads the rank's own
FP8 input, so it needs no dispatch and can fill the CUs while the routed
rows are in flight.

The shared items -- every gate/up tile (SiLU and MXFP8 quantization fused,
a2 and its e8m0 out), then every down tile (bf16 out) -- come from a claim
head per XCC group, each over its own n-tiles (every m-tile of them, so a
weight slice is read through one L2). Every CTA but 0 claims them after its
dispatch, until its plan is out
(slots: its plan replica or gate; compact: the rows-landed gate; STREAM has
no such signal and runs them all) or none is left. Whatever is left the CTAs
claim once their GEMM items closed: their GEMM2 rows feed the peers, the
shared outputs only this rank's reduce. A down tile of (expert, m-tile)
waits for that m-tile's gate/up tiles, which every group's CTAs claim before
any down tile of theirs, and a gate/up tile waits on nothing, so no claim
order deadlocks. The reduce adds each
shared output to the routed sum once the last down tile retired
(protocol.reduce), with the staged combine's rounding.

Counters, past the route stamps of the local control tensor, ``SH_LINE``
words a line, each word on its own 128 B line: line 0 counts the down tiles
(word 0) and holds the launch generation the last one stores (``SH_READY``);
line SU_LINE0 + e * MTS
+ m the same as line 0 for the gate/up tiles of expert e's m-tile m. The
last tile takes its count back to zero. The XCC claim heads live in the
common control block and are reset by protocol.start, even without sharing."""

from __future__ import annotations

import os

import flydsl.expr as fx
from flydsl.expr import const_expr, rocdl

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

from ..s1f_stage1 import SCOPE_DEV, _uniform
from .protocol import (
    GATE_STRIDE,
    POLL_SLEEP,
    SH_NXCC,
    TR_SH0,
    TR_SH1,
    TR_SH2,
    _load_i32_dev,
    device_fn,
    shared_head_word,
)

SH_LINE = 64
SH_READY = 32
#: Shared experts one kernel takes at most (sizes the counter block).
SH_MAX_EXPERTS = 4
#: (tile_m, tile_n, tile_k, num_buffers[, m_warp]) of both shared GEMMs, tried
#: in turn when the shape-tuned tile does not fit the CU's LDS beside the
#: kernel's arena: 105 KB of LDS, then 75 KB (a 4-CTA compact tile, ~70 KB).
SH_FALLBACK_TILES = ((128, 128, 128, 3, 2), (64, 128, 128, 3, 1))
#: slots' shared tile by (hidden, inter): the experts per rank up to which a
#: step runs it, its (lo, hi] tokens, and the tile. Few tokens make few
#: 128 x 256 items (each a long K loop on one CTA), and the down tiles wait on
#: every gate/up tile of their m-tile; but every m-tile reads the shared weights again,
#: which costs once the routed weights of more experts load HBM. MiniMax-M3.1,
#: FP8 shared, us a layer, two repeats, 128 x 256 -> 64 x 128. EP4 simulating
#: EP8 (16 experts per rank), uniform / zipf 1.0: 64 tokens per rank 114.9 ->
#: 116.3 / 120.2 -> 121.9, 128 126.5 -> 115.2 / 133.7 -> 138.4, 200 135.9 ->
#: 131.7 / 151.6 -> 147.5, 256 144.3 -> 143.5 / 159.8 -> 159.1 (128 x 128 x
#: 128 x 3 x 2: 129.2 / 152.1 and 148.6 / 162.0); 384 163.8 -> 164.0 / 185.8
#: -> 186.0, 480 181.4 -> 192.2 / 204.1 -> 206.2. EP4 (32 experts per rank):
#: 128 tokens 139.3 -> 146.7, 256 151.3 -> 154.7. compact keeps 128 x 256
#: (64 x 128 +3 us at 384).
SH_SLOTS_TILE = {
    (6144, 3072): (16, (64, 256), (64, 128, 128, 3, 1)),  # MiniMax-M3.1
}
#: Debug: AITER_DMK_SH_TILE="m,n,k,b[,mw]" forces one tile for every shape.
_ENV_TILE = os.environ.get("AITER_DMK_SH_TILE")
SH_ENV_TILE = (
    tuple(int(v) for v in _ENV_TILE.split(",")) if _ENV_TILE is not None else None
)
#: The smallest tile_m shared_tile can return: the counter block is sized for it.
SH_MIN_TILE_M = min(64, SH_ENV_TILE[0]) if SH_ENV_TILE is not None else 64
#: CTAs (the top block ids, a multiple of NXCC) that run the shared items
#: first, beside the others' GEMM items; 0: every CTA but 0 runs them while
#: its plan is pending. Debug: AITER_DMK_SH_CTAS.
_ENV_CTAS = os.environ.get("AITER_DMK_SH_CTAS")
SH_CTAS = int(_ENV_CTAS) if _ENV_CTAS is not None else 128
#: slots' shared CTA set by (hidden, inter, world): the tokens up to which a
#: step sizes it to its gate/up items and its CTAs take shared items by
#: place: one whose place in its
#: XCC group (0, 1, ... from the first CTA of the set) is below the group's
#: gate/up item count runs gate/up items, then the down ones; the others
#: start on the GEMM items at once. In the plain set every CTA claims, so
#: as many CTAs as there are gate/up items take a down item first and wait
#: out the gate/up tiles (a down tile needs all of its m-tile's): at 128
#: tokens 24 of the 48 held CTAs ran nothing for ~55 us, and a rank whose
#: GEMM items just fit three rounds on the other CTAs needed a fourth
#: (~22 us an item). The set is the gate/up items of the step (the
#: 128 x 256 tile: 24 CTAs per 128 tokens): a member past them has no
#: static GEMM item, which costs once there are many (uniform, a set of 128
#: with places: +3..6 us), and a smaller set queues the gate/up items (32
#: CTAs at 192 tokens: +30 us).
#: MiniMax-M3.1 EP4, FP8 shared, SwiGLU-OAI, --routing zipf --zipf_s 0.8, us a
#: layer, the plain set of 128 -> this one: 64 tokens per rank 141.7 ->
#: 138.4, 128 163.6 -> 157.7, 192 188.4 -> 180.7. Uniform (another node,
#: clamped SiLU, a 48-CTA set): 64 127.4 -> 128.7, 128 135.2 -> 135.2, 192
#: 144.0 -> 145.7. At 256 tokens it was 199.9 -> 202.7 (zipf), so it stops
#: at 192.
SH_SLOTS_SET = {
    (6144, 3072, 4): 192,  # MiniMax-M3.1, EP4
}
#: Debug: AITER_DMK_SH_PLACE=0/1 forces the places off / on for every shape.
_ENV_PLACE = os.environ.get("AITER_DMK_SH_PLACE")
#: AITER_DMK_NOTRAP site of a down tile's wait on its gate/up tiles.
SH_SITE = 8
#: LDS broadcast word of a claim (protocol's bc block).
BC_CLAIM = 24
#: XCC groups (bid % NXCC), a claim head each.
NXCC = SH_NXCC
#: The first gate/up counter line (past the down line).
SU_LINE0 = 1


def shared_tile(
    hidden: int, inter: int, slots_tokens: int = 0, experts_per_rank: int = 0
) -> tuple:
    """The shared GEMMs' (tile_m, tile_n, tile_k, num_buffers, m_warp); for a
    slots step of ``slots_tokens`` tokens (0: not slots) beside
    ``experts_per_rank`` routed experts, SH_SLOTS_TILE's where it applies.

    tile_n 256 when it divides both the gate/up and the down widths (else 128),
    with tile_k 128. tile_k 64 gives wrong results (logits_diff ~0.7). The old
    128 x 128 x 128 x 3 tile gives NaN from 640 tokens a rank on the Kimi-K3
    shape (HEAD, reproduced at limits 3 and 10), so it is no longer the default.
    Against the old tile, 128 x 256 x 128 x 3 x 2 is 1-3 us a layer faster at
    32..512 tokens a rank (DSV4.1 Flash, Kimi-K3), within run-to-run noise.
    """
    if SH_ENV_TILE is not None:
        return SH_ENV_TILE
    epr, (lo, hi), tile = SH_SLOTS_TILE.get((hidden, inter), (0, (0, 0), None))
    if lo < slots_tokens <= hi and 0 < experts_per_rank <= epr:
        return tile
    tn = 256 if (hidden % 256 == 0 and (2 * inter) % 256 == 0) else 128
    return (128, tn, 128, 3, 2)


def shared_set(
    hidden: int,
    inter: int,
    world: int,
    slots_tokens: int = 0,
    experts: int = 1,
    tile: tuple = (),
) -> tuple:
    """(CTAs of the shared set, whether they take shared items by place) for
    a slots step of ``slots_tokens`` tokens (0: not slots) running
    ``experts`` shared FFNs on ``tile``: SH_SLOTS_SET's (the step's gate/up
    items, a multiple of NXCC) where it applies and fits SH_CTAS, else the
    plain set of SH_CTAS."""
    ctas, place = SH_CTAS, False
    hi = SH_SLOTS_SET.get((int(hidden), int(inter), int(world)), 0)
    if 0 < int(slots_tokens) <= hi and len(tile) >= 2:
        items = int(experts) * (2 * int(inter) // int(tile[1]))
        items *= -(-int(slots_tokens) // int(tile[0]))
        need = -(-items // NXCC) * NXCC
        if need <= SH_CTAS:
            place = True
            if _ENV_CTAS is None:
                ctas = need
    if _ENV_PLACE is not None:
        place = _ENV_PLACE != "0"
    return ctas, bool(place and ctas > 0)


def shared_ctl_words(*, max_tok_per_rank: int, tile_m: int = SH_MIN_TILE_M) -> int:
    """i32 words of the shared counter block."""
    mts = -(-int(max_tok_per_rank) // int(tile_m))
    return (SU_LINE0 + SH_MAX_EXPERTS * mts) * SH_LINE


def build_shared_tasks(
    *,
    experts,
    hidden,
    inter,
    lds_holder,
    tile=SH_FALLBACK_TILES[0],
    swiglu_limit=0.0,
    swiglu_oai=False,
    w_scale_1x32=False,
):
    """(gate/up task, down task, name suffix, LDS arena bytes) for ``experts``
    shared FFNs of ``hidden`` x ``inter``: the a8w8 inline tasks
    SharedExperts' S1F path runs, their C stores SCOPE_DEV (the down tiles
    and the reduce read them on other XCCs). A positive ``swiglu_limit`` clamps
    the gate/up epilogue (gate upper-clamped, up symmetric, then SiLU);
    ``swiglu_oai`` (positive limit) makes it SwiGLU-OAI instead."""
    tm, tn, tk, nb = (int(v) for v in tile[:4])
    mw = int(tile[4]) if len(tile) > 4 else 1
    H, SI = int(hidden), int(inter)
    if not 1 <= int(experts) <= SH_MAX_EXPERTS:
        raise ValueError(f"the megakernel takes 1..{SH_MAX_EXPERTS} shared experts")
    if (2 * SI) % tn or H % tn or tn % 64 or SI % 32 or H % 32:
        raise ValueError(f"shared tile_n={tn} must divide 2*{SI} and {H}")
    tasks, arena = [], 0
    for gate_up, k in ((True, H), (False, SI)):
        task, block, _name, lay = build_gemm_a8w8_task(
            tile_m=tm,
            tile_n=tn,
            tile_k=tk,
            m_warp=mw,
            n_warp=4 // mw,
            out_is_f16=0,
            num_buffers=min(nb, (k + tk - 1) // tk + 1),
            cluster_m=1,
            cluster_n=1,
            is_mxscale=True,
            block_size=32,
            # raw 32x32 block scales, or (w_scale_1x32) the n32k4 1x32 ones
            b_scale_32x32=not w_scale_1x32,
            k_tail=bool(k % tk),
            fuse_quant_out=gate_up,
            gate_up=gate_up,
            inline_task=True,
            lds_base=lds_holder,
            c_cache_modifier=SCOPE_DEV,
            swiglu_limit=float(swiglu_limit) if gate_up else 0.0,
            swiglu_oai=bool(swiglu_oai) and gate_up,
        )
        if block != 128:
            raise ValueError(f"expected a 4-wave shared GEMM block, got {block}")
        tasks.append(task)
        arena = max(arena, int(lay["arena"]))
    sfx = f"_sh{int(experts)}x{SI}_t{tm}x{tn}x{tk}b{nb}w{mw}"
    if swiglu_limit > 0:
        sfx += f"_cl{float(swiglu_limit):g}"
    if swiglu_oai:
        sfx += "oai"
    if w_scale_1x32:
        if H % tk or SI % tk:
            raise ValueError("1x32 shared weight scales need K divisible by tile_k")
        sfx += "s1"
    return tasks[0], tasks[1], sfx, arena


@device_fn
def bind(kc):
    """kc.sh_work (claim and run shared items) and kc.sh_wait_done (after
    bind_protocol)."""
    H, SE, SI = kc.H, kc.SE, kc.SI
    NTU, NTD, MTS, TMS, SH_BASE = kc.SH_NTU, kc.SH_NTD, kc.SH_MTS, kc.SH_TM, kc.SH_BASE
    SH_WORDS, COMPACT, STREAM = kc.SH_WORDS, kc.COMPACT, kc.STREAM
    PLAN_TAG, PLAN_W, PLAN_SLOT, GATE_P = (
        kc.PLAN_TAG,
        kc.PLAN_W,
        kc.PLAN_SLOT,
        kc.GATE_P,
    )
    addr_ctl, alive, bc, bid, gen = kc.addr_ctl, kc.alive, kc.bc, kc.bid, kc.gen
    is_t0, par, rsrc_ctl, stamp, tok = kc.is_t0, kc.par, kc.rsrc_ctl, kc.stamp, kc.tok
    spin_end, spin_fail = kc.spin_end, kc.spin_fail
    up_task, down_task = kc.sh_up, kc.sh_down
    # weight elements one scale byte covers: a 32x32 block, or 32 of a row
    W_SC = 32 if kc.SH_W1X32 else 1024
    a_x, a_xs, a_w1, a_w1s, a_w2, a_w2s, a_a2, a_a2s, a_out = kc.sh_args

    sh_va = addr_ctl + fx.Int64(SH_BASE * 4)
    rsrc_sh = create_buffer_resource_from_addr(sh_va, num_records_bytes=4 * SH_WORDS)
    mt = (tok + fx.Int32(TMS - 1)) // fx.Int32(TMS)
    n_sd = fx.Int32(SE * NTD) * mt
    # This CTA's XCC group (protocol.gemm_queue's XQ note) and its items:
    # every m-tile of n-tiles x, x + NXCC, ..., gate/up then down, m fastest,
    # so the group's CTAs read a weight slice through their one L2.
    xcc = bid & fx.Int32(NXCC - 1)
    nju = (fx.Int32(NTU + NXCC - 1) - xcc) // fx.Int32(NXCC)
    njd = (fx.Int32(NTD + NXCC - 1) - xcc) // fx.Int32(NXCC)
    n_up = fx.Int32(SE) * nju * mt
    total = n_up + fx.Int32(SE) * njd * mt
    head_va = addr_ctl + fx.Int64(shared_head_word(xcc, par) * 4)
    bc_claim = fx.Int64(bc + fx.Int32(BC_CLAIM))
    m64 = fx.Int64(tok)

    def plan_out():
        """t0: whether this CTA's plan replica tag or gate is set (a hint:
        the plan's own wait follows)."""
        if const_expr(PLAN_TAG and not COMPACT):
            w = fx.Int32(PLAN_W) + (bid & fx.Int32(127)) * fx.Int32(PLAN_SLOT)
            cur = _load_i32_dev(rsrc_ctl, w + fx.Int32(1))
        else:
            cur = _load_i32_dev(
                rsrc_ctl, fx.Int32(GATE_P) + bid * fx.Int32(GATE_STRIDE)
            )
        return fx.Int32((cur == gen).select(fx.Int32(1), fx.Int32(0)))

    def claim(check, first=False):
        """The CTA's next item; -1 (``check``) once its plan is out. One
        thread decides, so every wave takes the same branch. ``first``
        (SH_PLACE): no claim, and no item, for a CTA of the set placed past
        its group's gate/up items (the set starts at once, so the claim head
        would read 0 on every CTA: the place decides)."""
        if is_t0:
            if const_expr(first and kc.SH_PLACE and not check):
                v = total
                place = (bid - fx.Int32(int(kc.G) - int(kc.SH_CTAS))) // fx.Int32(NXCC)
                if place < n_up:
                    v = fx.Int32(comm_ops.atomic_add_agent(head_va, fx.Int32(1)))
            elif const_expr(check and not STREAM):
                v = fx.Int32(-1)
                if plan_out() == fx.Int32(0):
                    v = fx.Int32(comm_ops.atomic_add_agent(head_va, fx.Int32(1)))
            else:
                v = fx.Int32(comm_ops.atomic_add_agent(head_va, fx.Int32(1)))
            comm_ops.store_i32_lds(bc_claim, v)
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        return _uniform(comm_ops.load_i32_lds(bc_claim))

    def decode(c):
        """(gate/up?, (expert, m-tile) step e * mt + m, n-tile) of item c."""
        is_up = c < n_up
        v = fx.Int32(is_up.select(c, c - n_up))
        nj = fx.Int32(is_up.select(nju, njd))
        per_e = nj * mt
        per_e = fx.Int32((per_e > fx.Int32(0)).select(per_e, fx.Int32(1)))
        e = v // per_e
        r = v - e * per_e
        j = r // mt
        m = r - j * mt
        return is_up, e * mt + m, xcc + j * fx.Int32(NXCC)

    def up_item(q, n):
        e = q // mt
        m = q - e * mt
        e64 = fx.Int64(e)
        up_task(
            fx.recast_iter(fx.Int8, a_a2) + e64 * m64 * fx.Int64(SI),
            fx.recast_iter(fx.Int8, a_x),
            fx.recast_iter(fx.Int8, a_w1) + e64 * fx.Int64(2 * SI * H),
            fx.recast_iter(fx.Int8, a_xs),
            fx.recast_iter(fx.Int8, a_w1s) + e64 * fx.Int64(2 * SI * H // W_SC),
            tok,
            fx.Int32(2 * SI),
            fx.Int32(H),
            fx.Int32(H // 32),
            fx.Int32(H),
            fx.Int32(SI),
            fx.recast_iter(fx.Int8, a_a2s) + e64 * m64 * fx.Int64(SI // 32),
            m,
            n,
            fx.Int32(0),
        )
        # Every wave's a2 / e8m0 stores (SCOPE_DEV) retired: count it.
        rocdl.s_wait_storecnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        if is_t0:
            line = fx.Int32(SU_LINE0) + e * fx.Int32(MTS) + m
            cnt_va = sh_va + fx.Int64(line) * fx.Int64(SH_LINE * 4)
            old = fx.Int32(comm_ops.atomic_add_agent(cnt_va, fx.Int32(1)))
            if old == fx.Int32(NTU - 1):
                buffer_store(
                    gen,
                    rsrc_sh,
                    line * fx.Int32(SH_LINE) + fx.Int32(SH_READY),
                    cache_modifier=SCOPE_DEV,
                )
                comm_ops.atomic_add_agent(cnt_va, fx.Int32(-NTU))

    def down_item(q, n):
        e = q // mt
        m = q - e * mt
        e64 = fx.Int64(e)
        rdy_w = (fx.Int32(SU_LINE0) + e * fx.Int32(MTS) + m) * fx.Int32(
            SH_LINE
        ) + fx.Int32(SH_READY)
        cur = _uniform(_load_i32_dev(rsrc_sh, rdy_w))
        t_end = spin_end()
        live = fx.Int32(1)
        while (cur != gen) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(POLL_SLEEP)
            cur = _uniform(_load_i32_dev(rsrc_sh, rdy_w))
            live = alive(t_end)
        if cur != gen:
            spin_fail(SH_SITE)
        out_e = fx.recast_iter(fx.Int8, a_out) + e64 * m64 * fx.Int64(H * 2)
        down_task(
            out_e,
            fx.recast_iter(fx.Int8, a_a2) + e64 * m64 * fx.Int64(SI),
            fx.recast_iter(fx.Int8, a_w2) + e64 * fx.Int64(H * SI),
            fx.recast_iter(fx.Int8, a_a2s) + e64 * m64 * fx.Int64(SI // 32),
            fx.recast_iter(fx.Int8, a_w2s) + e64 * fx.Int64(H * SI // W_SC),
            tok,
            fx.Int32(H),
            fx.Int32(SI),
            fx.Int32(SI // 32),
            fx.Int32(SI),
            fx.Int32(H),
            out_e,
            m,
            n,
            fx.Int32(0),
        )
        # The task waited its TDM output store before its closing barrier.
        if is_t0:
            old = fx.Int32(comm_ops.atomic_add_agent(sh_va, fx.Int32(1)))
            if old == n_sd - fx.Int32(1):
                buffer_store(gen, rsrc_sh, fx.Int32(SH_READY), cache_modifier=SCOPE_DEV)
                comm_ops.atomic_add_agent(sh_va, fx.Int32(0) - n_sd)

    def work(pre):
        """Claim and run shared items until none is left (or, ``pre``, the
        plan is out); returns 1 if it stopped for the plan."""
        n_items = fx.Int32(0)
        c = claim(pre, first=True)
        while (c >= fx.Int32(0)) & (c < total):
            n_items = n_items + fx.Int32(1)
            is_up, q, n = decode(c)
            if is_up:
                up_item(q, n)
            else:
                down_item(q, n)
            c = claim(pre)
        stamp(TR_SH0 if pre else TR_SH1)
        if const_expr(not pre):
            stamp(TR_SH2, fx.Int64(n_items))
        return fx.Int32((c < fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))

    def wait_done():
        """Wave 0 of CTA 0: the last down tile retired (before the reduce
        gates)."""
        if n_sd > fx.Int32(0):
            cur = _uniform(_load_i32_dev(rsrc_sh, fx.Int32(SH_READY)))
            t_end = spin_end()
            live = fx.Int32(1)
            while (cur != gen) & (live != fx.Int32(0)):
                fx.rocdl.s_sleep(1)
                cur = _uniform(_load_i32_dev(rsrc_sh, fx.Int32(SH_READY)))
                live = alive(t_end)
            if cur != gen:
                spin_fail(SH_SITE)

    kc.sh_work, kc.sh_wait_done = work, wait_done
