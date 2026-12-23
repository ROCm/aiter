# SPDX-License-Identifier: MIT
"""Fused shared experts of MegaMoEInternode (rank-local, no communication).

``forward(..., fused_shared_experts=N)`` adds N shared experts to the routed
output: out[t] = bf16(sum_routed_parts_f32[t] + sum_j sh_out[j][t]), with
sh_out[j][t] = bf16(w[t, j] * (act(x[t] W1_j) W2_j)) computed by this rank on
its own rows. The shared experts are outside the routing and the cross-rank
layout: nothing here touches the window, the rail or a peer.

Work units (one CTA each, 8 waves), claimed from rank-local counters:

* GEMM1 unit (j, n-block, m-tile): ``_gemm1_body_m16`` on BM input rows read
  straight from the rail records (A = MX x, row stride REC_BYTES) against
  W1_j's 256 gate/up columns; the activation and its requantization are the
  routed GEMM1's epilogue (a8w4: BF16 then MXFP8, a4w4: MXFP4). h1 goes to
  ``sh_h1`` write-through (SC0|SC1). Units are n-block major within an expert
  so concurrent CTAs share W1 columns.
* GEMM2 unit (j, n-block pair, m-tile): ``gemm2_compute_pipe`` on that m-tile's
  h1 (A loads with SC1, device scope) against W2_j; each row is weighted by
  w[t, j] and stored BF16 write-through into ``sh_out[j]``.

All GEMM1 units come before all GEMM2 units in claim order, so a GEMM2 unit
only waits for GEMM1 units that are already claimed by running CTAs, and a
shared unit never waits for anything outside the shared experts: no cycle
with the routed protocol.
"split" claims the GEMM1 units at the "pre" site and the GEMM2 units at the
"post" site from a second head: every pre-site CTA drains its GEMM1 claims
before Stage1, which the post site (Stage2) runs after, so a GEMM2 unit again
only waits for GEMM1 units claimed by CTAs that run them.
With a pre-site unit budget, pre drains a prefix of the GEMM1 jobs; post
claims the remaining GEMM1 jobs before its first GEMM2 job. Each head still
gets exactly one terminal claim per participating CTA, even on empty calls.

Synchronization (same rank, ISA-level): every data store is SC0|SC1
(write-through past L2) and is drained by ``s_waitcnt vmcnt(0)`` in every wave
before the CTA barrier that precedes thread 0's agent-scope count atomic
(release). Readers poll the generation-tagged ready word with a system-scope
monotonic load and read the data with SC1 loads (device scope: they miss L1
and do not hit a stale L2 line), so no buffer_inv / buffer_wbl2 is needed.
Counters each sit on their own 128-byte line; the last arriver rewinds its
counter to 0 and publishes the generation. The claim head is reset by the
claimant that takes the last value (``units + participants - 1``): every
participating CTA claims until it gets a value past the units, exactly once,
so that claim is the last increment of the launch. Ready words carry the
generation, so graph replays and interleaved N=0 calls (which never touch
these buffers) see no stale state.

On the striped split schedule, XCD y claims n-blocks y, y+8, ... over all
m-tiles, then steals. Each site has eight cache-line-separated heads. Here
the site's original head counts departures instead of jobs: its last CTA
rewinds all eight heads once no other claimant can still access them.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import buffer_ops
from ..mxfp4_gemm_common import k_tiles_total_for, lds_typed_ptr, lds_vec_load
from . import communication as comm2
from .gemm import _bm_constants, _gemm1_body_m16
from .gemm2_pipe import a2_scale_lds_bytes, gemm2_compute_pipe
from .mega_moe_internode_config import select_gemm2_a_look

__all__ = [
    "SHARED_MODES",
    "SHARED_POST_FROM_MTPR",
    "SHARED_QUANTS",
    "SH_BM",
    "build_shared_experts",
    "shared_bm",
    "shared_epilogue_lds",
    "shared_g2_bn_fit",
    "shared_workspace_layout",
]

# Rows of a shared m-tile (GEMM1 and GEMM2) are a multiple of this; see shared_bm.
SH_BM = 32
# m-tile rows _gemm1_body_m16 / gemm2_compute_pipe build.
_SH_BMS = (32, 64, 96, 128)


def shared_bm(mtpr: int, gemm1_bm: int, tuned_bm: int = 0) -> int:
    """Rows of a shared m-tile: the tune table's ``shared_bm`` if set, else the
    routed GEMM1 job's rows (32 x tile_group, the tuned GEMM1 tile of this
    shape); at most the rank's rows rounded up to 32. Every m-tile re-reads all
    of W1_j / W2_j, so the shared GEMMs want the tallest tile the GEMM1 body
    runs well at for this shape. With FP8 weights (W1 twice the FP4 bytes) a
    taller tile than the routed one also keeps the GEMM1 units (N blocks x
    m-tiles) within the CTAs that drain them at the "pre" site: a second wave of
    units delays the routed GEMM1."""
    rows = (int(mtpr) + SH_BM - 1) // SH_BM * SH_BM
    bm = min(int(tuned_bm) or int(gemm1_bm), rows)
    if bm not in _SH_BMS:
        raise ValueError(f"shared m-tile rows {bm} not in {_SH_BMS}")
    return bm


# Padding (f32) of an epilogue slab row: keeps a wave's 16 staged rows on
# distinct LDS banks (as stage2.LDS_ROW_PAD).
_LDS_ROW_PAD = 4


def shared_epilogue_lds(bm: int, g2_bn: int) -> int:
    """LDS of the shared GEMM2 epilogue: both 4-wave halves CShuffle their
    f32 BM x g2_bn tile at once, one slab each."""
    return 2 * int(bm) * (int(g2_bn) + _LDS_ROW_PAD) * 4


def shared_g2_bn_fit(bm: int, g2_bn: int, lds_max: int = 160 * 1024) -> int:
    """The largest of g2_bn, g2_bn/2, ... (>= 64) whose epilogue slabs fit the
    CU's LDS with the claim mailbox. Halving the n-block beats CShuffling the
    halves in turn on one slab: K3 a8w4 EP16 TPR512, BM 96: bn 128 two
    slabs 619 us vs bn 256 one slab 703 us (min-rank, bitwise-equal output)."""
    bn = int(g2_bn)
    while bn > 64 and shared_epilogue_lds(bm, bn) + 32 > lds_max:
        bn //= 2
    return bn


# GEMM1 tile: K step and N block of the routed GEMM1 (stage1 BK, layout block_n).
_G1_BK = 256
_G1_BN = 256
# "pre": CTAs drain the shared units right after their Stage1 protocol roles,
# before the GEMM1 ready-queue loop (overlaps the rail dispatch). "post": the
# non-QP-owner CTAs drain them in Stage2 part 2 before the combine. "split":
# the GEMM1 units at the "pre" site, the GEMM2 units at the "post" site (each
# site claims from its own head).
SHARED_MODES = ("pre", "post", "split")
# Arrival words the gate-site drain peeks at: one per node peer (Stage2's
# per-GPU arrival flags; the striped schedule needs 8 GPUs per node).
_GATE_FLAGS = 8
# Shared-expert weight formats (MX, 1x32 E8M0 scales; activations are the
# operator's MXFP8): "a8w4" FP4 weights in the routed layouts, "a8w8" FP8
# weights, W1 and W2 both laid out by shuffle_weight(16, 16) (see
# MegaMoEInternode.prepare_shared_weights). Value: the GEMM bodies' b_dtype.
SHARED_QUANTS = {"a8w4": "fp4", "a8w8": "fp8"}
# Host rule: "post" from this many tokens per rank (and on the split path).
# From 256 tokens the pre units no longer hide in the dispatch wait of the
# busiest rank once routing is uneven (random / zipf / mixed skew), while on eplb
# post is level with pre; at 128 tokens pre stays ahead.
SHARED_POST_FROM_MTPR = 256
_LINE = 128
# Poll back-off (s_sleep units) of the shared ready words.
_SLEEP = 8
# Write-through stores (pre-gfx12 cache policy): SC0 | SC1.
_WT = 17
# Device-scope loads: SC1.
_SC1 = 16


def _align(v, a):
    return (int(v) + a - 1) // a * a


def shared_workspace_layout(
    *,
    n_max: int,
    mtpr: int,
    hidden: int,
    inter: int,
    a_dtype: str,
    bm: int,
    striped: bool = False,
) -> dict:
    """Byte offsets of the rank-private shared-expert workspace (one allocation).

    h1q [n_max, rows, inter (fp8) | inter/2 (fp4)], h1s [n_max, rows/32 chunks
    in GEMM2's A-scale layout] with rows = mtpr rounded up to ``bm`` (the
    m-tile rows: GEMM1 stores whole m-tiles, GEMM2 reads them),
    out [n_max, mtpr, hidden] BF16, then the sync
    words: claim head, GEMM2 done count, the done generation and the
    "split" GEMM2 claim head on their own lines, the per-(j, m-tile) ready generations, and the per-(j, m-tile)
    GEMM1 counts one line each. ``mtpr`` below 32 still gets whole 32-row
    m-tiles (h1 rows padded; GEMM1 clamps the A-scale rows, see
    build_shared_experts).
    """
    kg2 = inter if a_dtype == "fp8" else inter // 2
    bm = int(bm)
    if bm not in _SH_BMS:
        raise ValueError(f"shared m-tile rows {bm} not in {_SH_BMS}")
    mtiles = (mtpr + bm - 1) // bm
    rows = mtiles * bm
    lay = {
        "n_max": int(n_max),
        "mtpr": int(mtpr),
        "mtiles": mtiles,
        "kg2": kg2,
        "bm": bm,
    }
    off = 0
    lay["h1q"], lay["h1q_plane"] = off, rows * kg2
    off = _align(off + n_max * rows * kg2, 256)
    lay["h1s"], lay["h1s_plane"] = off, rows * (inter // 32)
    off = _align(off + n_max * rows * (inter // 32), 256)
    lay["out"], lay["out_plane"] = off, mtpr * hidden * 2
    off = _align(off + n_max * mtpr * hidden * 2, 256)
    lay["sync"] = off
    lay["head"] = off
    lay["g2cnt"] = off + _LINE
    lay["done"] = off + 2 * _LINE
    lay["head2"] = off + 3 * _LINE  # "split": the GEMM2 units' claim head
    lay["ready"] = off + 4 * _LINE
    off = _align(lay["ready"] + n_max * mtiles * 4, _LINE)
    lay["g1cnt"] = off
    off += n_max * mtiles * _LINE
    if striped:
        lay["stripes"] = off
        off += 16 * _LINE
    lay["sync_bytes"] = off - lay["sync"]
    lay["bytes"] = _align(off, 256)
    return lay


def build_shared_experts(
    *,
    n: int,
    mode: str,
    participants: int,
    layout: dict,
    hidden: int,
    inter: int,
    a_dtype: str,
    rec_bytes: int,
    g2_bn: int,
    act: str,
    swiglu_limit,
    situ_beta: float,
    situ_linear_beta: float,
    w_dtype: str = "fp4",
    participants_post: int = 0,
    remat: bool = False,
    pre_units: int = 0,
    g1_ahead: bool = False,
    internode_only_ids_off: int = -1,
    ext_act: bool = False,
    gate: bool = False,
):
    """Device hooks for ``n`` shared experts; see the module docstring.

    ``internode_only_ids_off`` >= 0 (stage1 internode_only): the records are not in token
    order; row r's token is the high half of the ids word at byte
    ``r * rec_bytes + internode_only_ids_off`` of the records, and GEMM2 stores
    row r's output (weighted by that token's w) at the token's row. Rows
    [0, tokens) are exactly the call's tokens, so GEMM1 is unchanged.

    ``ext_act`` (quant='a4w4' with shared_quant='a8w8'): GEMM1's A operand is
    the caller-supplied dense FP8 activation (``args.act_q``/``args.act_s``,
    the caller's own unpadded ``[tokens, ...]`` tensors) instead of the routed records
    (``args.rec_q``/``args.rec_s``). That buffer is in token order, so the
    host never pairs it with ``internode_only_ids_off >= 0``: row r is token r
    end to end, whatever order the routed records use.

    Returns ``SimpleNamespace(lds_bytes, drain_pre, drain, combine_wait,
    combine_loads)``: ``drain_pre(lds_ptr, gen, args)`` (modes "pre" / "split",
    else None) runs on every thread of each of the ``participants`` CTAs at the
    "pre" site, ``drain(lds_ptr, gen, args)`` (modes "post" / "split", else
    None) on every thread of each post-site CTA (``participants``, or
    ``participants_post`` in "split"), exactly once per CTA and launch;
    ``combine_wait(gen, args)`` on thread 0 of a combine CTA before its
    barrier; ``combine_loads(token, col, args)`` returns the N i32x4 (8 BF16)
    loads of sh_out[j][token][col:col+8] (zero past the call's rows).
    ``args`` holds the runtime values (records, weights, workspace, tokens).

    ``gate`` ("split" only): also return ``drain_gate(lds_ptr, gen, args,
    flags_ptr) -> departed``, run by the post-site CTAs in Stage2's arrival
    wait, before ``drain(..., departed=departed)``. While any of the
    ``_GATE_FLAGS`` i64 arrival words at ``flags_ptr`` is below ``gen`` it
    claims GEMM2 units from the same head as ``drain`` (no pre-site budget). Striped: it never
    departs; the CTA's ``drain`` claims what is left and departs once, so the
    stripes are rewound only after every participant left its gate loop.
    Plain head: it claims only while a relaxed peek of the head is below the
    units; a claim that still lands past them is the CTA's one terminal claim
    (``departed`` 1, its ``drain`` then claims nothing).
    """
    n, participants = int(n), int(participants)
    if not 1 <= n <= int(layout["n_max"]):
        raise ValueError(
            f"fused_shared_experts must be in [1, {layout['n_max']}], got {n}"
        )
    if mode not in SHARED_MODES:
        raise ValueError(f"shared mode must be one of {SHARED_MODES}, got {mode!r}")
    participants_post = int(participants_post)
    if participants <= 0 or (mode == "split" and participants_post <= 0):
        raise ValueError("shared experts need participating CTAs")
    is_f8 = a_dtype == "fp8"
    if w_dtype not in SHARED_QUANTS.values() or (w_dtype == "fp8" and not is_f8):
        raise ValueError(
            f"shared weights {w_dtype!r} need FP8 activations (a8w8 / a8w4)"
        )
    n_max, mtiles_max = int(layout["n_max"]), int(layout["mtiles"])
    # Capacity below one 32-row m-tile (max_tok_per_rank 8 / 16): the m-tile's
    # rows past the capacity would read A scales past the records' rows; clamp
    # them to row 0 (the A payload is already bounded at the call's tokens by
    # its buffer descriptor; those rows' outputs are never stored).
    clamp = int(layout["mtpr"]) < SH_BM and not ext_act
    BM = int(layout["bm"])
    nb1 = (2 * inter) // _G1_BN  # GEMM1 n-blocks
    g2_bn = int(g2_bn)
    if hidden % (2 * g2_bn):
        raise ValueError(
            f"hidden {hidden} must hold whole GEMM2 n-block pairs of {g2_bn}"
        )
    np2 = hidden // g2_bn // 2  # GEMM2 n-block pairs (one CTA unit each)
    # LDS: the larger of the two bodies, then the claim mailbox word.
    kh_g1 = _G1_BK if is_f8 else _G1_BK // 2
    g1_lds = _bm_constants(BM, _G1_BN, kh_g1, k_tiles_total_for(hidden, _G1_BK))[3]
    kh_g2 = 256 if is_f8 else 128
    g2_as_off = 3 * BM * kh_g2
    g2_lds = max(
        shared_epilogue_lds(BM, g2_bn), g2_as_off + a2_scale_lds_bytes(BM, inter, 8)
    )
    mbox_off = _align(max(g1_lds, g2_lds), 16)
    lds_bytes = mbox_off + 16
    a_look = select_gemm2_a_look(BM)
    swiglu_limit = None if swiglu_limit in (None, 0, 0.0) else float(swiglu_limit)
    L = layout

    def _ws(args, name):
        return fx.Int64(args.ws) + fx.Int64(int(L[name]))

    def _published_gen(gen32):
        if const_expr(remat):
            return fx.Int32(
                llvm.inline_asm(
                    T.i32,
                    [gen32.ir_value()],
                    "v_mov_b32 $0, $1",
                    "=v,s",
                    has_side_effects=True,
                )
            )
        return gen32

    @flyc.jit
    def _g1_unit(lds_ptr, gen32, u, mt_n, args, lane, wave, tx):
        g1_n = mt_n * fx.Int32(nb1)
        j = u // g1_n
        r = u - j * g1_n
        nb = r // mt_n
        mt = r - nb * mt_n
        ktrace.range_push("S1 shared g1", u)
        if const_expr(remat or g1_ahead):
            lane = fx.Int32(
                llvm.inline_asm(
                    T.i32, [tx.ir_value()], "", "=v,0", has_side_effects=True
                )
            ) & fx.Int32(63)
        # ext_act: A is the caller's dense, unpadded [tokens, hidden] buffer:
        # dense-row defaults, scale rows clamped to tokens (as_clamp_rows).
        a_q, a_s = (
            (args.act_q, args.act_s)
            if const_expr(ext_act)
            else (args.rec_q, args.rec_s)
        )
        _gemm1_body_m16(
            lds_ptr,
            a_q,
            a_s,
            args.w1,
            args.w1s,
            fx.Int64(0),
            None,
            _ws(args, "h1q") + fx.Int64(j) * fx.Int64(int(L["h1q_plane"])),
            _ws(args, "h1s") + fx.Int64(j) * fx.Int64(int(L["h1s_plane"])),
            mt * fx.Int32(nb1) + nb,
            lane,
            wave,
            args.tokens,
            BM=BM,
            BN=_G1_BN,
            BK=_G1_BK,
            K=hidden,
            N_OUT=2 * inter,
            NE=n_max,
            act=act,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            a_dtype=a_dtype,
            lane_remat=is_f8,
            expert=j,
            b_dtype=w_dtype,
            a_group_ahead=g1_ahead and is_f8,
            **(
                {"as_clamp_rows": True}
                if ext_act
                else {
                    "a_row_bytes": rec_bytes,
                    "as_row_dw": rec_bytes // 4,
                    **({"as_clamp_rows": True} if clamp else {}),
                }
            ),
        )
        # Release: every wave's write-through h1 stores retire, then one count.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tx == fx.Int32(0):
            slot = j * fx.Int32(mtiles_max) + mt
            cnt = _ws(args, "g1cnt") + fx.Int64(slot) * fx.Int64(_LINE)
            old = comm2.atomic_add_agent_deferred(cnt, fx.Int32(1))
            if old == fx.Int32(nb1 - 1):
                # Last GEMM1 unit of (j, m-tile): rewind, then publish.
                comm2.store_i32_global_system_relaxed(cnt, fx.Int32(0))
                comm2.store_i32_global_system_relaxed(
                    _ws(args, "ready") + fx.Int64(slot) * fx.Int64(4),
                    _published_gen(gen32),
                )
        ktrace.range_pop()

    @flyc.jit
    def _epilog(lds_i32, accm, n_block_idx, m_row, j, args, lane, wave):
        """CShuffle the BM x 2*g2_bn tile (waves 0-3 / 4-7: one n-block each)
        and store bf16(acc * w[t, j]) rows write-through into sh_out[j]; rows
        past the call's tokens fall outside the store and weight descriptors."""
        wn = g2_bn // 4
        pitch = g2_bn + _LDS_ROW_PAD
        num_acc_n = wn // 16
        half = wave // fx.Int32(4)
        w4 = wave % fx.Int32(4)
        slab = lds_i32 + half * fx.Int32(BM * pitch * 4)
        lds_f = lds_typed_ptr(slab, T.f32)
        ld16 = lane // fx.Int32(16)
        lm16 = lane % fx.Int32(16)
        tpr = g2_bn // 8
        rpw = 64 // tpr
        rpp = 4 * rpw
        # Opaque per-unit zero: keeps the lane row/LDS addresses inside the
        # claim loop (as loop invariants LICM hoists them to kernel entry,
        # live across both GEMM bodies).
        opq = (n_block_idx < fx.Int32(0)).select(n_block_idx, fx.Int32(0))
        row0 = w4 * fx.Int32(rpw) + lane // fx.Int32(tpr) + opq
        col = (lane % fx.Int32(tpr)) * fx.Int32(8)
        tokens = args.tokens
        twords = []
        if const_expr(internode_only_ids_off >= 0):
            rec_rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(args.rec_q))
            for it in range_constexpr(BM // rpp):
                grow0 = m_row + row0 + fx.Int32(it * rpp)
                in_rows0 = grow0 < tokens
                twords.append(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            rec_rsrc,
                            in_rows0.select(grow0, fx.Int32(0))
                            * fx.Int32(rec_bytes // 4)
                            + fx.Int32(internode_only_ids_off // 4),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                )
        for i in range_constexpr(BM // 16):
            row_base = fx.Int32(i * 16) + ld16 * fx.Int32(4)
            for jj in range_constexpr(num_acc_n):
                col_s = w4 * fx.Int32(wn) + fx.Int32(jj * 16) + lm16
                vec = fx.Vector(accm[i][jj])
                for v in range_constexpr(4):
                    lds_f[(row_base + fx.Int32(v)) * fx.Int32(pitch) + col_s] = (
                        fx.Float32(vec[v])
                    )
        fx.barrier()
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            _ws(args, "out") + fx.Int64(j) * fx.Int64(int(L["out_plane"])),
            num_records_bytes=tokens * fx.Int32(hidden * 2),
        )
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(args.wts), num_records_bytes=tokens * fx.Int32(n * 4)
        )
        rows = []
        for it in range_constexpr(BM // rpp):
            row = row0 + fx.Int32(it * rpp)
            grow = m_row + row
            if const_expr(internode_only_ids_off >= 0):
                # Record row -> token (rows past the call's tokens keep their
                # index and stay outside the store / weight descriptors).
                in_rows = grow < tokens
                grow = in_rows.select(twords[it].shrui(fx.Int32(16)), grow)
            w = fx.Float32(
                buffer_ops.buffer_load(
                    w_rsrc, grow * fx.Int32(n) + j, vec_width=1, dtype=T.f32
                )
            )
            rows.append((row, grow, w))
        for k in range_constexpr(len(rows)):
            row, grow, w = rows[k]
            v8 = fx.Vector(
                lds_vec_load(
                    slab,
                    (row * fx.Int32(pitch) + col) * fx.Int32(4),
                    fx.Vector.make_type(8, fx.Float32),
                    fx.Float32,
                    align=16,
                )
            )
            pk = fx.Vector.from_elements(
                [v8[i] * w for i in range_constexpr(8)], fx.Float32
            ).to(fx.BFloat16)
            boff = (
                grow * fx.Int32(hidden) + n_block_idx * fx.Int32(g2_bn) + col
            ) * fx.Int32(2)
            buffer_ops.buffer_store(
                fx.Vector(pk).bitcast(fx.Int32),
                out_rsrc,
                boff,
                cache_modifier=_WT,
                offset_is_bytes=True,
            )

    # FP8 W2 fragments are twice the FP4 ones: 2 stages keep the same B bytes
    # in registers as 4 FP4 stages (4 spills 23-27 VGPRs at TPR 128/1024).
    # With a_look (BM >= 64) those VGPRs hold a ring of 4 K halves instead
    # (B 1.5 K steps ahead instead of 1; same spills, bitwise-equal output;
    # 6 halves spilled 25 VGPRs in GEMM1 at TPR 1024).
    g2_b_stages = 2 if w_dtype == "fp8" else 4
    g2_hring = 4 if w_dtype == "fp8" and a_look > 0 else 0

    @flyc.jit
    def _g2_unit(lds_ptr, gen32, v, mt_n, g2_total, args, lane, wave, tx):
        g2_n = mt_n * fx.Int32(np2)
        j = v // g2_n
        r = v - j * g2_n
        npair = r // mt_n
        mt = r - npair * mt_n
        ktrace.range_push("S1 shared g2", v)
        lds_i32 = fx.Int32(fx.ptrtoint(lds_ptr))
        ready = _ws(args, "ready") + fx.Int64(j * fx.Int32(mtiles_max) + mt) * fx.Int64(
            4
        )

        def _ready():
            # W2 prologue loads are in flight; wait for this m-tile's GEMM1.
            ktrace.range_push("wait:shared h1", v)
            if tx == fx.Int32(0):
                rv = fx.Int32(comm2.load_i32_global_system_relaxed(ready))
                while rv != gen32:
                    fx.rocdl.s_sleep(_SLEEP)
                    rv = fx.Int32(comm2.load_i32_global_system_relaxed(ready))
            fx.barrier()
            ktrace.range_pop()

        m_row = mt * fx.Int32(BM)
        accm, _m_row, n_block_idx, _n_out = gemm2_compute_pipe(
            lds_i32,
            _ws(args, "h1s") + fx.Int64(j) * fx.Int64(int(L["h1s_plane"])),
            args.w2,
            args.w2s,
            fx.Int64(0),
            _ws(args, "h1q") + fx.Int64(j) * fx.Int64(int(L["h1q_plane"])),
            fx.Int32(0),
            npair * fx.Int32(2) + wave // fx.Int32(4),
            lane,
            wave,
            fx.Int32(inter),
            fx.Int32(hidden),
            BM=BM,
            BN=g2_bn,
            BK=256,
            INTER_MAX=inter,
            aStages=3,
            explicit_a_row=m_row,
            NW=8,
            a_dtype=a_dtype,
            b_stages=g2_b_stages,
            ready_fn=_ready,
            as_lds_off=g2_as_off,
            a_look=a_look,
            expert=j,
            a_aux=_SC1,
            b_dtype=w_dtype,
            b_hring=g2_hring,
        )
        _epilog(lds_i32, accm, n_block_idx, m_row, j, args, lane, wave)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tx == fx.Int32(0):
            cnt = _ws(args, "g2cnt")
            old = comm2.atomic_add_agent_deferred(cnt, fx.Int32(1))
            if old == g2_total - fx.Int32(1):
                comm2.store_i32_global_system_relaxed(cnt, fx.Int32(0))
                comm2.store_i32_global_system_relaxed(
                    _ws(args, "done"), _published_gen(gen32)
                )
        ktrace.range_pop()

    def _make_drain(units: str, parts: int, head_name: str, at_gate: bool = False):
        # units: "all" (GEMM1 then GEMM2 claims), "g1" or "g2" (one kind only).
        # at_gate: the arrival-wait variant (see ``gate`` in the docstring).
        striped = n == 1 and mode == "split" and not pre_units and "stripes" in L
        blocks = nb1 if units == "g1" else np2
        if at_gate and units != "g2":
            raise ValueError("the arrival-gate shared drain claims GEMM2 units only")

        @flyc.jit
        def _claim_stripe(args, mt_n, total, head):
            own = fx.Int32(comm2.hw_xcc_id()) & fx.Int32(7)
            base = _ws(args, "stripes") + fx.Int64(0 if units == "g1" else 8 * _LINE)
            stripes = [
                (own + fx.Int32(idx)) & fx.Int32(7) for idx in range_constexpr(8)
            ]
            addresses = [
                base + fx.Int64(stripe) * fx.Int64(_LINE) for stripe in stripes
            ]
            seen = [
                fx.Int32(comm2.load_i32_global_system_relaxed(addr))
                for addr in addresses
            ]
            job = total
            for idx in range_constexpr(8):
                stripe = stripes[idx]
                limit = ((fx.Int32(blocks + 7) - stripe) >> fx.Int32(3)) * mt_n
                if (job == total) & (seen[idx] < limit):
                    ticket = fx.Int32(
                        comm2.atomic_add_agent_deferred(addresses[idx], fx.Int32(1))
                    )
                    if ticket < limit:
                        job = ticket + (stripe + fx.Int32(7) * (ticket // mt_n)) * mt_n
            if const_expr(not at_gate):  # noqa: SIM102
                if job == total:
                    departed = comm2.atomic_add_agent_deferred(head, fx.Int32(1))
                    if departed == fx.Int32(parts - 1):
                        for idx in range_constexpr(8):
                            comm2.store_i32_global_system_relaxed(
                                base + fx.Int64(idx * _LINE), fx.Int32(0)
                            )
                        comm2.store_i32_global_system_relaxed(head, fx.Int32(0))
            return job

        @flyc.jit
        def drain(lds_ptr, gen, args, flags_ptr=None, departed=None):
            # at_gate: returns 1 if this CTA made its terminal claim here (plain
            # head only); the post site then gets it as ``departed`` and claims
            # nothing, so each participant still claims past the end once.
            tx = fx.Int32(fx.thread_idx.x)
            lane = tx & fx.Int32(63)
            wave = fx.Int32(rocdl.readfirstlane(T.i32, (tx // fx.Int32(64)).ir_value()))
            # Uniform: as a VGPR the generation lived across both GEMM bodies and
            # spilled to scratch in the "pre" kernel (scratch_store/load
            # around the ready-word publish).
            gen32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(gen).ir_value()))
            mt_n = (args.tokens + fx.Int32(BM - 1)) // fx.Int32(BM)
            g1_total = mt_n * fx.Int32(nb1 * n)
            g2_total = mt_n * fx.Int32(np2 * n)
            # Claims [0, g1_lim) are GEMM1 units, [g1_lim, total) GEMM2 units.
            g1_lim = fx.Int32(0) if const_expr(units == "g2") else g1_total
            if const_expr(pre_units):
                prefix = (g1_total < fx.Int32(pre_units)).select(
                    g1_total, fx.Int32(pre_units)
                )
                g1_lim = prefix if const_expr(units == "g1") else g1_total - prefix
            total = g1_lim if const_expr(units == "g1") else g1_lim + g2_total
            last_claim = total + fx.Int32(parts - 1)
            head = _ws(args, head_name)
            mbox = fx.add_offset(fx.recast_iter(fx.Int32, lds_ptr), mbox_off // 4)
            mbox_view = fx.make_view(mbox, fx.make_layout(1, 1))
            ktrace.range_push("S shared gate" if at_gate else "S shared drain")
            # The caller's last LDS use (Stage1 roles / kernel1) is done CTA-wide.
            fx.barrier()
            go = fx.Int32(1)
            if const_expr(departed is not None):
                go = (departed == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
            left = fx.Int32(0)
            while go != fx.Int32(0):
                if tx == fx.Int32(0):
                    if const_expr(at_gate):
                        # Relaxed peek at the arrival words (the caller's
                        # blocking wait and acquire follow). Open, or no unit
                        # left: -1, no claim.
                        closed = fx.Int32(0)
                        for _p in range_constexpr(_GATE_FLAGS):
                            word = fx.Int64(
                                comm2.load_i64_global_system_relaxed(
                                    flags_ptr + fx.Int64(_p * 8)
                                )
                            )
                            closed = closed | (word < fx.Int64(gen)).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        u0 = fx.Int32(-1)
                        if const_expr(striped):
                            if closed != fx.Int32(0):
                                u0 = _claim_stripe(args, mt_n, total, head)
                                if u0 == total:
                                    u0 = fx.Int32(-1)
                        else:
                            peek = fx.Int32(comm2.load_i32_global_system_relaxed(head))
                            if (closed != fx.Int32(0)) & (peek < total):
                                u0 = fx.Int32(
                                    comm2.atomic_add_agent_deferred(head, fx.Int32(1))
                                )
                    elif const_expr(striped):
                        u0 = _claim_stripe(args, mt_n, total, head)
                    else:
                        u0 = comm2.atomic_add_agent_deferred(head, fx.Int32(1))
                    fx.ptr_store(Vec.from_elements([u0], fx.Int32), mbox)
                    if const_expr(not striped):  # noqa: SIM102
                        if u0 == last_claim:
                            comm2.store_i32_global_system_relaxed(head, fx.Int32(0))
                fx.barrier()
                u = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, fx.Int32(Vec(mbox_view.load())[0]).ir_value()
                    )
                )
                if const_expr(units != "g2"):  # noqa: SIM102
                    if u < g1_lim:
                        job = u + prefix if const_expr(units == "remaining") else u
                        _g1_unit(lds_ptr, gen32, job, mt_n, args, lane, wave, tx)
                if const_expr(units != "g1"):  # noqa: SIM102
                    if (u >= g1_lim) & (u < total):
                        _g2_unit(
                            lds_ptr,
                            gen32,
                            u - g1_lim,
                            mt_n,
                            g2_total,
                            args,
                            lane,
                            wave,
                            tx,
                        )
                # Every unit ends with a CTA barrier, so the next claim's mailbox
                # store cannot overtake a wave still reading this one.
                if const_expr(at_gate):
                    left = (u >= total).select(fx.Int32(1), left)
                    go = ((u >= fx.Int32(0)) & (u < total)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                else:
                    go = (u < total).select(fx.Int32(1), fx.Int32(0))
            fx.barrier()
            ktrace.range_pop()
            return left

        return drain

    drain_pre = drain = drain_gate = None
    if gate:
        if mode != "split":
            raise ValueError("the arrival-gate shared drain is a split-mode site")
        if pre_units:
            # The post claims start with the remaining GEMM1 units; one claimed
            # at the gate delays Phase 1.
            raise ValueError(
                "the arrival-gate shared drain needs split without a pre-site budget"
            )
        drain_gate = _make_drain("g2", participants_post, "head2", at_gate=True)
    if mode == "pre":
        drain_pre = _make_drain("all", participants, "head")
    elif mode == "post":
        drain = _make_drain("all", participants, "head")
    else:
        drain_pre = _make_drain("g1", participants, "head")
        drain = _make_drain(
            "remaining" if pre_units else "g2", participants_post, "head2"
        )

    @flyc.jit
    def combine_wait(gen, args):
        # Thread 0 of a combine CTA, before the chunk's CTA barrier. Without
        # rows no GEMM2 unit runs and nothing is added (the loads are all OOB).
        if args.tokens > fx.Int32(0):
            done = _ws(args, "done")
            gen32 = fx.Int32(gen)
            dv = fx.Int32(comm2.load_i32_global_system_relaxed(done))
            while dv != gen32:
                fx.rocdl.s_sleep(_SLEEP)
                dv = fx.Int32(comm2.load_i32_global_system_relaxed(done))

    def combine_loads(token, col, args):
        """N SC1 loads of 8 BF16 of sh_out[j][token][col:col+8], j ascending;
        rows at or past the call's tokens read zero (descriptor bound)."""
        out = []
        for j in range(n):
            rsrc = buffer_ops.create_buffer_resource_from_addr(
                _ws(args, "out") + fx.Int64(j * int(L["out_plane"])),
                num_records_bytes=args.tokens * fx.Int32(hidden * 2),
            )
            out.append(
                buffer_ops.buffer_load(
                    rsrc,
                    (token * fx.Int32(hidden) + col) // fx.Int32(2),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=_SC1,
                )
            )
        return out

    return SimpleNamespace(
        lds_bytes=lds_bytes,
        drain_pre=drain_pre,
        drain=drain,
        drain_gate=drain_gate,
        combine_wait=combine_wait,
        combine_loads=combine_loads,
        n=n,
        mode=mode,
        participants=participants,
        nb1=nb1,
        np2=np2,
        bm=BM,
        w_dtype=w_dtype,
        g2_bn=g2_bn,
        ext_act=bool(ext_act),
        clamp=bool(clamp),
    )
