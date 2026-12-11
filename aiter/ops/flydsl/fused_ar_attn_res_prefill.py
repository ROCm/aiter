# SPDX-License-Identifier: MIT
"""Fused prefill all-reduce + AttnRes, built from the two FlyDSL ports (ar_2stage.py,
../flydsl_attnres/attn_res_flydsl.py), one launch geometry NWG workgroups x NWAVES waves for both phases.
Exact: bf16 on the wire, fp32 accumulation in rank order, as aiter cross_device_reduce_2stage.

  phase 1   main's 2-stage reduce-scatter: this rank's 1/WORLD of the rows, summed in rank order, bf16, into its tmp
  sync      start/end per-workgroup flags as in main, then a grid barrier on this rank (every block of every rank
            has finished phase 1)
  phase 2   AttnRes per row, grid-stride: S of the row comes straight from the tmp of the rank that owns it
            (M % WORLD == 0, so a row is whole on one rank); ps = prefix + S, online softmax over the nvb blocks with
            a two-row bank prefetch, output RMSNorm. S is never written to HBM.

Tuning knobs (exact TP4 search, op_tests/tune_exact_attn_res; every knob default off, knob off = the build above):
  pf         bank prefetch depth of the online loop (0 = auto: 2 if APT <= 4 else 1). Same bits.
  rs_direct  phase 1 without the LDS stage: every thread loads its pack from all WORLD inputs and sums them itself in
             rank order 0..WORLD-1 (the order of the LDS version), so no barrier per step. Same bits.
  rs_unroll  phase-1 packs per thread per loop trip with rs_direct (loads of all of them in flight). Same bits.
  ps_round   round ps = prefix + S to bf16 before scoring and mixing, as sglang attn_res_hip and the reference do
             (the stored prefix_out bits are what downstream reads). Changes the out bits (closer to the reference).
             On by default in FusedARAttnRes.fused(); off only when knobs sets ps_round=0.
  two_pass   production's read (attn_res_hip _agg_kernel): all nvb + 1 scores in one block reduction (one barrier
             instead of nvb + 1), global max before exp, then the mix from the raw bank rows held in registers.
             fp32 reassociation of the softmax; tolerance gate.
  pre_bank   issue the first row's prefix and bank loads before the end-sync / grid-barrier waits (they do not
             depend on the all-reduce), so their latency hides behind the peer waits. Same bits.
  row_map    order in which a rank walks the rows (each row computed the same way, same bits). 0: row = bid +
             turn * NWG, so at any time every rank reads S from the same owner rank (MR = M / WORLD consecutive rows
             per owner) and one GPU's links carry all the S traffic. 1: rank r starts at its own rows (rotate by
             r * MR). 2: interleave owners, logical row l -> owner (l + r) % WORLD, row l // WORLD of it, so the rows
             in flight read from every peer at once. 3: as 2 with the owner also rotated by the turn, so no
             workgroup is pinned to one owner (needs NWG % WORLD == 0).
  pipe       per-row ready flags instead of the end sync + grid barrier: a workgroup reduces whole owned rows
             (rank order, same bits), pushes a per-row flag to every peer, and reads row q of every owner once that
             owner's flag for q is up, LAG = pipe - 1 turns behind its own production, so the read of early rows
             overlaps the reduce-scatter of later ones. Same bits.
  split      role split, per-row ready flags, no grid barrier: NWG * split / 4 producer workgroups stream the
             reduce-scatter of whole owned rows in increasing row order (split_g rows per batch, flag per row pushed
             to every rank), the other workgroups read the rows in row_map=2 order as their flags come up, so the
             link-bound reduce-scatter and the HBM-bound read run at the same time on different CUs. Same bits.
             Epoch of the flags: the call index of this geometry's counter slot (one atomic per workgroup).
  rs_wgs     only the first rs_wgs workgroups run the (LDS) reduce-scatter, the rest go straight to the end sync, so
             the read phase can use a wider grid than the link-bound reduce-scatter wants. Same bits.
  pf_s       S of the next row is loaded at the top of the current row (one row of lookahead, carried across the
             row loop), so the remote S latency of a row hides behind the previous row's bank work. Same bits.
             pf_s=2: the next row's S is issued right after the current row's last bank-row load (and the row's
             output-norm weights just before it), not at the top: a wave retires loads in order, so with pf_s=1
             every bank-row wait of the row also waited for the remote S of the next one.
  sync1      replace the per-workgroup end sync (WORLD remote flag stores + a spin) and the grid barrier (one atomic
             per workgroup on one word, then a spin) by one arrival atomic per workgroup on its own rank's done
             counter after the reduce-scatter and a poll of every owner's counter (one remote load per owner) before
             the read; the epoch is the arrival index // NWG. Same bits.
  ag         phase-2 gather copiers (needs ps_round): after the grid barrier the first ag workgroups only stream
             the rows, in row_map order: S of the row from its owner's tmp (remote for 3/4 of the rows) plus the
             local prefix, ps = bf16(prefix + S) stored into prefix_out, then a per-row local flag; the other
             workgroups run the AttnRes read of row l once its flag is up, with ps loaded back locally instead of
             prefix + remote S, and do not store prefix_out. A wave retires its loads in order (vmcnt), so in the
             plain loop a row's local bank loads wait behind the remote S load; here no reader ever waits on xGMI
             and the copiers keep the links busy while the readers do the HBM work. Same bits (ps is the same
             bf16(prefix + S) expression, the read is unchanged).
  ag_sync    0: copier stores prefix_out, agent-scope release flag store / acquire spin (L2 writeback and
             invalidate, the formal model). 1: the copier also stores ps write-through (sc0 sc1) into this rank's
             registered input buffer (free once the grid barrier is passed: every peer finished its reduce-scatter
             reads of it) and the readers load it back with sc0 sc1 (L2 bypass); flag store after vmcnt(0) and a
             workgroup release fence, monotonic spin + workgroup acquire fence, no L2 writeback / invalidate.
  ag_rows    rows per copier step (1, 2): loads of all of them in flight before the stores.
  cpin       in-kernel copy-in (needs rs_wgs < nwg): the host does not copy the input into the registered buffer;
             the workgroups that do not run the reduce-scatter copy, part by part, exactly the packs the peers'
             reduce-scatter workgroup b reads from this rank (rows of the other owners) and push a per-(b, part)
             ready flag to every peer; reduce-scatter workgroup b waits for the peers' flags of a part before its
             first step in it, and reads this rank's own rows straight from the input. The copy (HBM, ~15x faster
             than the links) then hides behind the link-bound reduce-scatter instead of preceding the kernel.
             cpin = parts per workgroup b (4, 8, 16). Same bits.
  stag       phase-2 start stagger (diagnostic of the burst/congestion model, plain row loop): workgroup bid waits
             ((bid // WORLD) % 4) * stag microseconds (s_memrealtime, 100 MHz) after the grid barrier before its
             first row, so the four groups of every owner issue their remote S rows out of step instead of all at
             once (link efficiency falls with outstanding bytes: 52.6 GB/s at ~0.25 MB, 43.7 at ~4 MB in flight,
             runs/1130_013716_exact_xgmi_bw0). Same bits. stag_g: number of start groups (default 4; 2, 8, 16).
  ps_last    online loop over the bank rows first and ps last (online path): the row starts with its local bank
             loads, the remote S (and the prefix) is issued right after the last bank-row load and scored / mixed in
             after the bank rows. Loads retire in order, so in the default order every bank-row wait first waits
             for the row's remote S, and all workgroups request S at the same moment of their row; here S is
             outstanding only for the tail of the row and its latency hides behind the bank iterations. fp32
             reassociation of the softmax (ps enters the running max / sum last); prefix_out bits unchanged;
             tolerance gate.
  bpre       bank partials during the reduce-scatter (needs rs_wgs < nwg; online loop): the workgroups that do not
             run the link-bound reduce-scatter (bid >= rs_wgs) walk rows bid - rs_wgs + j * (nwg - rs_wgs) and run
             the online softmax over the row's nvb bank rows (local HBM only), storing the unnormalized fp32 mix o,
             the running sum and the running max per row into a local fp32 workspace; phase 2 then loads them and
             folds in only ps = prefix + S (one score, one combine, the output norm: 2 block sums per row instead of
             nvb + 2, and 4 B per element of local reads instead of 2 * nvb). Numerics of ps_last (bank rows first,
             ps last, fp32 kept between the phases); tolerance gate. The grid barrier orders the workspace.
             bpre=2: the helper scores all nvb bank rows in one block reduction (one barrier per row instead of nvb),
             global max, then the mix from the raw rows held in registers (two_pass's order for the bank rows).
  p2_wgs     only the first p2_wgs workgroups walk the phase-2 rows (grid stride p2_wgs, plain row loop), the others
             leave after the grid barrier: with the read-phase work cut by bpre, fewer concurrent rows keep fewer remote
             S bytes in flight (link efficiency falls with outstanding bytes). Same bits.
  cpown      the host copies only the other owners' rows into the registered input buffer (the peers never read this
             rank's own rows from it) and the reduce-scatter reads this rank's own rows straight from the input:
             a quarter less copy-in at TP4. Same bits.
  rs_off     the reduce-scatter workgroups are bids rs_off .. rs_off + rs_wgs - 1 instead of the first rs_wgs (needs
             rs_wgs < nwg, LDS reduce-scatter, no cpin): which CUs the latency-bound reduce-scatter shares with bpre
             helpers (the dispatcher fills one workgroup per CU first, then the second ones). Same bits.
  cpq        in-kernel copy-in in cpq coarse chunks (4, 8, 16; needs rs_wgs < nwg, LDS reduce-scatter): no host copy;
             the workgroups that do not run the reduce-scatter copy, at kernel start, chunk by chunk, the other owners'
             rows of the input into the registered buffer (chunk q = the part range the reduce-scatter covers in its
             iterations q * IPQ ..), count their arrival on a local per-chunk counter, and the last one pushes one
             chunk-ready flag to every peer; a reduce-scatter workgroup waits for the peers' flags of chunk q at its
             first iteration in it and reads this rank's own rows from the input (as cpown). Epoch: a per-slot call
             counter read at kernel start, advanced by workgroup 0 after the grid barrier. Same bits.
  cpq_l      cpq with light sync (needs the uncached data heap, data_mem=1): the copier's stores are complete in memory
             after vmcnt(0) (uncached), so no system release fence (an L2 writeback per chunk and copier) and the
             reduce-scatter's flag spin is monotonic (no L2 invalidate per chunk and workgroup).
  nostart    no start sync (needs cpq): a reduce-scatter workgroup's first wait for every peer's chunk-0 flag already
             implies that the peer's kernel of this call runs, so its previous call (the reads of this rank's tmp and
             input) is over and its input chunk is in place; nothing else in the kernel touches peer memory before the
             end sync. Same bits.
  ws_uc      bpre workspace in uncached device memory (host side only; the kernel is unchanged): the helpers' fp32
             partials go to HBM without dirtying L2, which lsync needs (no cache writeback/invalidate at the barrier).
  lsync      light end sync + grid barrier on the uncached heaps (needs data_mem=1, and ws_uc with bpre): no system
             release before the flag stores and the barrier atomic, no acquire after the spins (stores to uncached
             memory are complete after the s_waitcnt vmcnt(0) every wave passes first; loads of uncached memory are
             not served from L2). lsync=2 also lets the bpre helpers skip the end sync (only the reduce-scatter
             workgroups exchange end flags with the peers; the grid barrier still orders every reader after them).
             lsync=3 / 4: as 1 / 2 but for a cached (default) bpre workspace: the helper workgroups write back their L2
             (agent release) before their grid-barrier arrival, and still no acquire anywhere: every L2 is invalidated
             at kernel start and no workgroup reads the workspace before the barrier, so a reader's L2 holds no stale
             workspace line; the reduce-scatter workgroups' stores go to the uncached tmp. Same bits (stress-checked).
             lsync=5: negative control only (unsafe, never a result): lsync=4 without the helpers' L2 writeback, to
             show that the stress check (bank changes every call) catches a stale workspace.
  own        per-owner readiness instead of the end sync + grid barrier (needs the uncached data heap, data_mem=1, and
             row_map=2 with nwg and p2_wgs multiples of WORLD, so each workgroup reads one owner's rows): a
             reduce-scatter workgroup pushes a done flag to every rank, a bpre helper sets a local done flag (agent
             release first unless ws_uc), and a workgroup starts its rows once its owner's reduce-scatter flags and all
             helper flags are up: the local owner's readers start right after this rank's reduce-scatter, a remote
             owner's do not wait for the slowest rank. Light sync as lsync (no acquire). Epoch: a per-slot arrival
             counter at kernel start (also the epoch of own's cpq chunk flags, in their own slots). Same bits.
             own=2: counters instead of flag arrays, so a waiting workgroup polls one word with one lane (as the grid
             barrier) instead of rs_wgs (+ helpers) words: the reduce-scatter workgroups add 1 to their owner's
             counter on every rank (remote atomics), the helpers to a local counter, gs copiers to a per-chunk
             counter; targets epoch * count (the host gives own=2 its own slot per (nwg, rs_wgs)).
             own=3 / 4: own=1 / 2 with the epoch read at kernel start (no arrival atomic of every workgroup on one word
             at launch) and advanced by the first reader whose waits cover all of this rank's workgroups (needs bpre).
  gs         gather stream (needs own and bpre): after the reduce-scatter, the rs_wgs reduce-scatter workgroups (the
             layout that holds a link at its 57.3 GB/s pull ceiling: one 16 B load per thread in flight, a quarter of the
             threads per source rank) copy every remote owner's S from its tmp into this rank's registered input buffer
             (free once every peer's reduce-scatter is done), publishing a per-workgroup progress word every gs
             iterations; the helper workgroups then run the read phase from local memory only (remote rows from the
             gathered copy once the copiers' progress covers the row, local rows from this rank's tmp). The plain read
             loop keeps ~50 remote rows in flight per link (~55 GB/s); this keeps the link at the reduce-scatter's
             outstanding level. Same bits.
  gsd        gs with dynamic copier work (needs own=2/4): items (chunk c of gs iterations, reduce-scatter slot s) in
             chunk-major order, grabbed by the copiers from a per-slot counter (next item prefetched while the current
             one streams), so copiers that the links serve faster take more items and the copy phase ends together
             (static gs: 26 us end spread among the 48 copiers); per-chunk arrival counters as own=2, readers check
             the first and last chunk of the row. Same bits.
  rsd        dynamic reduce-scatter items (needs own=2/4 and cpq): items (iterations c*rsd .. c*rsd + rsd - 1 of
             reduce-scatter slot s), chunk-major, grabbed from a per-slot counter by the rs_wgs workgroups (next item
             prefetched while the current one runs), so the workgroups the links serve faster take more and the
             reduce-scatter ends together (static: ~20 us end spread among the 48 workgroups); a workgroup waits for
             a cpq chunk's flags the first time one of its iterations falls in it (chunks complete in order). Each
             pack is summed exactly as before (same bits).
  ovl        overlap of the copy start with the reduce-scatter tail (needs gs, gsd and rsd on own=2/4; value L = 1, 2,
             4, 8): a reduce-scatter workgroup takes its rsd items in ascending order, so when it starts its first item in
             the last L reduce-scatter chunks (or leaves the loop) every earlier item of it is complete; it then waits
             for its stores (vmcnt(0), uncached tmp) and adds 1 to its rank's threshold counter on every rank (one
             remote atomic per workgroup and call, M-independent like own=2's arrival counters). A gs copier's item
             below the last L chunks waits for the threshold counters of the remote owners it reads, an item in the last
             L chunks for their whole reduce-scatter (as without ovl): the copy starts while the last chunks are still
             being reduced. The threshold also covers the write-after-read on this rank's input buffer (the owner's
             reads of those ranges are over). Same bits.
  pm         production form of own=2/4's dynamic-work counters (needs own=2/4, gs or rsd, bpre): the gsd / rsd grab
             counters and the gs per-chunk counters get two banks per slot, picked by the parity of the call epoch; one
             helper workgroup of call e zeroes bank (e + 1) % 2 at its start (its last user, call e - 1, is over on
             this rank; all these counters are local), so every call counts from zero and the host no longer keys the
             slot by M (without pm: a slot per M, unbounded for a prefill's varying M). Same bits.
  gpf        gs readers issue a row's prefix and bank-partial (workspace) loads before waiting for the copied chunk of
             its S, so only the local S load is left once the chunk lands (needs gs; the workspace is complete once the
             helper counter is up, before the read loop). Shortens the readers' tail. Same bits.
  ts         diagnostic only (never a timing result): workgroup tid 0 stores s_memrealtime (100 MHz) at kernel start (0),
             after the start sync (1), after the reduce-scatter / bpre work (2), at the phase-2 start (3), at its end
             (4) and, for cpq copiers, after the copy (5), into the flag heap (TS_OFF); outputs unchanged.
  diag       diagnostics only (never tuned, never pass the gate): see build().
  gbar       grid-barrier counter slot (host-assigned per NWG, so interleaved geometries never share a counter).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, ReductionOp, T
from flydsl.extension.coop.warp.rocdl import warp_reduce

from aiter.ops.flydsl.ar_2stage import (
    AGF_OFF,
    AGF_ROWS,
    AGF_SLOTS,
    ATH_OFF,
    CHC_OFF,
    CHE_OFF,
    CHF_OFF,
    CHQ_MAX,
    CNT_OFF,
    CPF_OFF,
    CPF_Q,
    CPF_WGS,
    DONE_OFF,
    END_OFF,
    GBAR_OFF,
    GCNT_OFF,
    GCNT_Q,
    GP_OFF,
    GRAB_OFF,
    HCNT_OFF,
    HF_OFF,
    OCHC_OFF,
    OCHF_OFF,
    OCNT_OFF,
    OWN_H,
    OWN_RS,
    OWN_SLOTS,
    OWNF_OFF,
    P2D_OFF,
    PGCNT_OFF,
    PGRAB_OFF,
    PRGRAB_OFF,
    RGRAB_OFF,
    ROWF_OFF,
    ROWF_ROWS,
    ROWF_SLOTS,
    SCNT_OFF,
    START_OFF,
    TS_EV,
    TS_OFF,
    WAVE,
    WORLD,
    FlyAR2Stage,
    _ld16,
    _st16,
)
from aiter.ops.flydsl.kernels import communication_ops_utils as C
from aiter.ops.flydsl.kernels.comm.transport import (
    _CM_SC0,
    _CM_SC1,
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64, current_stream_arg

ATOM, ATOM_I32 = 8, 4
KNOBS = (
    "pf",
    "rs_direct",
    "rs_unroll",
    "ps_round",
    "two_pass",
    "pre_bank",
    "row_map",
    "pipe",
    "split",
    "split_g",
    "rs_wgs",
    "pf_s",
    "sync1",
    "ag",
    "ag_sync",
    "ag_rows",
    "cpin",
    "stag",
    "ps_last",
    "stag_g",
    "bpre",
    "p2_wgs",
    "cpown",
    "rs_off",
    "cpq",
    "cpq_l",
    "nostart",
    "ws_uc",
    "lsync",
    "own",
    "gs",
    "ts",
    "gsd",
    "rsd",
    "ovl",
    "pm",
    "gpf",
    "p2d",
)
_WT = _CM_SC0 | _CM_SC1  # write-through store / L2-bypass load


def _dpp_sum(v):
    return warp_reduce(v, ReductionOp.ADD, width=WAVE)


def knob_tag(kn):
    return "".join(f"_{k}{int(kn[k])}" for k in KNOBS + ("diag",) if int(kn.get(k, 0)))


def build(
    M, H, nvb, nwg, nwaves, rank, eps, out_eps, world=WORLD, knobs=None, gbar=0, salt=0
):
    M = int(M)
    H = int(H)
    nvb = int(nvb)
    NWG = int(nwg)
    NWAVES = int(nwaves)
    RANK = int(rank)
    WORLD_ = int(world)
    kn = {k: int(v) for k, v in (knobs or {}).items() if int(v)}
    unknown = set(kn) - set(KNOBS) - {"diag"}
    assert not unknown, f"unknown knobs {unknown}"
    RS_DIRECT = bool(kn.get("rs_direct", 0))
    RS_UNROLL = int(kn.get("rs_unroll", 0)) or 1
    assert RS_UNROLL == 1 or RS_DIRECT, "rs_unroll needs rs_direct"
    PS_ROUND = bool(kn.get("ps_round", 0))
    TWO_PASS = bool(kn.get("two_pass", 0))
    PRE_BANK = bool(kn.get("pre_bank", 0))
    ROW_MAP = int(kn.get("row_map", 0))
    assert ROW_MAP in (0, 1, 2, 3)
    assert ROW_MAP != 3 or NWG % int(world) == 0, "row_map=3 needs NWG % WORLD == 0"
    PIPE = int(kn.get("pipe", 0))
    LAG = max(PIPE - 1, 0)
    SPLIT = int(kn.get("split", 0))
    SPLIT_G = int(kn.get("split_g", 0)) or 1
    assert SPLIT in (0, 1, 2, 3) and SPLIT_G in (1, 2, 4)
    assert SPLIT_G == 1 or SPLIT, "split_g needs split"
    NRS = NWG * SPLIT // 4
    NRD = NWG - NRS
    if SPLIT:
        assert not (
            PIPE or PRE_BANK or ROW_MAP or RS_DIRECT
        ), "split has its own row walk and reduce-scatter"
        assert NRS >= 1 and NRD >= 1
        assert (
            gbar < ROWF_SLOTS // 2 and M // int(world) <= ROWF_ROWS
        ), "split: row-flag slots"
    ROWWISE = bool(PIPE or SPLIT)
    RSW = int(kn.get("rs_wgs", 0)) or NWG
    assert 1 <= RSW <= NWG and (
        RSW == NWG or not (RS_DIRECT or ROWWISE)
    ), "rs_wgs: LDS reduce-scatter only"
    PF_S = int(kn.get("pf_s", 0))
    assert PF_S in (0, 1, 2)
    SYNC1 = bool(kn.get("sync1", 0))
    assert not (SYNC1 and (ROWWISE or PRE_BANK)), "sync1: grid-barrier modes only"
    assert not (PF_S and (ROWWISE or PRE_BANK)), "pf_s: plain row loop only"
    AG = int(kn.get("ag", 0))
    AG_SYNC = int(kn.get("ag_sync", 0))
    AG_ROWS = int(kn.get("ag_rows", 0)) or 1
    assert AG_SYNC in (0, 1) and AG_ROWS in (1, 2)
    assert AG or not (AG_SYNC or AG_ROWS > 1), "ag_sync / ag_rows need ag"
    if AG:
        assert (
            PS_ROUND
        ), "ag: the copier stores bf16(prefix + S), which is the scored ps only with ps_round"
        assert not (
            ROWWISE or PF_S or PRE_BANK or SYNC1
        ), "ag: grid-barrier row loop only"
        assert 1 <= AG < NWG and M <= AGF_ROWS and int(gbar) < AGF_SLOTS
    PS_LAST = bool(kn.get("ps_last", 0))
    assert not (
        PS_LAST and (TWO_PASS or PRE_BANK or PF_S or int(kn.get("ag", 0)))
    ), "ps_last: online loop, no lookahead"
    STAG = int(kn.get("stag", 0))
    STAG_G = int(kn.get("stag_g", 0)) or 4
    assert STAG_G in (2, 4, 8, 16) and (STAG or STAG_G == 4), "stag_g needs stag"
    assert not (
        STAG and (ROWWISE or PF_S or PRE_BANK or int(kn.get("ag", 0)))
    ), "stag: plain row loop only"
    CPIN = int(kn.get("cpin", 0))
    if CPIN:
        assert CPIN in (4, 8, 16) and CPIN <= CPF_Q
        assert (
            RSW < NWG
            and RSW <= CPF_WGS
            and not (RS_DIRECT or ROWWISE or int((knobs or {}).get("diag", 0)) == 2)
        ), "cpin: LDS reduce-scatter with idle WGs"
    BPRE = int(kn.get("bpre", 0))
    if BPRE:
        assert (
            BPRE in (1, 2) and RSW < NWG
        ), "bpre: needs idle workgroups during the reduce-scatter (rs_wgs < nwg)"
        assert not (
            ROWWISE
            or PF_S
            or PRE_BANK
            or SYNC1
            or CPIN
            or TWO_PASS
            or PS_LAST
            or RS_DIRECT
        ), "bpre: grid-barrier online row loop only"
        assert not AG or AG_SYNC == 1, "bpre + ag: ag_sync=1 only"
    RS_OFF = int(kn.get("rs_off", 0))
    assert RS_OFF == 0 or (
        RSW < NWG and RS_OFF + RSW <= NWG and not (CPIN or RS_DIRECT or ROWWISE)
    ), "rs_off"
    CPQ = int(kn.get("cpq", 0))
    assert CPQ in (0, 1, 2, 4, 8, 16) and CPQ <= CHQ_MAX
    CPQ_L = bool(kn.get("cpq_l", 0))
    NOSTART = bool(kn.get("nostart", 0))
    assert not NOSTART or CPQ, "nostart needs cpq"
    # sync1's arrival epoch and cpq's per-slot call epoch disagree: TP8 gate fail (prefix_out exact 0.9949) and the next
    # configs of the same slot hung (runs/1130_071906_exact8_ab7_read_M4096_v8)
    assert not (SYNC1 and CPQ), "sync1 with cpq: the two epochs of the slot disagree"
    assert not CPQ_L or CPQ, "cpq_l needs cpq"
    assert not CPQ or (
        RSW < NWG and not (CPIN or RS_DIRECT or ROWWISE)
    ), "cpq: LDS reduce-scatter with idle WGs"
    LSYNC = int(kn.get("lsync", 0))
    WS_UC = bool(kn.get("ws_uc", 0))
    assert LSYNC in (0, 1, 2, 3, 4, 5)
    assert not LSYNC or not (
        ROWWISE or SYNC1 or PRE_BANK or CPIN
    ), "lsync: grid-barrier modes only"
    assert not (
        LSYNC and AG and AG_SYNC != 1
    ), "lsync + ag: ag_sync=1 (uncached gathered copy, monotonic flags)"
    assert not (
        LSYNC in (1, 2) and BPRE and not WS_UC
    ), "lsync 1/2 with bpre need ws_uc (uncached workspace)"
    assert not (
        LSYNC in (3, 4, 5) and WS_UC
    ), "lsync 3/4: cached workspace (use lsync 1/2 with ws_uc)"
    assert not WS_UC or BPRE, "ws_uc needs bpre"
    P2W = int(kn.get("p2_wgs", 0)) or NWG
    assert 1 <= P2W <= NWG
    assert P2W == NWG or not (
        ROWWISE or PF_S or PRE_BANK or AG
    ), "p2_wgs: plain row loop only"
    OWN = int(kn.get("own", 0))
    if OWN:
        assert OWN in (1, 2, 3, 4)
        assert (
            ROW_MAP == 2 and NWG % int(world) == 0 and P2W % int(world) == 0
        ), "own: row_map=2 with NWG, p2_wgs multiples of WORLD pins every workgroup to one owner"
        assert not (
            ROWWISE
            or PF_S
            or PRE_BANK
            or SYNC1
            or CPIN
            or AG
            or LSYNC
            or RS_DIRECT
            or STAG
        ), "own: plain row loop, replaces the end sync + grid barrier (lsync's light sync is implied)"
        assert RSW <= OWN_RS and RSW <= NWAVES * WAVE and NWG - RSW <= OWN_H
    GSD = bool(kn.get("gsd", 0))
    RSD = int(kn.get("rsd", 0))
    assert not RSD or (
        RSD in (1, 2, 3, 4, 6, 8)
        and int(kn.get("own", 0)) in (2, 4)
        and CPQ
        and RSW < NWG
    ), "rsd: own=2/4 counters, cpq copy, LDS reduce-scatter with idle workgroups"
    TS = bool(kn.get("ts", 0))
    OVL = int(kn.get("ovl", 0))
    PM = bool(kn.get("pm", 0))
    GPF = bool(kn.get("gpf", 0))
    P2D = bool(kn.get("p2d", 0))
    assert not P2D or not (
        ROWWISE
        or PF_S
        or PRE_BANK
        or int(kn.get("ag", 0))
        or int(kn.get("own", 0))
        or int(kn.get("p2_wgs", 0))
        or int(kn.get("split", 0))
    ), "p2d: plain grid-barrier row loop only"
    assert not GPF or (
        int(kn.get("gs", 0)) and BPRE and PS_ROUND and not (PS_LAST or AG or TWO_PASS)
    ), "gpf: gs readers on the bpre + ps_round path"
    assert not PM or (
        int(kn.get("own", 0)) in (2, 4)
        and (int(kn.get("gs", 0)) or RSD)
        and BPRE
        and RSW < NWG
    ), "pm: banked dynamic-work counters of own=2/4 (gs or rsd), zeroed by a bpre helper"
    assert not OVL or (
        OVL in (1, 2, 4, 8)
        and GSD
        and RSD
        and int(kn.get("gs", 0))
        and int(kn.get("own", 0)) in (2, 4)
    ), "ovl: threshold counters for the gsd copiers (gs + gsd + rsd on own=2/4)"
    assert TS_OFF % 2 == 0
    assert not GSD or (
        int(kn.get("gs", 0)) and OWN in (2, 4)
    ), "gsd: gs with own=2/4 (per-chunk counters)"
    # own=2/4 index their counters by a slot of their own (up to OWN_SLOTS); every other mode's slots are < 64
    assert int(gbar) < (OWN_SLOTS if OWN in (2, 4) else 64), "slot"
    OWN_ADV = OWN in (3, 4)
    if OWN_ADV:
        OWN -= 2
        assert (
            BPRE or RSW == NWG
        ), "own 3/4: the epoch advancer's waits must cover every workgroup (helpers = all others)"
    GS = int(kn.get("gs", 0))
    if GS:
        assert (
            GS in (1, 2, 4, 8, 16, 32)
            and OWN
            and BPRE
            and RSW < NWG
            and P2W == NWG
            and not TWO_PASS
        ), "gs: own + bpre, the reduce-scatter workgroups stream S, the helpers read"
    TURNS2 = (M + P2W - 1) // P2W
    CPOWN = bool(kn.get("cpown", 0))
    assert not (
        CPOWN and (RS_DIRECT or ROWWISE or CPIN)
    ), "cpown: LDS reduce-scatter only"
    if PIPE:
        assert not (
            PRE_BANK or ROW_MAP or RS_DIRECT
        ), "pipe has its own row walk and reduce-scatter"
        assert (
            gbar < ROWF_SLOTS and M // int(world) <= ROWF_ROWS
        ), "pipe: row-flag slots"
    # diagnostics only (never tuned, never pass the gate): 5 = syncs only (no reduce-scatter loop, no bpre helper
    # work, no read; the cpq copy still runs), 1 = stop after the grid barrier (no read),
    # 2 = no reduce-scatter loop (syncs + read of whatever tmp holds), 3 = S read from this rank's own tmp
    # 6 = diag 5 without the end sync and the grid barrier (start sync only), 7 = launch only (no syncs, no work)
    DIAG = int((knobs or {}).get("diag", 0))
    GB = int(gbar)
    assert 0 <= GB < 256
    THREADS = NWAVES * WAVE
    TNUM = THREADS // WORLD_
    A_TOTAL = H // ATOM
    NPACKS = M * A_TOTAL
    assert M % WORLD_ == 0
    assert THREADS % WORLD_ == 0
    assert NWG <= 1024, "per-block flag slots"
    PART = NPACKS // WORLD_
    MR = M // WORLD_  # rows owned per rank
    START = RANK * PART
    STRIDE = NWG * TNUM
    ITER = (PART + STRIDE - 1) // STRIDE
    APT = (A_TOTAL + THREADS - 1) // THREADS
    TAIL = A_TOTAL % THREADS != 0
    ROW_I32 = H // 2
    TURNS = (M + NWG - 1) // NWG
    INV_H = 1.0 / H
    PF = int(kn.get("pf", 0)) or (2 if APT <= 4 else 1)
    NSLOT = 2
    # block_sum values per call: 2 in the online loop, 2 * (nvb + 1) for the two-pass scores
    NVAL = 2 * (nvb + 1) if TWO_PASS else (2 * nvb if BPRE == 2 else 2)
    # block sums per row; an odd count would hand the next row the slot the last one is still being read from
    NSUM = 2 if (TWO_PASS or BPRE) else nvb + 2
    NH = NWG - RSW  # bpre helper workgroups
    HT = (M + NH - 1) // NH if NH else 0  # bpre rows per helper (grid stride)
    WS_ST = (
        M * A_TOTAL * ATOM
    )  # bpre workspace: [M, H] fp32 mix, then [M, 2] fp32 (max, sum)
    ODD = NSUM % 2 == 1
    EPS = float(eps)
    OUT_EPS = float(out_eps)
    name = f"fused_ar_attnres_m{M}_v{nvb}_g{NWG}_w{NWAVES}_r{RANK}"
    if WORLD_ != 8:
        name += f"_W{WORLD_}"
    name += knob_tag(kn)
    if GB:
        name += f"_gb{GB}"
    if salt:
        name += f"_salt{int(salt)}"

    @fx.struct
    class Shared:
        stage: fx.Array[fx.Int32, THREADS * 4, 16]
        part: fx.Array[fx.Float32, NVAL * NSLOT * NWAVES, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def fused_kernel(
        in_tab: fx.Tensor,
        tmp_tab: fx.Tensor,
        flag_tab: fx.Tensor,
        prefix_ptr: fx.Tensor,
        bank_ptr: fx.Tensor,
        cw_ptr: fx.Tensor,
        ow_ptr: fx.Tensor,
        out_ptr: fx.Tensor,
        pout_ptr: fx.Tensor,
        bank_stride_t: Int32,
        bank_stride_b: Int32,
        x_ptr: fx.Tensor,
        ws_ptr: fx.Tensor,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        warp_id = tid // fx.Int32(TNUM)
        lane = tid % fx.Int32(TNUM)
        wave = tid // fx.Int32(WAVE)
        shs = fx.SharedAllocator().allocate(Shared).peek()
        sh = shs.stage.ptr
        part = shs.part.ptr

        it_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(in_tab)), T.i64, 8)
        tt_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(tmp_tab)), T.i64, 8)
        ft_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(flag_tab)), T.i64, 8)
        my_flags = _buffer_load(ft_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        my_tmp = _buffer_load(tt_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        peer_sel = (tid < fx.Int32(WORLD_)).select(tid, fx.Int32(0))
        peer_flags = _buffer_load(ft_tab, peer_sel, 1, fx.Int64)[0]
        if const_expr(RS_DIRECT):
            srcs = [
                _buffer_load(it_tab, fx.Int32(r), 1, fx.Int64)[0]
                for r in range_constexpr(WORLD_)
            ]
        else:
            src_in = _buffer_load(it_tab, warp_id, 1, fx.Int64)[0]
        if const_expr(CPOWN or CPQ):
            # this rank's own rows come straight from the input (the host copied only the other owners' rows)
            src_in = (warp_id == fx.Int32(RANK)).select(buf_base_i64(x_ptr), src_in)
        if const_expr(CPIN):
            x_base = buf_base_i64(x_ptr)
            # this rank's own rows come straight from the input (nobody copies them)
            src_in = (warp_id == fx.Int32(RANK)).select(x_base, src_in)

        def faddr(word):
            return my_flags + (word * fx.Int32(4)).to(fx.Int64)

        def tstamp(ev):
            if const_expr(TS):  # noqa: SIM102
                if tid == fx.Int32(0):
                    C.store_i64_global(
                        faddr(fx.Int32(TS_OFF + 2 * ev) + bid * fx.Int32(2 * TS_EV)),
                        C.memrealtime(),
                    )

        tstamp(0)
        cnt_addr = faddr(fx.Int32(CNT_OFF) + bid)
        flag = C.load_i32_global_system(cnt_addr) + fx.Int32(1)
        CHF_B = OCHF_OFF if OWN else CHF_OFF
        CHC_B = OCHC_OFF if OWN else CHC_OFF
        if const_expr(OWN and OWN_ADV):
            # call index of this slot: read at kernel start, advanced in this call by the one workgroup whose waits
            # cover every workgroup of this rank (so all of them read it before), as cpq's CHE epoch
            own_ep = C.load_i32_global_system(
                faddr(fx.Int32(SCNT_OFF + GB))
            ) + fx.Int32(1)
        elif const_expr(OWN):
            # call index of this slot (the same in every workgroup and on every rank: one arrival per workgroup per
            # call, and every workgroup of call k arrives before any of call k + 1)
            if tid == fx.Int32(0):
                a0 = fx.Int32(
                    C.atomic_add_agent_one_as(faddr(fx.Int32(SCNT_OFF + GB)), 1)
                )
                fx.ptr_store(a0 // fx.Int32(NWG) + fx.Int32(1), sh + fx.Int64(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            own_ep = fx.Int32(sh[fx.Int32(0)])
            rocdl.s_barrier()
        if const_expr(PM):
            pm_b = own_ep % fx.Int32(2)
            pm_nb = fx.Int32(1) - pm_b
            if bid == fx.Int32(0 if RS_OFF > 0 else RSW):
                # a helper: zero the other bank (the next call's) of every banked counter of this slot
                if tid < fx.Int32(2):
                    C.store_i32_global_system_monotonic(
                        faddr(
                            (tid == fx.Int32(0)).select(
                                fx.Int32(PGRAB_OFF + GB * 2),
                                fx.Int32(PRGRAB_OFF + GB * 2),
                            )
                            + pm_nb
                        ),
                        fx.Int32(0),
                    )
                for zi in range_constexpr((GCNT_Q + THREADS - 1) // THREADS):
                    if tid + fx.Int32(zi * THREADS) < fx.Int32(GCNT_Q):
                        C.store_i32_global_system_monotonic(
                            faddr(
                                fx.Int32(PGCNT_OFF + GB * 2 * GCNT_Q)
                                + pm_nb * fx.Int32(GCNT_Q)
                                + tid
                                + fx.Int32(zi * THREADS)
                            ),
                            fx.Int32(0),
                        )

        def w_gcnt(c):
            if const_expr(PM):
                return (
                    fx.Int32(PGCNT_OFF + GB * 2 * GCNT_Q) + pm_b * fx.Int32(GCNT_Q) + c
                )
            return fx.Int32(GCNT_OFF + GB * GCNT_Q) + c

        def ep_target(per_call):
            # monotonic counters: epoch * per_call; banked (pm): per_call (zeroed one call ahead)
            return fx.Int32(per_call) if PM else own_ep * fx.Int32(per_call)

        if const_expr(CPQ):
            # ---- cpq: chunked in-kernel copy-in by the non-reduce-scatter workgroups, before their start sync ----
            if const_expr(OWN):
                cq_ep = own_ep
            else:
                cq_ep = C.load_i32_global_system(
                    faddr(fx.Int32(CHE_OFF + GB))
                ) + fx.Int32(1)
            CQ_STRIDE = RSW * TNUM
            CQ_ITER = (PART + CQ_STRIDE - 1) // CQ_STRIDE
            CQ_IPQ = (CQ_ITER + CPQ - 1) // CPQ
            CQ_CHL = CQ_IPQ * CQ_STRIDE  # packs per chunk per owner
            CQ_NH = NWG - RSW
            CQ_U = 4
            CQ_TRIPS = ((WORLD_ - 1) * CQ_CHL + CQ_NH * THREADS * CQ_U - 1) // (
                CQ_NH * THREADS * CQ_U
            )
            cq_x = buf_base_i64(x_ptr)
            cq_in = _buffer_load(it_tab, fx.Int32(RANK), 1, fx.Int64)[0]
            cq_iscp = (bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW))
            cq_h = (bid < fx.Int32(RS_OFF)).select(bid, bid - fx.Int32(RSW))
            if cq_iscp & (fx.Int32(DIAG) != fx.Int32(7)):
                cq = fx.Int32(0)
                while cq < fx.Int32(CPQ):
                    ctr = fx.Int32(0)
                    while ctr < fx.Int32(CQ_TRIPS):
                        cgi = []
                        cvv = []
                        for u in range_constexpr(CQ_U):
                            item = (
                                (ctr * fx.Int32(CQ_U) + fx.Int32(u)) * fx.Int32(CQ_NH)
                                + cq_h
                            ) * fx.Int32(THREADS) + tid
                            jo = item // fx.Int32(CQ_CHL)
                            po = cq * fx.Int32(CQ_CHL) + (item - jo * fx.Int32(CQ_CHL))
                            okc = (jo < fx.Int32(WORLD_ - 1)) & (po < fx.Int32(PART))
                            owc = (fx.Int32(RANK + 1) + jo) % fx.Int32(WORLD_)
                            gpc = okc.select(owc * fx.Int32(PART) + po, fx.Int32(0))
                            cgi.append((gpc, okc))
                            cvv.append(_ld16(cq_x, gpc))
                        for u in range_constexpr(CQ_U):
                            gpc, okc = cgi[u]
                            if okc:
                                _st16(cq_in, gpc, cvv[u])
                        ctr = ctr + fx.Int32(1)
                    rocdl.s_waitcnt(vmcnt=0)
                    rocdl.s_barrier()
                    if tid == fx.Int32(0):
                        if const_expr(not CPQ_L):
                            C.fence_system_release()
                        old = fx.Int32(
                            C.atomic_add_agent_one_as(
                                faddr(fx.Int32(CHC_B + GB * CHQ_MAX) + cq), 1
                            )
                        )
                        last = old == fx.Int32(CQ_NH - 1)
                        if last:
                            # the last copier of this chunk: reset the counter for the next call, publish the chunk
                            C.store_i32_global_system_monotonic(
                                faddr(fx.Int32(CHC_B + GB * CHQ_MAX) + cq), fx.Int32(0)
                            )
                            if const_expr(not CPQ_L):
                                C.fence_system_acquire()
                        fx.ptr_store(
                            last.select(fx.Int32(1), fx.Int32(0)), sh + fx.Int64(0)
                        )
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    cq_last = fx.Int32(sh[fx.Int32(0)])
                    rocdl.s_barrier()
                    if (
                        (cq_last == fx.Int32(1))
                        & (tid < fx.Int32(WORLD_))
                        & (tid != fx.Int32(RANK))
                    ):
                        cq_fa = peer_flags + (
                            (
                                fx.Int32(CHF_B + GB * CHQ_MAX * WORLD)
                                + cq * fx.Int32(WORLD)
                                + fx.Int32(RANK)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64)
                        if const_expr(CPQ_L):
                            C.store_i32_global_system_monotonic(cq_fa, cq_ep)
                        else:
                            C.store_i32_global_system_release(cq_fa, cq_ep)
                    cq = cq + fx.Int32(1)
                tstamp(5)
        if const_expr((not NOSTART) and DIAG != 7):
            if tid < fx.Int32(WORLD_):
                C.store_i32_global_system_monotonic(
                    peer_flags
                    + (
                        (fx.Int32(START_OFF) + bid * fx.Int32(WORLD_) + fx.Int32(RANK))
                        * fx.Int32(4)
                    ).to(fx.Int64),
                    flag,
                )
                C.spin_until_ge_i32_system(
                    faddr(fx.Int32(START_OFF) + bid * fx.Int32(WORLD_) + tid), flag
                )
            rocdl.s_barrier()
        tstamp(1)

        # ---- phase 1: reduce-scatter (main's stage 1) ----
        ovs = fx.Int32(0)  # ovl: this workgroup's threshold arrival is sent
        if const_expr(DIAG in (2, 5, 6, 7) or ROWWISE):
            pass
        elif const_expr(RS_DIRECT):
            STRIDE_D = NWG * THREADS
            ITER_D = (PART + STRIDE_D - 1) // STRIDE_D
            TRIPS = (ITER_D + RS_UNROLL - 1) // RS_UNROLL
            it = fx.Int32(0)
            while it < fx.Int32(TRIPS):
                idxs = []
                vals = []
                for u in range_constexpr(RS_UNROLL):
                    idx = (
                        fx.Int32(START)
                        + bid * fx.Int32(THREADS)
                        + tid
                        + (it * fx.Int32(RS_UNROLL) + fx.Int32(u)) * fx.Int32(STRIDE_D)
                    )
                    live = idx < fx.Int32(START + PART)
                    sidx = live.select(idx, fx.Int32(START))
                    idxs.append((idx, live))
                    vals.append([_ld16(srcs[r], sidx) for r in range_constexpr(WORLD_)])
                for u in range_constexpr(RS_UNROLL):
                    idx, live = idxs[u]
                    acc = atom_bf16_to_f32(vals[u][0])
                    for r in range_constexpr(1, WORLD_):
                        acc = acc + atom_bf16_to_f32(vals[u][r])
                    if live:
                        _st16(my_tmp, idx - fx.Int32(START), atom_f32_to_bf16(acc))
                it = it + fx.Int32(1)
        elif const_expr(RSW != NWG):
            STRIDE_R = RSW * TNUM
            ITER_R = (PART + STRIDE_R - 1) // STRIDE_R
            IPQ = (ITER_R + CPIN - 1) // CPIN if CPIN else ITER_R
            NQ = (ITER_R + IPQ - 1) // IPQ

            def cpf(b, q, r):
                return (
                    fx.Int32(CPF_OFF) + (b * fx.Int32(CPF_Q) + q) * fx.Int32(WORLD) + r
                )

            CP_NC = NWG - RSW
            CP_NPAIR = RSW * NQ
            CP_ITEMS = (WORLD_ - 1) * IPQ * TNUM
            CP_U = 4
            CP_TRIPS = (CP_ITEMS + THREADS * CP_U - 1) // (THREADS * CP_U)
            if const_expr(CPIN):
                my_in = _buffer_load(it_tab, fx.Int32(RANK), 1, fx.Int64)[0]

            rbid = bid - fx.Int32(RS_OFF)
            if const_expr(OVL):
                OV_THR = max((ITER_R + RSD - 1) // RSD - OVL, 0)
            if const_expr(RSD):  # noqa: SIM102
                if (bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW)):
                    R_NIT = ((ITER_R + RSD - 1) // max(RSD, 1)) * RSW
                    r_base = (
                        fx.Int32(0)
                        if PM
                        else (own_ep - fx.Int32(1)) * fx.Int32(R_NIT + RSW)
                    )
                    r_addr = faddr(
                        (fx.Int32(PRGRAB_OFF + GB * 2) + pm_b)
                        if PM
                        else fx.Int32(RGRAB_OFF + GB)
                    )
                    if tid == fx.Int32(0):
                        fx.ptr_store(
                            fx.Int32(C.atomic_add_agent_one_as(r_addr, 1)) - r_base,
                            sh + fx.Int64(0),
                        )
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    ri = fx.Int32(sh[fx.Int32(0)])
                    rocdl.s_barrier()
                    rck = fx.Int32(-1)
                    while ri < fx.Int32(R_NIT):
                        rnx = fx.Int32(0)
                        if tid == fx.Int32(0):
                            rnx = (
                                fx.Int32(C.atomic_add_agent_one_as(r_addr, 1)) - r_base
                            )
                        rcc = ri // fx.Int32(RSW)
                        if const_expr(OVL):
                            ov_go = (rcc >= fx.Int32(OV_THR)) & (ovs == fx.Int32(0))
                            if ov_go:
                                # first item in the last OVL chunks: every earlier item of this workgroup is complete
                                rocdl.s_waitcnt(vmcnt=0)
                                rocdl.s_barrier()
                                if tid < fx.Int32(WORLD_):
                                    C.atomic_add_system(
                                        peer_flags
                                        + (
                                            fx.Int32(ATH_OFF + GB * WORLD + RANK)
                                            * fx.Int32(4)
                                        ).to(fx.Int64),
                                        1,
                                    )
                            ovs = ov_go.select(fx.Int32(1), ovs)
                        rsl = ri - rcc * fx.Int32(RSW)
                        rj = fx.Int32(0)
                        while rj < fx.Int32(max(RSD, 1)):
                            itr = rcc * fx.Int32(max(RSD, 1)) + rj
                            rneed = itr // fx.Int32(CQ_IPQ)
                            if (rneed > rck) & (itr < fx.Int32(ITER_R)):
                                # the first iteration of this workgroup in cpq chunk rneed: the peers' copies of it (and,
                                # chunks completing in order, of every earlier one) are in their registered buffers
                                if tid < fx.Int32(WORLD_) and tid != fx.Int32(RANK):
                                    C.spin_until_ge_i32_system(
                                        faddr(
                                            fx.Int32(CHF_B + GB * CHQ_MAX * WORLD)
                                            + rneed * fx.Int32(WORLD)
                                            + tid
                                        ),
                                        cq_ep,
                                        acquire=not CPQ_L,
                                    )
                                rocdl.s_barrier()
                                rck = rneed
                            idxr = (
                                fx.Int32(START)
                                + rsl * fx.Int32(TNUM)
                                + lane
                                + itr * fx.Int32(STRIDE_R)
                            )
                            liver = idxr < fx.Int32(START + PART)
                            vr = _ld16(src_in, liver.select(idxr, fx.Int32(START)))
                            for e in range_constexpr(4):
                                fx.ptr_store(
                                    vr[e],
                                    sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e)),
                                )
                            rocdl.s_waitcnt(lgkmcnt=0)
                            rocdl.s_barrier()
                            if warp_id == fx.Int32(0):
                                accr = atom_bf16_to_f32(
                                    fx.Vector.from_elements(
                                        [
                                            fx.Int32(
                                                sh[lane * fx.Int32(4) + fx.Int32(e)]
                                            )
                                            for e in range_constexpr(4)
                                        ],
                                        fx.Int32,
                                    )
                                )
                                for r in range_constexpr(1, WORLD_):
                                    baser = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                                    accr = accr + atom_bf16_to_f32(
                                        fx.Vector.from_elements(
                                            [
                                                fx.Int32(sh[baser + fx.Int32(e)])
                                                for e in range_constexpr(4)
                                            ],
                                            fx.Int32,
                                        )
                                    )
                                if liver:
                                    _st16(
                                        my_tmp,
                                        idxr - fx.Int32(START),
                                        atom_f32_to_bf16(accr),
                                    )
                            rocdl.s_waitcnt(lgkmcnt=0)
                            rocdl.s_barrier()
                            rj = rj + fx.Int32(1)
                        if tid == fx.Int32(0):
                            fx.ptr_store(rnx, sh + fx.Int64(0))
                        rocdl.s_waitcnt(lgkmcnt=0)
                        rocdl.s_barrier()
                        ri = fx.Int32(sh[fx.Int32(0)])
                        rocdl.s_barrier()
            if (bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW)):
                itw = fx.Int32(ITER_R if RSD else 0)
                while itw < fx.Int32(ITER_R):
                    if const_expr(CPQ):  # noqa: SIM102
                        if itw % fx.Int32(CQ_IPQ) == fx.Int32(0):
                            # the peers' chunk itw // CQ_IPQ of this rank's part is in their registered buffers
                            if tid < fx.Int32(WORLD_) and tid != fx.Int32(RANK):
                                C.spin_until_ge_i32_system(
                                    faddr(
                                        fx.Int32(CHF_B + GB * CHQ_MAX * WORLD)
                                        + (itw // fx.Int32(CQ_IPQ)) * fx.Int32(WORLD)
                                        + tid
                                    ),
                                    cq_ep,
                                    acquire=not CPQ_L,
                                )
                            rocdl.s_barrier()
                    if const_expr(CPIN):  # noqa: SIM102
                        if itw % fx.Int32(IPQ) == fx.Int32(0):
                            # the peers' copies of part itw // IPQ of what this workgroup reads
                            if tid < fx.Int32(WORLD_) and tid != fx.Int32(RANK):
                                C.spin_until_ge_i32_system(
                                    faddr(cpf(bid, itw // fx.Int32(IPQ), tid)),
                                    flag,
                                    acquire=True,
                                )
                            rocdl.s_barrier()
                    idxw = (
                        fx.Int32(START)
                        + rbid * fx.Int32(TNUM)
                        + lane
                        + itw * fx.Int32(STRIDE_R)
                    )
                    livew = idxw < fx.Int32(START + PART)
                    vw = _ld16(src_in, livew.select(idxw, fx.Int32(START)))
                    for e in range_constexpr(4):
                        fx.ptr_store(
                            vw[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e))
                        )
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    if warp_id == fx.Int32(0):
                        accw = atom_bf16_to_f32(
                            fx.Vector.from_elements(
                                [
                                    fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)])
                                    for e in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                        for r in range_constexpr(1, WORLD_):
                            basew = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                            accw = accw + atom_bf16_to_f32(
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(sh[basew + fx.Int32(e)])
                                        for e in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                            )
                        if livew:
                            _st16(
                                my_tmp, idxw - fx.Int32(START), atom_f32_to_bf16(accw)
                            )
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rocdl.s_barrier()
                    itw = itw + fx.Int32(1)
            if const_expr(CPIN):  # noqa: SIM102
                if bid >= fx.Int32(RSW):
                    # copier: pairs (b, q) in part-major order; items = (other owner j, step in part, lane)
                    pi = bid - fx.Int32(RSW)
                    while pi < fx.Int32(CP_NPAIR):
                        qq = pi // fx.Int32(RSW)
                        bb = pi - qq * fx.Int32(RSW)
                        # the flag value of workgroup bb (equal on every rank; bb updates it only after its end sync,
                        # which needs the peers' reduce-scatter, which needs these flags)
                        fb = C.load_i32_global_system(
                            faddr(fx.Int32(CNT_OFF) + bb)
                        ) + fx.Int32(1)
                        tr = fx.Int32(0)
                        while tr < fx.Int32(CP_TRIPS):
                            cidx = []
                            cv = []
                            for u in range_constexpr(CP_U):
                                item = tid + (
                                    tr * fx.Int32(CP_U) + fx.Int32(u)
                                ) * fx.Int32(THREADS)
                                jo = item // fx.Int32(IPQ * TNUM)
                                rem = item - jo * fx.Int32(IPQ * TNUM)
                                st = qq * fx.Int32(IPQ) + rem // fx.Int32(TNUM)
                                ln = rem % fx.Int32(TNUM)
                                ow = (fx.Int32(RANK + 1) + jo) % fx.Int32(WORLD_)
                                off = bb * fx.Int32(TNUM) + ln + st * fx.Int32(STRIDE_R)
                                ok = (
                                    (item < fx.Int32(CP_ITEMS))
                                    & (st < fx.Int32(ITER_R))
                                    & (off < fx.Int32(PART))
                                )
                                gi = ok.select(ow * fx.Int32(PART) + off, fx.Int32(0))
                                cidx.append((gi, ok))
                                cv.append(_ld16(x_base, gi))
                            for u in range_constexpr(CP_U):
                                gi, ok = cidx[u]
                                if ok:
                                    _st16(my_in, gi, cv[u])
                            tr = tr + fx.Int32(1)
                        rocdl.s_waitcnt(vmcnt=0)
                        rocdl.s_barrier()
                        if tid < fx.Int32(WORLD_) and tid != fx.Int32(RANK):
                            C.store_i32_global_system_release(
                                peer_flags
                                + (cpf(bb, qq, fx.Int32(RANK)) * fx.Int32(4)).to(
                                    fx.Int64
                                ),
                                fb,
                            )
                        pi = pi + fx.Int32(CP_NC)
        else:
            it = fx.Int32(0)
            while it < fx.Int32(ITER):
                idx = (
                    fx.Int32(START)
                    + bid * fx.Int32(TNUM)
                    + lane
                    + it * fx.Int32(STRIDE)
                )
                live = idx < fx.Int32(START + PART)
                v = _ld16(src_in, live.select(idx, fx.Int32(START)))
                for e in range_constexpr(4):
                    fx.ptr_store(v[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e)))
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                if warp_id == fx.Int32(0):
                    acc = atom_bf16_to_f32(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)])
                                for e in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    )
                    for r in range_constexpr(1, WORLD_):
                        base = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                        acc = acc + atom_bf16_to_f32(
                            fx.Vector.from_elements(
                                [
                                    fx.Int32(sh[base + fx.Int32(e)])
                                    for e in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                    if live:
                        _st16(my_tmp, idx - fx.Int32(START), atom_f32_to_bf16(acc))
                rocdl.s_waitcnt(lgkmcnt=0)
                rocdl.s_barrier()
                it = it + fx.Int32(1)

        # ---- phase-2 buffers and per-thread columns (pure address math; loads only under pre_bank) ----
        def bufs():
            return (
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(prefix_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(bank_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(cw_ptr)), T.f32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(ow_ptr)), T.f32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(out_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(pout_ptr)), T.i32, 16),
            )

        def phys(l):
            """logical row (the walk order) -> physical row; identity when row_map is off"""
            if const_expr(ROW_MAP == 1):
                return (l + fx.Int32(RANK * MR)) % fx.Int32(M)
            if const_expr(ROW_MAP == 2):
                return ((l + fx.Int32(RANK)) % fx.Int32(WORLD_)) * fx.Int32(
                    MR
                ) + l // fx.Int32(WORLD_)
            if const_expr(ROW_MAP == 3):
                # as 2, plus the turn l // NWG in the owner: with NWG % WORLD == 0 row_map=2 pins every workgroup to
                # one owner (a quarter of them read only local S and idle at the end); this rotates it per turn
                return (
                    (l + l // fx.Int32(NWG) + fx.Int32(RANK)) % fx.Int32(WORLD_)
                ) * fx.Int32(MR) + l // fx.Int32(WORLD_)
            return l

        zero8 = fx.Vector.from_elements([fx.Float32(0.0)] * ATOM, fx.Float32)

        def f32x8(buf, col_f32):
            lo = _buffer_load(buf, col_f32, 4, fx.Float32)
            hi = _buffer_load(buf, col_f32 + fx.Int32(4), 4, fx.Float32)
            return fx.Vector.from_elements(
                [lo[e] for e in range_constexpr(4)]
                + [hi[e] for e in range_constexpr(4)],
                fx.Float32,
            )

        def block_sum(vals, slot, par=None):
            """par (odd block-sum count per row only): the turn's parity, flips the slot every turn."""
            if const_expr(par is None):
                base = fx.Int32(slot * NVAL * NWAVES)
            else:
                base = ((fx.Int32(slot) + par) % fx.Int32(2)) * fx.Int32(NVAL * NWAVES)
            for i in range_constexpr(len(vals)):
                if const_expr(par is None):
                    off = fx.Int32(slot * NVAL * NWAVES + i * NWAVES) + wave
                else:
                    off = base + fx.Int32(i * NWAVES) + wave
                fx.ptr_store(_dpp_sum(vals[i]), part + fx.Int64(off))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            res = []
            for i in range_constexpr(len(vals)):
                t = fx.Float32(0.0)
                for w in range_constexpr(NWAVES):
                    if const_expr(par is None):
                        off = fx.Int32(slot * NVAL * NWAVES + i * NWAVES + w)
                    else:
                        off = base + fx.Int32(i * NWAVES + w)
                    t = t + fx.Float32(part[off])
                res.append(t)
            return res

        def dot_sq_w(vs, cw_):
            d = fx.Float32(0.0)
            q = fx.Float32(0.0)
            for k in range_constexpr(APT):
                d = d + fx.Float32(
                    (vs[k] * cw_[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
                q = q + fx.Float32(
                    (vs[k] * vs[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
            return [d, q]

        def bank_partial(row, turn, atoms_, valids_, cws_, bank_buf_, ws_buf_):
            """bpre: online softmax over the row's nvb bank rows (the ps_last bank loop), unnormalized fp32 mix and
            (max, sum) stored to the workspace"""
            bbase = row * fx.Int32(bank_stride_t)
            sb = (turn % fx.Int32(2)) if (nvb % 2 == 1) else None

            def load_row(b):
                brow = (bbase + fx.Int32(b) * fx.Int32(bank_stride_b)) // fx.Int32(2)
                return [
                    _buffer_load(
                        bank_buf_,
                        brow + atoms_[k] * fx.Int32(ATOM_I32),
                        ATOM_I32,
                        fx.Int32,
                    )
                    for k in range_constexpr(APT)
                ]

            def hmask(k, v):
                return valids_[k].select(v, zero8) if TAIL else v

            if const_expr(BPRE == 2):
                # all nvb scores in one block reduction, global max, mix from the raw rows in registers
                raw = [load_row(b) for b in range_constexpr(nvb)]
                vals = []
                for b in range_constexpr(nvb):
                    vals = vals + dot_sq_w(
                        [
                            hmask(k, atom_bf16_to_f32(raw[b][k]))
                            for k in range_constexpr(APT)
                        ],
                        cws_,
                    )
                # one block sum per row: alternate the slot per row (the next row's partials must not land in the
                # slot a slower wave is still reading)
                red = block_sum(vals, 0, turn % fx.Int32(2))
                sc = []
                for b in range_constexpr(nvb):
                    with fx.fastmath("afn"):
                        sc.append(
                            red[2 * b] * fmath.rsqrt(red[2 * b + 1] * INV_H + EPS)
                        )
                m = sc[0]
                for b in range_constexpr(1, nvb):
                    m = (sc[b] > m).select(sc[b], m)
                w = [fmath.exp(sc[b] - m) for b in range_constexpr(nvb)]
                acc = w[0]
                for b in range_constexpr(1, nvb):
                    acc = acc + w[b]
                o = [
                    hmask(k, atom_bf16_to_f32(raw[0][k])) * w[0]
                    for k in range_constexpr(APT)
                ]
                for b in range_constexpr(1, nvb):
                    for k in range_constexpr(APT):
                        o[k] = o[k] + hmask(k, atom_bf16_to_f32(raw[b][k])) * w[b]
            queue = [
                load_row(b) for b in range_constexpr(min(PF, nvb) if BPRE == 1 else 0)
            ]
            for b in range_constexpr(nvb if BPRE == 1 else 0):
                cur = queue.pop(0)
                if const_expr(b + PF < nvb):
                    queue.append(load_row(b + PF))
                v = [hmask(k, atom_bf16_to_f32(cur[k])) for k in range_constexpr(APT)]
                d, q = block_sum(dot_sq_w(v, cws_), b % 2, sb)
                with fx.fastmath("afn"):
                    s = d * fmath.rsqrt(q * INV_H + EPS)
                if const_expr(b == 0):
                    m = s
                    acc = fx.Float32(1.0)
                    o = v
                else:
                    mn = (s > m).select(s, m)
                    r = fmath.exp(m - mn)
                    p = fmath.exp(s - mn)
                    acc = acc * r + p
                    o = [o[k] * r + v[k] * p for k in range_constexpr(APT)]
                    m = mn
            for k in range_constexpr(APT):
                if valids_[k]:
                    off = (row * fx.Int32(A_TOTAL) + atoms_[k]) * fx.Int32(ATOM)
                    _buffer_store(
                        ws_buf_,
                        off,
                        fx.Vector.from_elements(
                            [o[k][e] for e in range_constexpr(4)], fx.Float32
                        ),
                    )
                    _buffer_store(
                        ws_buf_,
                        off + fx.Int32(4),
                        fx.Vector.from_elements(
                            [o[k][4 + e] for e in range_constexpr(4)], fx.Float32
                        ),
                    )
            if tid == fx.Int32(0):
                _buffer_store(
                    ws_buf_,
                    fx.Int32(WS_ST) + row * fx.Int32(2),
                    fx.Vector.from_elements([m, acc], fx.Float32),
                )

        # ---- bpre: bank partials by the workgroups that skip the reduce-scatter (before their end sync) ----
        if const_expr(
            BPRE and DIAG not in (4, 5, 6, 7)
        ):  # diag=4 (diagnostic only, fails the gate): helpers idle
            hatoms = []
            hvalids = []
            for k in range_constexpr(APT):
                ha_ = tid + fx.Int32(k * THREADS)
                hvalid = ha_ < fx.Int32(A_TOTAL)
                hatoms.append(hvalid.select(ha_, fx.Int32(0)) if TAIL else ha_)
                hvalids.append(hvalid)
            hid = (bid < fx.Int32(RS_OFF)).select(bid, bid - fx.Int32(RSW))
            if (bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW)):
                _hpre_b, hbank_b, hcw_b, _how_b, _hout_b, _hpout_b = bufs()
                hws_b = _buffer_ptr(_to_sgpr_i64(buf_base_i64(ws_ptr)), T.f32, 16)
                hcws = [
                    f32x8(hcw_b, hatoms[k] * fx.Int32(ATOM))
                    for k in range_constexpr(APT)
                ]
                hj = fx.Int32(0)
                while hj < fx.Int32(HT):
                    hrow = hid + hj * fx.Int32(NH)
                    if hrow < fx.Int32(M):
                        bank_partial(hrow, hj, hatoms, hvalids, hcws, hbank_b, hws_b)
                    hj = hj + fx.Int32(1)

        # ---- end_sync, then a grid barrier on this rank ----
        rocdl.s_waitcnt(vmcnt=0)
        rocdl.s_barrier()
        tstamp(2)
        pre = None
        if const_expr(PRE_BANK):
            pre_buf, bank_buf, cw_buf, ow_buf, out_buf, pout_buf = bufs()

        def issue_pre():
            # the first row's prefix and bank rows do not depend on the all-reduce: issue them before the waits
            atoms0 = []
            cols0 = []
            for k in range_constexpr(APT):
                a_ = tid + fx.Int32(k * THREADS)
                sa = (a_ < fx.Int32(A_TOTAL)).select(a_, fx.Int32(0)) if TAIL else a_
                atoms0.append(sa)
                cols0.append(sa * fx.Int32(ATOM_I32))
            row0 = phys(bid)
            rowc = (row0 < fx.Int32(M)).select(row0, fx.Int32(0))
            rb0 = rowc * fx.Int32(ROW_I32)
            bb0 = rowc * fx.Int32(bank_stride_t)
            pre_p = [
                _buffer_load(pre_buf, rb0 + cols0[k], ATOM_I32, fx.Int32)
                for k in range_constexpr(APT)
            ]
            NPRE = nvb if TWO_PASS else min(PF, nvb)
            pre_b = []
            for b in range_constexpr(NPRE):
                brow = (bb0 + fx.Int32(b) * fx.Int32(bank_stride_b)) // fx.Int32(2)
                pre_b.append(
                    [
                        _buffer_load(bank_buf, brow + cols0[k], ATOM_I32, fx.Int32)
                        for k in range_constexpr(APT)
                    ]
                )
            return (pre_p, pre_b)

        flag2 = flag + fx.Int32(1)
        if const_expr(ROWWISE):
            pass
        elif const_expr(DIAG in (6, 7)):
            # diagnostics only: no end sync and no grid barrier (6), and no start sync either (7)
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
        elif const_expr(SYNC1):
            if tid == fx.Int32(0):
                C.fence_system_release()
                a1 = fx.Int32(
                    C.atomic_add_agent_one_as(faddr(fx.Int32(DONE_OFF + GB)), 1)
                )
                fx.ptr_store(a1, sh + fx.Int64(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            target1 = (
                fx.Int32(sh[fx.Int32(0)]) // fx.Int32(NWG) + fx.Int32(1)
            ) * fx.Int32(NWG)
            if tid < fx.Int32(WORLD_):
                C.spin_until_ge_i32_system(
                    peer_flags + (fx.Int32(DONE_OFF + GB) * fx.Int32(4)).to(fx.Int64),
                    target1,
                    acquire=True,
                )
            rocdl.s_barrier()
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
        elif const_expr(OWN):
            # per-owner readiness: every wave passed s_waitcnt vmcnt(0) above, so this workgroup's uncached tmp
            # stores are in memory; a reduce-scatter workgroup pushes its done flag to every rank (itself included),
            # a bpre helper sets its local done flag (after an L2 writeback for the cached workspace), and the
            # workgroup then waits only for what its own rows need: the reduce-scatter of their owner (bid + RANK) %
            # WORLD (row_map=2, NWG and p2_wgs multiples of WORLD) and every helper's partials. No grid barrier: the
            # local owner's rows start right after this rank's reduce-scatter, a remote owner's as soon as that rank's
            # reduce-scatter is done. A peer's kernel cannot end before this rank's reduce-scatter reads of its input
            # are over (its readers of this rank's rows wait for these flags), which is what the end sync guaranteed.
            if ((bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW))) & (
                tid < fx.Int32(WORLD_)
            ):
                if const_expr(OVL):  # noqa: SIM102
                    if ovs == fx.Int32(0):
                        C.atomic_add_system(
                            peer_flags
                            + (fx.Int32(ATH_OFF + GB * WORLD + RANK) * fx.Int32(4)).to(
                                fx.Int64
                            ),
                            1,
                        )
                if const_expr(OWN == 2):
                    C.atomic_add_system(
                        peer_flags
                        + (fx.Int32(OCNT_OFF + GB * WORLD + RANK) * fx.Int32(4)).to(
                            fx.Int64
                        ),
                        1,
                    )
                else:
                    C.store_i32_global_system_monotonic(
                        peer_flags
                        + (
                            (
                                fx.Int32(OWNF_OFF + (GB * WORLD + RANK) * OWN_RS)
                                + bid
                                - fx.Int32(RS_OFF)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64),
                        own_ep,
                    )
            if const_expr(BPRE):  # noqa: SIM102
                if ((bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW))) & (
                    tid == fx.Int32(0)
                ):
                    if const_expr(not WS_UC):
                        # cached workspace: its stores reach memory before the flag (no acquire on the reader side:
                        # every L2 is invalidated at kernel start and nobody reads the workspace before this flag)
                        C.fence_agent_release()
                    if const_expr(OWN == 2):
                        C.atomic_add_agent_one_as(faddr(fx.Int32(HCNT_OFF + GB)), 1)
                    else:
                        hfi = (bid < fx.Int32(RS_OFF)).select(bid, bid - fx.Int32(RSW))
                        C.store_i32_global_system_monotonic(
                            faddr(fx.Int32(HF_OFF + GB * OWN_H) + hfi), own_ep
                        )
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
            if const_expr(OWN == 2):
                own_t = own_ep * fx.Int32(RSW)
                if const_expr(GS):
                    o2_cp = (bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW))
                    o2_rd = (bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW))
                    for j in range_constexpr(WORLD_):
                        if const_expr(j != RANK and not OVL):
                            if o2_cp & (tid == fx.Int32(0)):
                                C.spin_until_ge_i32_system(
                                    faddr(fx.Int32(OCNT_OFF + GB * WORLD + j)), own_t
                                )
                        else:
                            if o2_rd & (tid == fx.Int32(0)):
                                C.spin_until_ge_i32_system(
                                    faddr(fx.Int32(OCNT_OFF + GB * WORLD + j)), own_t
                                )
                else:
                    o2_rd = (bid < fx.Int32(P2W)) & (bid < fx.Int32(M))
                    if o2_rd & (tid == fx.Int32(0)):
                        C.spin_until_ge_i32_system(
                            faddr(
                                fx.Int32(OCNT_OFF + GB * WORLD)
                                + (bid + fx.Int32(RANK)) % fx.Int32(WORLD_)
                            ),
                            own_t,
                        )
                if const_expr(BPRE):  # noqa: SIM102
                    if o2_rd & (tid == fx.Int32(0)):
                        C.spin_until_ge_i32_system(
                            faddr(fx.Int32(HCNT_OFF + GB)), own_ep * fx.Int32(NH)
                        )
                rocdl.s_barrier()
            elif const_expr(GS):
                # copiers: every remote owner's reduce-scatter (its tmp complete, its reads of this rank's input
                # buffer over); readers (helpers): the local owner's reduce-scatter and every helper's partials
                gs_cp = (bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW))
                gs_rd = (bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW))
                for j in range_constexpr(WORLD_):
                    if const_expr(j != RANK):
                        if gs_cp & (tid < fx.Int32(RSW)):
                            C.spin_until_ge_i32_system(
                                faddr(
                                    fx.Int32(OWNF_OFF + (GB * WORLD + j) * OWN_RS) + tid
                                ),
                                own_ep,
                            )
                    else:
                        if gs_rd & (tid < fx.Int32(RSW)):
                            C.spin_until_ge_i32_system(
                                faddr(
                                    fx.Int32(OWNF_OFF + (GB * WORLD + j) * OWN_RS) + tid
                                ),
                                own_ep,
                            )
                own_rd = gs_rd
            else:
                own_o = (bid + fx.Int32(RANK)) % fx.Int32(WORLD_)
                own_rd = (bid < fx.Int32(P2W)) & (bid < fx.Int32(M))
                if own_rd & (tid < fx.Int32(RSW)):
                    C.spin_until_ge_i32_system(
                        faddr(
                            fx.Int32(OWNF_OFF + GB * WORLD * OWN_RS)
                            + own_o * fx.Int32(OWN_RS)
                            + tid
                        ),
                        own_ep,
                    )
            if const_expr(BPRE and OWN == 1):
                for j in range_constexpr((NH + THREADS - 1) // THREADS):
                    if own_rd & (tid < fx.Int32(NH - j * THREADS)):
                        C.spin_until_ge_i32_system(
                            faddr(fx.Int32(HF_OFF + GB * OWN_H + j * THREADS) + tid),
                            own_ep,
                        )
            if const_expr(OWN == 1):
                rocdl.s_barrier()
            if const_expr(OWN_ADV):
                # this workgroup waited for every local reduce-scatter workgroup and every helper: all of this rank's
                # workgroups have read the epoch
                ADV_B = (0 if RS_OFF > 0 else RSW) if GS else 0
                if (bid == fx.Int32(ADV_B)) & (tid == fx.Int32(0)):
                    C.store_i32_global_system_monotonic(
                        faddr(fx.Int32(SCNT_OFF + GB)), own_ep
                    )
        else:
            if const_expr(PRE_BANK):
                # release first (a release waits for this wave's earlier loads), then the loads, then the wait
                if tid < fx.Int32(WORLD_):
                    C.store_i32_global_system_release(
                        peer_flags
                        + (
                            (
                                fx.Int32(END_OFF)
                                + bid * fx.Int32(WORLD_)
                                + fx.Int32(RANK)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64),
                        flag2,
                    )
                pre = issue_pre()
                if tid < fx.Int32(WORLD_):
                    C.spin_until_ge_i32_system(
                        faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + tid),
                        flag2,
                        acquire=True,
                    )
            elif const_expr(LSYNC):
                # every wave passed s_waitcnt vmcnt(0) above: its uncached tmp stores are in memory
                if (tid < fx.Int32(WORLD_)) & (
                    fx.Int32(1 if LSYNC in (1, 3) else 0)
                    + (bid >= fx.Int32(RS_OFF)).select(fx.Int32(1), fx.Int32(0))
                    * (bid < fx.Int32(RS_OFF + RSW)).select(fx.Int32(1), fx.Int32(0))
                    > fx.Int32(0)
                ):
                    C.store_i32_global_system_monotonic(
                        peer_flags
                        + (
                            (
                                fx.Int32(END_OFF)
                                + bid * fx.Int32(WORLD_)
                                + fx.Int32(RANK)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64),
                        flag2,
                    )
                    C.spin_until_ge_i32_system(
                        faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + tid), flag2
                    )
            else:
                if tid < fx.Int32(WORLD_):
                    C.store_i32_global_system_release(
                        peer_flags
                        + (
                            (
                                fx.Int32(END_OFF)
                                + bid * fx.Int32(WORLD_)
                                + fx.Int32(RANK)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64),
                        flag2,
                    )
                    C.spin_until_ge_i32_system(
                        faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + tid),
                        flag2,
                        acquire=True,
                    )
            rocdl.s_barrier()
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
                gaddr = faddr(fx.Int32(GBAR_OFF + GB))
                if const_expr(not LSYNC):
                    C.fence_system_release()
                if const_expr(LSYNC in (3, 4) and BPRE):  # noqa: SIM102
                    if (bid < fx.Int32(RS_OFF)) | (bid >= fx.Int32(RS_OFF + RSW)):
                        # a bpre helper: its workspace stores (cached) reach memory before it arrives
                        C.fence_agent_release()
                a = fx.Int32(C.atomic_add_agent_one_as(gaddr, 1))
                target = ((a // fx.Int32(NWG)) + fx.Int32(1)) * fx.Int32(NWG)
                if const_expr(AG):
                    # epoch of the ag row flags: this geometry's call index, the same in every workgroup
                    fx.ptr_store(a // fx.Int32(NWG) + fx.Int32(1), sh + fx.Int64(0))
                    rocdl.s_waitcnt(lgkmcnt=0)
                C.spin_until_ge_i32_agent(gaddr, target)
                if const_expr(not LSYNC):
                    C.fence_system_acquire()
                if const_expr(CPQ):  # noqa: SIM102
                    if bid == fx.Int32(0):
                        # every workgroup of this rank read the epoch at its start, before the grid barrier
                        C.store_i32_global_system_monotonic(
                            faddr(fx.Int32(CHE_OFF + GB)), cq_ep
                        )
            rocdl.s_barrier()

        tstamp(3)
        # ---- phase 2: AttnRes per row, S from the owner rank's tmp ----
        if const_expr(not PRE_BANK):
            pre_buf, bank_buf, cw_buf, ow_buf, out_buf, pout_buf = bufs()
        if const_expr(BPRE):
            ws_rd = _buffer_ptr(_to_sgpr_i64(buf_base_i64(ws_ptr)), T.f32, 16)
        if const_expr(GS):
            gs_buf = _buffer_load(it_tab, fx.Int32(RANK), 1, fx.Int64)[0]

        atoms = []
        cols = []
        valids = []
        cws = []
        for k in range_constexpr(APT):
            a_ = tid + fx.Int32(k * THREADS)
            valid = a_ < fx.Int32(A_TOTAL)
            sa = valid.select(a_, fx.Int32(0)) if TAIL else a_
            atoms.append(sa)
            cols.append(sa * fx.Int32(ATOM_I32))
            valids.append(valid)
            cws.append(f32x8(cw_buf, sa * fx.Int32(ATOM)))

        def masked(k, v):
            return valids[k].select(v, zero8) if TAIL else v

        def dot_sq(vs):
            return dot_sq_w(vs, cws)

        def s_vec(lrow):
            """S of a row (clamped into range), the APT packs flattened into one i32 vector (a loop-carried value)"""
            r_ = phys((lrow < fx.Int32(M)).select(lrow, fx.Int32(M - 1)))
            ow_ = r_ // fx.Int32(MR)
            sb_ = _buffer_load(tt_tab, ow_, 1, fx.Int64)[0]
            sr_ = (r_ - ow_ * fx.Int32(MR)) * fx.Int32(A_TOTAL)
            vs_ = [_ld16(sb_, sr_ + atoms[k]) for k in range_constexpr(APT)]
            return fx.Vector.from_elements(
                [vs_[k][e] for k in range_constexpr(APT) for e in range_constexpr(4)],
                fx.Int32,
            )

        def row_body(lrow, turn, pre, s_pre=None, nxt=None, bp=None):
            """nxt (pf_s=2): logical row whose S is issued after this row's last bank load; returns it"""
            s_nx = []
            ows_ = []

            def issue_next():
                if const_expr(nxt is not None):
                    # the output-norm weights first: loads retire in order, so they must not queue behind remote S
                    ows_.extend(
                        [
                            f32x8(ow_buf, cols[k] * fx.Int32(2))
                            for k in range_constexpr(APT)
                        ]
                    )
                    s_nx.append(s_vec(nxt))

            tstamp(6)  # ts: start of this workgroup's row (the last one stays)
            row = phys(lrow)
            rbase = row * fx.Int32(ROW_I32)
            bbase = row * fx.Int32(bank_stride_t)
            owner = row // fx.Int32(MR)
            if const_expr(DIAG == 3):
                s_base = my_tmp
            elif const_expr(GS):
                # remote owners' S from the gathered copy (global row index), the local owner's from this rank's tmp
                s_base = (owner == fx.Int32(RANK)).select(my_tmp, gs_buf)
            else:
                s_base = _buffer_load(tt_tab, owner, 1, fx.Int64)[0]
            if const_expr(GS):
                s_row = (owner == fx.Int32(RANK)).select(
                    row - owner * fx.Int32(MR), row
                ) * fx.Int32(A_TOTAL)
            else:
                s_row = (row - owner * fx.Int32(MR)) * fx.Int32(A_TOTAL)
            # odd block-sum count per row: alternate the slot parity per turn (else the next row's first write
            # lands in the slot the last sum of this row is still being read from)
            sb = (turn % fx.Int32(2)) if ODD else None

            def slot(i):
                return i % 2

            def load_row(b):
                brow = (bbase + fx.Int32(b) * fx.Int32(bank_stride_b)) // fx.Int32(2)
                return [
                    _buffer_load(bank_buf, brow + cols[k], ATOM_I32, fx.Int32)
                    for k in range_constexpr(APT)
                ]

            if const_expr(BPRE and bp is not None):
                ob, st2 = bp  # gpf: issued by the caller before its wait
            elif const_expr(BPRE):
                # the row's bank partials (local, written before the grid barrier), issued before prefix / S
                ob = [
                    masked(
                        k,
                        f32x8(
                            ws_rd, (row * fx.Int32(A_TOTAL) + atoms[k]) * fx.Int32(ATOM)
                        ),
                    )
                    for k in range_constexpr(APT)
                ]
                st2 = _buffer_load(
                    ws_rd, fx.Int32(WS_ST) + row * fx.Int32(2), 2, fx.Float32
                )
            o = []
            # ag: ps = bf16(prefix + S) as the copier stored it (same expression as the ps_round path below)
            for k in range_constexpr(APT if AG else 0):
                if const_expr(AG_SYNC == 1):
                    psraw = _buffer_load(
                        gat_buf, rbase + cols[k], ATOM_I32, fx.Int32, _WT
                    )
                else:
                    psraw = _buffer_load(pout_buf, rbase + cols[k], ATOM_I32, fx.Int32)
                o.append(masked(k, atom_bf16_to_f32(psraw)))

            def issue_ps():
                # prefix and S loads of this row (ps_last: issued after the last bank-row load)
                return (
                    [
                        _buffer_load(pre_buf, rbase + cols[k], ATOM_I32, fx.Int32)
                        for k in range_constexpr(APT)
                    ],
                    [_ld16(s_base, s_row + atoms[k]) for k in range_constexpr(APT)],
                )

            def finish_ps(ld):
                # ps = prefix + S exactly as the default path computes it, prefix_out stored
                res = []
                for k in range_constexpr(APT):
                    p = atom_bf16_to_f32(ld[0][k])
                    sv = atom_bf16_to_f32(ld[1][k])
                    if const_expr(PS_ROUND):
                        pb = atom_f32_to_bf16(p + sv)
                        ps = masked(k, atom_bf16_to_f32(pb))
                        if valids[k]:
                            _buffer_store(pout_buf, rbase + cols[k], pb)
                    else:
                        ps = masked(k, p + sv)
                        if valids[k]:
                            _buffer_store(
                                pout_buf, rbase + cols[k], atom_f32_to_bf16(ps)
                            )
                    res.append(ps)
                return res

            for k in range_constexpr(0 if (AG or PS_LAST) else APT):
                if const_expr(pre is not None):
                    praw = pre[0][k]
                else:
                    praw = _buffer_load(pre_buf, rbase + cols[k], ATOM_I32, fx.Int32)
                p = atom_bf16_to_f32(praw)
                if const_expr(s_pre is not None):
                    sv = atom_bf16_to_f32(
                        fx.Vector.from_elements(
                            [s_pre[4 * k + e] for e in range_constexpr(4)], fx.Int32
                        )
                    )
                else:
                    sv = atom_bf16_to_f32(_ld16(s_base, s_row + atoms[k]))
                if const_expr(PS_ROUND):
                    pb = atom_f32_to_bf16(p + sv)
                    ps = masked(k, atom_bf16_to_f32(pb))
                    if valids[k]:
                        _buffer_store(pout_buf, rbase + cols[k], pb)
                else:
                    ps = masked(k, p + sv)
                    if valids[k]:
                        _buffer_store(pout_buf, rbase + cols[k], atom_f32_to_bf16(ps))
                o.append(ps)

            if const_expr(TWO_PASS):
                if const_expr(pre is not None):
                    raw = [pre[1][b] for b in range_constexpr(nvb)]
                else:
                    raw = [load_row(b) for b in range_constexpr(nvb)]
                issue_next()
                vals = dot_sq(o)
                vs = []  # noqa: F841
                for b in range_constexpr(nvb):
                    v = [
                        masked(k, atom_bf16_to_f32(raw[b][k]))
                        for k in range_constexpr(APT)
                    ]
                    vals = vals + dot_sq(v)
                red = block_sum(vals, 0, sb)
                sc = []
                for c in range_constexpr(nvb + 1):
                    with fx.fastmath("afn"):
                        sc.append(
                            red[2 * c] * fmath.rsqrt(red[2 * c + 1] * INV_H + EPS)
                        )
                m = sc[0]
                for c in range_constexpr(1, nvb + 1):
                    m = (sc[c] > m).select(sc[c], m)
                w = [fmath.exp(sc[c] - m) for c in range_constexpr(nvb + 1)]
                tot = w[0]
                for c in range_constexpr(1, nvb + 1):
                    tot = tot + w[c]
                inv = fx.Float32(1.0) / tot
                wn = [w[c] * inv for c in range_constexpr(nvb + 1)]
                acc_o = [o[k] * wn[0] for k in range_constexpr(APT)]
                for b in range_constexpr(nvb):
                    for k in range_constexpr(APT):
                        acc_o[k] = (
                            acc_o[k]
                            + masked(k, atom_bf16_to_f32(raw[b][k])) * wn[b + 1]
                        )
                o = acc_o
                fin_slot = 1
            elif const_expr(BPRE):
                # ps folded into the precomputed bank partials, as ps_last folds it in after its bank loop
                d, q = block_sum(dot_sq(o), slot(0), sb)
                with fx.fastmath("afn"):
                    s = d * fmath.rsqrt(q * INV_H + EPS)
                m = st2[0]
                mn = (s > m).select(s, m)
                r = fmath.exp(m - mn)
                p = fmath.exp(s - mn)
                acc = st2[1] * r + p
                o = [ob[k] * r + o[k] * p for k in range_constexpr(APT)]
                inv = fx.Float32(1.0) / acc
                o = [o[k] * inv for k in range_constexpr(APT)]
                fin_slot = 1
            elif const_expr(PS_LAST):
                queue = [load_row(b) for b in range_constexpr(min(PF, nvb))]
                ps_ld = issue_ps() if nvb <= PF else None
                for b in range_constexpr(nvb):
                    cur = queue.pop(0)
                    if const_expr(b + PF < nvb):
                        queue.append(load_row(b + PF))
                        if const_expr(b + PF == nvb - 1):
                            ps_ld = issue_ps()
                    v = [
                        masked(k, atom_bf16_to_f32(cur[k]))
                        for k in range_constexpr(APT)
                    ]
                    d, q = block_sum(dot_sq(v), slot(b), sb)
                    with fx.fastmath("afn"):
                        s = d * fmath.rsqrt(q * INV_H + EPS)
                    if const_expr(b == 0):
                        m = s
                        acc = fx.Float32(1.0)
                        o = v
                    else:
                        mn = (s > m).select(s, m)
                        r = fmath.exp(m - mn)
                        p = fmath.exp(s - mn)
                        acc = acc * r + p
                        o = [o[k] * r + v[k] * p for k in range_constexpr(APT)]
                        m = mn
                ops = finish_ps(ps_ld)
                d, q = block_sum(dot_sq(ops), slot(nvb), sb)
                with fx.fastmath("afn"):
                    s = d * fmath.rsqrt(q * INV_H + EPS)
                mn = (s > m).select(s, m)
                r = fmath.exp(m - mn)
                p = fmath.exp(s - mn)
                acc = acc * r + p
                o = [o[k] * r + ops[k] * p for k in range_constexpr(APT)]
                inv = fx.Float32(1.0) / acc
                o = [o[k] * inv for k in range_constexpr(APT)]
                fin_slot = (nvb + 1) % 2
            else:
                if const_expr(pre is not None):
                    queue = [pre[1][b] for b in range_constexpr(min(PF, nvb))]
                else:
                    queue = [load_row(b) for b in range_constexpr(min(PF, nvb))]
                if const_expr(nvb <= PF):
                    issue_next()
                d, q = block_sum(dot_sq(o), slot(0), sb)
                tstamp(7)  # ts: the row's ps (remote S) has arrived and is scored
                with fx.fastmath("afn"):
                    m = d * fmath.rsqrt(q * INV_H + EPS)
                acc = fx.Float32(1.0)
                for b in range_constexpr(nvb):
                    cur = queue.pop(0)
                    if const_expr(b + PF < nvb):
                        queue.append(load_row(b + PF))
                        if const_expr(b + PF == nvb - 1):
                            issue_next()
                    v = [
                        masked(k, atom_bf16_to_f32(cur[k]))
                        for k in range_constexpr(APT)
                    ]
                    d, q = block_sum(dot_sq(v), slot(b + 1), sb)
                    with fx.fastmath("afn"):
                        s = d * fmath.rsqrt(q * INV_H + EPS)
                    mn = (s > m).select(s, m)
                    r = fmath.exp(m - mn)
                    p = fmath.exp(s - mn)
                    acc = acc * r + p
                    o = [o[k] * r + v[k] * p for k in range_constexpr(APT)]
                    m = mn
                inv = fx.Float32(1.0) / acc
                o = [o[k] * inv for k in range_constexpr(APT)]
                fin_slot = (nvb + 1) % 2
            sq = fx.Float32(0.0)
            for k in range_constexpr(APT):
                sq = sq + fx.Float32(
                    (o[k] * o[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
            (tot,) = block_sum([sq], fin_slot, sb)
            with fx.fastmath("afn"):
                rs = fmath.rsqrt(tot * INV_H + OUT_EPS)
            for k in range_constexpr(APT):
                ow = ows_[k] if ows_ else f32x8(ow_buf, cols[k] * fx.Int32(2))
                if valids[k]:
                    _buffer_store(
                        out_buf, rbase + cols[k], atom_f32_to_bf16(o[k] * rs * ow)
                    )
            return s_nx[0] if s_nx else None

        if const_expr(SPLIT):
            srcs_q = [
                _buffer_load(it_tab, fx.Int32(r), 1, fx.Int64)[0]
                for r in range_constexpr(WORLD_)
            ]
            # epoch = call index of this geometry's counter slot, the same on every rank (same kernel sequence)
            if tid == fx.Int32(0):
                a0 = fx.Int32(
                    C.atomic_add_agent_one_as(faddr(fx.Int32(GBAR_OFF + GB)), 1)
                )
                fx.ptr_store(a0 // fx.Int32(NWG) + fx.Int32(1), sh + fx.Int64(0))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            epoch = fx.Int32(sh[fx.Int32(0)])
            rocdl.s_barrier()

            def rowq(o, q):
                return (
                    fx.Int32(
                        ROWF_OFF + ((GB + ROWF_SLOTS // 2) * WORLD + o) * ROWF_ROWS
                    )
                    + q
                )

            if bid < fx.Int32(NRS):
                NB_ = (MR + NRS * SPLIT_G - 1) // (NRS * SPLIT_G)
                i = fx.Int32(0)
                while i < fx.Int32(NB_):
                    ps = [
                        bid + (i * fx.Int32(SPLIT_G) + fx.Int32(g)) * fx.Int32(NRS)
                        for g in range_constexpr(SPLIT_G)
                    ]
                    vals = []
                    for g in range_constexpr(SPLIT_G):
                        pc = (ps[g] < fx.Int32(MR)).select(ps[g], fx.Int32(0))
                        vals.append(
                            [
                                [
                                    _ld16(
                                        srcs_q[r],
                                        fx.Int32(RANK * MR * A_TOTAL)
                                        + pc * fx.Int32(A_TOTAL)
                                        + atoms[k],
                                    )
                                    for r in range_constexpr(WORLD_)
                                ]
                                for k in range_constexpr(APT)
                            ]
                        )
                    for g in range_constexpr(SPLIT_G):
                        for k in range_constexpr(APT):
                            acc = atom_bf16_to_f32(vals[g][k][0])
                            for r in range_constexpr(1, WORLD_):
                                acc = acc + atom_bf16_to_f32(vals[g][k][r])
                            if valids[k] and (ps[g] < fx.Int32(MR)):
                                _st16(
                                    my_tmp,
                                    ps[g] * fx.Int32(A_TOTAL) + atoms[k],
                                    atom_f32_to_bf16(acc),
                                )
                    rocdl.s_waitcnt(vmcnt=0)
                    rocdl.s_barrier()
                    if tid < fx.Int32(WORLD_):
                        for g in range_constexpr(SPLIT_G):
                            if ps[g] < fx.Int32(MR):
                                C.store_i32_global_system_release(
                                    peer_flags
                                    + (rowq(RANK, ps[g]) * fx.Int32(4)).to(fx.Int64),
                                    epoch,
                                )
                    i = i + fx.Int32(1)
            else:
                NT_ = (M + NRD - 1) // NRD
                n = fx.Int32(0)
                while n < fx.Int32(NT_):
                    l = (bid - fx.Int32(NRS)) + n * fx.Int32(NRD)
                    if l < fx.Int32(M):
                        o = (l + fx.Int32(RANK)) % fx.Int32(WORLD_)
                        q = l // fx.Int32(WORLD_)
                        if tid == fx.Int32(0):
                            C.spin_until_ge_i32_system(
                                faddr(rowq(o, q)), epoch, acquire=True
                            )
                        rocdl.s_barrier()
                        row_body(o * fx.Int32(MR) + q, n, None)
                    n = n + fx.Int32(1)
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
        elif const_expr(PIPE):
            srcs_p = [
                _buffer_load(it_tab, fx.Int32(r), 1, fx.Int64)[0]
                for r in range_constexpr(WORLD_)
            ]

            def rowf(o, q):
                return fx.Int32(ROWF_OFF + (GB * WORLD + o) * ROWF_ROWS) + q

            def produce(p):
                # reduce-scatter of owned row p, rank order 0..WORLD-1 in fp32 as the LDS version, then the flag
                for k in range_constexpr(APT):
                    gidx = (
                        fx.Int32(RANK * MR * A_TOTAL) + p * fx.Int32(A_TOTAL) + atoms[k]
                    )
                    vs = [_ld16(srcs_p[r], gidx) for r in range_constexpr(WORLD_)]
                    acc = atom_bf16_to_f32(vs[0])
                    for r in range_constexpr(1, WORLD_):
                        acc = acc + atom_bf16_to_f32(vs[r])
                    if valids[k]:
                        _st16(
                            my_tmp,
                            p * fx.Int32(A_TOTAL) + atoms[k],
                            atom_f32_to_bf16(acc),
                        )
                rocdl.s_waitcnt(vmcnt=0)
                rocdl.s_barrier()
                if tid < fx.Int32(WORLD_):
                    C.store_i32_global_system_release(
                        peer_flags + (rowf(RANK, p) * fx.Int32(4)).to(fx.Int64), flag
                    )

            TP = (MR + NWG - 1) // NWG
            t = fx.Int32(0)
            while t < fx.Int32(TP + LAG):
                if t < fx.Int32(TP):
                    p = bid + t * fx.Int32(NWG)
                    if p < fx.Int32(MR):
                        produce(p)
                if t >= fx.Int32(LAG):
                    q = bid + (t - fx.Int32(LAG)) * fx.Int32(NWG)
                    if q < fx.Int32(MR):
                        for j in range_constexpr(WORLD_):
                            o = (RANK + j) % WORLD_
                            if const_expr(o != RANK):
                                if tid == fx.Int32(0):
                                    C.spin_until_ge_i32_system(
                                        faddr(rowf(o, q)), flag, acquire=True
                                    )
                                rocdl.s_barrier()
                            row_body(
                                fx.Int32(o * MR) + q,
                                t * fx.Int32(WORLD_) + fx.Int32(j),
                                None,
                            )
                t = t + fx.Int32(1)
            if tid == fx.Int32(0):
                C.store_i32_global_system_monotonic(cnt_addr, flag2)
        elif const_expr(AG):
            epoch = fx.Int32(sh[fx.Int32(0)])
            gat_buf = _buffer_ptr(
                _to_sgpr_i64(_buffer_load(it_tab, fx.Int32(RANK), 1, fx.Int64)[0]),
                T.i32,
                16,
            )

            def agflag(l):
                return faddr(fx.Int32(AGF_OFF + GB * AGF_ROWS) + l)

            if bid < fx.Int32(AG):
                # copier: rows l = bid + (j * AG_ROWS + g) * AG, ps = bf16(prefix + S) -> prefix_out (+ gathered copy)
                NJ = (M + AG * AG_ROWS - 1) // (AG * AG_ROWS)
                j = fx.Int32(0)
                while j < fx.Int32(NJ):
                    ls = [
                        bid + (j * fx.Int32(AG_ROWS) + fx.Int32(g)) * fx.Int32(AG)
                        for g in range_constexpr(AG_ROWS)
                    ]
                    rbs = []
                    svs = []
                    pvs = []
                    for g in range_constexpr(AG_ROWS):
                        r_ = phys((ls[g] < fx.Int32(M)).select(ls[g], fx.Int32(M - 1)))
                        ow_ = r_ // fx.Int32(MR)
                        sb_ = _buffer_load(tt_tab, ow_, 1, fx.Int64)[0]
                        sr_ = (r_ - ow_ * fx.Int32(MR)) * fx.Int32(A_TOTAL)
                        rb_ = r_ * fx.Int32(ROW_I32)
                        rbs.append(rb_)
                        svs.append(
                            [_ld16(sb_, sr_ + atoms[k]) for k in range_constexpr(APT)]
                        )
                        pvs.append(
                            [
                                _buffer_load(pre_buf, rb_ + cols[k], ATOM_I32, fx.Int32)
                                for k in range_constexpr(APT)
                            ]
                        )
                    for g in range_constexpr(AG_ROWS):
                        for k in range_constexpr(APT):
                            pb = atom_f32_to_bf16(
                                atom_bf16_to_f32(pvs[g][k])
                                + atom_bf16_to_f32(svs[g][k])
                            )
                            if valids[k] and (ls[g] < fx.Int32(M)):
                                _buffer_store(pout_buf, rbs[g] + cols[k], pb)
                                if const_expr(AG_SYNC == 1):
                                    _buffer_store(gat_buf, rbs[g] + cols[k], pb, _WT)
                    if const_expr(AG_SYNC == 1):
                        C.fence_release(fx.rocdl.SyncScope.Workgroup)
                    rocdl.s_waitcnt(vmcnt=0)
                    rocdl.s_barrier()
                    if tid == fx.Int32(0):
                        for g in range_constexpr(AG_ROWS):
                            if ls[g] < fx.Int32(M):
                                if const_expr(AG_SYNC == 1):
                                    C.store_i32_global_system_monotonic(
                                        agflag(ls[g]), epoch
                                    )
                                else:
                                    C.store_i32_global_agent_release(
                                        agflag(ls[g]), epoch
                                    )
                    j = j + fx.Int32(1)
            else:
                NRD_ = NWG - AG
                NT_ = (M + NRD_ - 1) // NRD_
                n = fx.Int32(0)
                while n < fx.Int32(NT_):
                    l = (bid - fx.Int32(AG)) + n * fx.Int32(NRD_)
                    if l < fx.Int32(M):
                        if tid == fx.Int32(0):
                            if const_expr(AG_SYNC == 1):
                                C.spin_until_ge_i32_system(agflag(l), epoch)
                            else:
                                C.spin_until_ge_i32_agent(agflag(l), epoch)
                                C.fence_agent_acquire()
                        rocdl.s_barrier()
                        if const_expr(AG_SYNC == 1):
                            C.fence_acquire(fx.rocdl.SyncScope.Workgroup)
                        row_body(l, n, None)
                    n = n + fx.Int32(1)
        elif const_expr(GS):
            GS_STRIDE = RSW * TNUM
            GS_ITER = (PART + GS_STRIDE - 1) // GS_STRIDE
            assert (GS_ITER + GS - 1) // GS <= min(GCNT_Q, 1023)
            if const_expr(DIAG not in (1, 5)):
                if (bid >= fx.Int32(RS_OFF)) & (bid < fx.Int32(RS_OFF + RSW)):
                    # copier: the reduce-scatter's pack layout over the owner parts, source = owner warp_id
                    gs_rb = bid - fx.Int32(RS_OFF)
                    gs_src = _buffer_load(tt_tab, warp_id, 1, fx.Int64)[0]
                    gs_on = warp_id != fx.Int32(RANK)
                    git = fx.Int32(GS_ITER if GSD else 0)
                    if const_expr(GSD):
                        GS_NC = (GS_ITER + GS - 1) // GS
                        GS_NIT = GS_NC * RSW
                        gs_base = (
                            fx.Int32(0)
                            if PM
                            else (own_ep - fx.Int32(1)) * fx.Int32(GS_NIT + RSW)
                        )
                        gaddr_ = faddr(
                            (fx.Int32(PGRAB_OFF + GB * 2) + pm_b)
                            if PM
                            else fx.Int32(GRAB_OFF + GB)
                        )
                        if tid == fx.Int32(0):
                            fx.ptr_store(
                                fx.Int32(C.atomic_add_agent_one_as(gaddr_, 1))
                                - gs_base,
                                sh + fx.Int64(0),
                            )
                        rocdl.s_waitcnt(lgkmcnt=0)
                        rocdl.s_barrier()
                        gi_ = fx.Int32(sh[fx.Int32(0)])
                        rocdl.s_barrier()
                        while gi_ < fx.Int32(GS_NIT):
                            gnx = fx.Int32(0)
                            if tid == fx.Int32(0):
                                gnx = (
                                    fx.Int32(C.atomic_add_agent_one_as(gaddr_, 1))
                                    - gs_base
                                )
                            gc_ = gi_ // fx.Int32(RSW)
                            gsl = gi_ - gc_ * fx.Int32(RSW)
                            if const_expr(OVL):
                                # the remote owners' reduce-scatter of this item's iterations is complete: below the
                                # threshold chunk their threshold counters, else their whole reduce-scatter
                                ov_hi = gc_ * fx.Int32(GS) + fx.Int32(GS - 1)
                                ov_hi = (
                                    (ov_hi < fx.Int32(GS_ITER - 1)).select(
                                        ov_hi, fx.Int32(GS_ITER - 1)
                                    )
                                ) // fx.Int32(RSD)
                                ov_w = (ov_hi >= fx.Int32(OV_THR)).select(
                                    fx.Int32(OCNT_OFF + GB * WORLD),
                                    fx.Int32(ATH_OFF + GB * WORLD),
                                )
                                if (tid < fx.Int32(WORLD_)) & (tid != fx.Int32(RANK)):
                                    C.spin_until_ge_i32_system(
                                        faddr(ov_w + tid), own_ep * fx.Int32(RSW)
                                    )
                                rocdl.s_barrier()
                            gj = fx.Int32(0)
                            while gj < fx.Int32(GS):
                                gitd = gc_ * fx.Int32(GS) + gj
                                gidx = (
                                    gsl * fx.Int32(TNUM)
                                    + lane
                                    + gitd * fx.Int32(GS_STRIDE)
                                )
                                gok = (
                                    (gidx < fx.Int32(PART))
                                    & gs_on
                                    & (gitd < fx.Int32(GS_ITER))
                                )
                                gv = _ld16(gs_src, gok.select(gidx, fx.Int32(0)))
                                if gok:
                                    _st16(gs_buf, warp_id * fx.Int32(PART) + gidx, gv)
                                gj = gj + fx.Int32(1)
                            rocdl.s_waitcnt(vmcnt=0)
                            rocdl.s_barrier()
                            if tid == fx.Int32(0):
                                C.atomic_add_agent_one_as(faddr(w_gcnt(gc_)), 1)
                                fx.ptr_store(gnx, sh + fx.Int64(0))
                            rocdl.s_waitcnt(lgkmcnt=0)
                            rocdl.s_barrier()
                            gi_ = fx.Int32(sh[fx.Int32(0)])
                            rocdl.s_barrier()
                    while git < fx.Int32(GS_ITER):
                        gidx = gs_rb * fx.Int32(TNUM) + lane + git * fx.Int32(GS_STRIDE)
                        gok = (gidx < fx.Int32(PART)) & gs_on
                        gv = _ld16(gs_src, gok.select(gidx, fx.Int32(0)))
                        if gok:
                            _st16(gs_buf, warp_id * fx.Int32(PART) + gidx, gv)
                        if (git % fx.Int32(GS) == fx.Int32(GS - 1)) | (
                            git == fx.Int32(GS_ITER - 1)
                        ):
                            # chunk git // GS of every remote part is in memory (uncached buffer: complete after vmcnt)
                            rocdl.s_waitcnt(vmcnt=0)
                            rocdl.s_barrier()
                            if tid == fx.Int32(0):
                                if const_expr(OWN == 2):
                                    C.atomic_add_agent_one_as(
                                        faddr(w_gcnt(git // fx.Int32(GS))), 1
                                    )
                                else:
                                    C.store_i32_global_system_monotonic(
                                        faddr(fx.Int32(GP_OFF + GB * OWN_RS) + gs_rb),
                                        own_ep * fx.Int32(1024)
                                        + git // fx.Int32(GS)
                                        + fx.Int32(1),
                                    )
                        git = git + fx.Int32(1)
                else:
                    gs_h = (bid < fx.Int32(RS_OFF)).select(bid, bid - fx.Int32(RSW))
                    GS_NT = (M + NH - 1) // NH
                    n = fx.Int32(0)
                    while n < fx.Int32(GS_NT):
                        l = gs_h + n * fx.Int32(NH)
                        if l < fx.Int32(M):
                            gs_o = (l + fx.Int32(RANK)) % fx.Int32(WORLD_)
                            if const_expr(GPF):
                                # the row's prefix and bank partials do not depend on the copy: issue them first
                                g_row = phys(l)
                                g_pre = [
                                    _buffer_load(
                                        pre_buf,
                                        g_row * fx.Int32(ROW_I32) + cols[k],
                                        ATOM_I32,
                                        fx.Int32,
                                    )
                                    for k in range_constexpr(APT)
                                ]
                                g_ob = [
                                    masked(
                                        k,
                                        f32x8(
                                            ws_rd,
                                            (g_row * fx.Int32(A_TOTAL) + atoms[k])
                                            * fx.Int32(ATOM),
                                        ),
                                    )
                                    for k in range_constexpr(APT)
                                ]
                                g_st2 = _buffer_load(
                                    ws_rd,
                                    fx.Int32(WS_ST) + g_row * fx.Int32(2),
                                    2,
                                    fx.Float32,
                                )
                            if gs_o != fx.Int32(RANK):
                                # every copier's progress covers the last pack of row l // WORLD of owner gs_o
                                gs_c = (
                                    (
                                        (l // fx.Int32(WORLD_) + fx.Int32(1))
                                        * fx.Int32(A_TOTAL)
                                        - fx.Int32(1)
                                    )
                                    // fx.Int32(GS_STRIDE)
                                ) // fx.Int32(GS)
                                if const_expr(OWN == 2):
                                    if tid == fx.Int32(0):
                                        if const_expr(GSD):
                                            # dynamic items: chunks finish out of order, check the row's first chunk too
                                            gs_c0 = (
                                                (l // fx.Int32(WORLD_))
                                                * fx.Int32(A_TOTAL)
                                                // fx.Int32(GS_STRIDE)
                                            ) // fx.Int32(GS)
                                            C.spin_until_ge_i32_system(
                                                faddr(w_gcnt(gs_c0)), ep_target(RSW)
                                            )
                                        C.spin_until_ge_i32_system(
                                            faddr(w_gcnt(gs_c)), ep_target(RSW)
                                        )
                                elif tid < fx.Int32(RSW):
                                    C.spin_until_ge_i32_system(
                                        faddr(fx.Int32(GP_OFF + GB * OWN_RS) + tid),
                                        own_ep * fx.Int32(1024) + gs_c + fx.Int32(1),
                                    )
                                rocdl.s_barrier()
                            if const_expr(GPF):
                                row_body(l, n, (g_pre, None), bp=(g_ob, g_st2))
                            else:
                                row_body(l, n, None)
                        n = n + fx.Int32(1)
        else:
            if const_expr(PRE_BANK):  # noqa: SIM102
                # turn 0 peeled: it consumes the loads issued before the waits
                if bid < fx.Int32(M):
                    row_body(bid, fx.Int32(0), pre)
            if const_expr(PF_S == 2):
                s_next = s_vec(bid)
                turn = fx.Int32(TURNS if DIAG in (1, 5, 6, 7) else 0)
                while turn < fx.Int32(TURNS):
                    row = bid + turn * fx.Int32(NWG)
                    s_cur = s_next
                    if row < fx.Int32(M):
                        s_next = row_body(row, turn, None, s_cur, row + fx.Int32(NWG))
                    turn = turn + fx.Int32(1)
            elif const_expr(PF_S):
                s_next = s_vec(bid)
                turn = fx.Int32(TURNS if DIAG in (1, 5, 6, 7) else 0)
                while turn < fx.Int32(TURNS):
                    row = bid + turn * fx.Int32(NWG)
                    s_cur = s_next
                    s_next = s_vec(row + fx.Int32(NWG))
                    if row < fx.Int32(M):
                        row_body(row, turn, None, s_cur)
                    turn = turn + fx.Int32(1)
            else:
                if const_expr(STAG):
                    t_go = C.memrealtime() + (
                        (bid // fx.Int32(WORLD_))
                        % fx.Int32(STAG_G)
                        * fx.Int32(100 * STAG)
                    ).to(fx.Int64)
                    while C.memrealtime() < t_go:
                        rocdl.s_sleep(2)
                if const_expr(P2W != NWG):
                    # workgroups bid >= p2_wgs skip the read phase
                    turn = (bid < fx.Int32(P2W)).select(
                        fx.Int32(TURNS2 if DIAG in (1, 5, 6, 7) else 0),
                        fx.Int32(TURNS2),
                    )
                    while turn < fx.Int32(TURNS2):
                        row = bid + turn * fx.Int32(P2W)
                        if row < fx.Int32(M):
                            row_body(row, turn, None)
                        turn = turn + fx.Int32(1)
                elif const_expr(P2D):
                    # dynamic rows: the first row is bid, every later one is grabbed from a local counter (the grab
                    # is issued before the row's loads and read after them, so its latency hides behind the row);
                    # the last workgroup to finish zeroes the counters for the next call on this rank (stream order)
                    p2_cnt = faddr(fx.Int32(P2D_OFF + GB * 2))
                    p2_done = faddr(fx.Int32(P2D_OFF + GB * 2 + 1))
                    turn = fx.Int32(0)
                    row = bid + fx.Int32(M if DIAG in (1, 5, 6, 7) else 0)
                    while row < fx.Int32(M):
                        p2_nx = fx.Int32(0)
                        if tid == fx.Int32(0):
                            p2_nx = fx.Int32(C.atomic_add_agent_one_as(p2_cnt, 1))
                        row_body(row, turn, None)
                        if tid == fx.Int32(0):
                            fx.ptr_store(p2_nx, sh + (turn % fx.Int32(2)).to(fx.Int64))
                        rocdl.s_waitcnt(lgkmcnt=0)
                        rocdl.s_barrier()
                        row = fx.Int32(sh[turn % fx.Int32(2)]) + fx.Int32(NWG)
                        turn = turn + fx.Int32(1)
                    if tid == fx.Int32(0):
                        p2_d = fx.Int32(C.atomic_add_agent_one_as(p2_done, 1))
                        if p2_d == fx.Int32(NWG - 1):
                            C.store_i32_global_system_monotonic(p2_cnt, fx.Int32(0))
                            C.store_i32_global_system_monotonic(p2_done, fx.Int32(0))
                else:
                    turn = fx.Int32(
                        TURNS if DIAG in (1, 5, 6, 7) else (1 if PRE_BANK else 0)
                    )
                    while turn < fx.Int32(TURNS):
                        row = bid + turn * fx.Int32(NWG)
                        if row < fx.Int32(M):
                            row_body(row, turn, None)
                        turn = turn + fx.Int32(1)

        if const_expr(TS):
            rocdl.s_waitcnt(vmcnt=0)
            rocdl.s_barrier()
        tstamp(4)

    @flyc.jit
    def launch(
        in_tab,
        tmp_tab,
        flag_tab,
        prefix_ptr,
        bank_ptr,
        cw_ptr,
        ow_ptr,
        out_ptr,
        pout_ptr,
        bank_stride_t: Int32,
        bank_stride_b: Int32,
        x_ptr,
        ws_ptr,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        fused_kernel(
            in_tab,
            tmp_tab,
            flag_tab,
            prefix_ptr,
            bank_ptr,
            cw_ptr,
            ow_ptr,
            out_ptr,
            pout_ptr,
            bank_stride_t,
            bank_stride_b,
            x_ptr,
            ws_ptr,
        ).launch(grid=(fx.Int64(NWG), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


_SCHED = {
    1: "max-ilp",
    2: "max-memory-clause",
    3: "iterative-ilp",
    4: "iterative-minreg",
    5: "iterative-maxocc",
}


def compile_hints(wpe=0, sched=0):
    """Scoped compile hints: waves_per_eu floor and the LLVM AMDGPU scheduler strategy; none = no context."""
    import contextlib

    from flydsl.compiler.kernel_function import CompilationContext

    hints = {}
    if int(wpe):
        hints["waves_per_eu"] = int(wpe)
    if int(sched):
        hints["llvm_options"] = {"amdgpu-sched-strategy": _SCHED[int(sched)]}
    return (
        CompilationContext.compile_hints(hints) if hints else contextlib.nullcontext()
    )


class FusedARAttnRes(FlyAR2Stage):
    def fused(
        self,
        inp,
        prefix,
        bank,
        cw,
        ow,
        out,
        pout,
        nwg,
        nwaves,
        eps=1e-6,
        out_eps=1e-6,
        knobs=None,
        wpe=0,
        sched=0,
        salt=0,
    ):
        """bank: [M, nvb, H] view (any row / block stride). One grid-barrier counter slot per NWG, so geometries
        can be interleaved (inside CUDA graphs too) without ever resetting a counter.

        ps_round is on unless knobs sets it to 0: without it the read scores the unrounded fp32 prefix + S, and at
        TP8 M 1024 nvb 8 (256 x 2) 11.2% of out is not correctly rounded (max error 0.036) against 0.018% (0.0156).
        """
        M, H = inp.shape
        n = inp.numel()
        assert n <= self.max_numel and M % self.world == 0
        kn = {k: int(v) for k, v in {"ps_round": 1, **(knobs or {})}.items() if int(v)}
        if kn.get("cpq") or kn.get("cpin"):
            pass  # in-kernel copy-in
        elif kn.get("cpown"):
            # only the other owners' rows: the peers' reduce-scatter never reads this rank's own rows here
            own = n // self.world
            lo, hi = self.rank * own, (self.rank + 1) * own
            if lo:
                self.inbuf[:lo].copy_(inp.view(-1)[:lo])
            if hi < n:
                self.inbuf[hi:n].copy_(inp.view(-1)[hi:n])
        else:
            self.inbuf[:n].copy_(inp.view(-1))
        # own=2/4 draw from their own slot space (their counters live in OWN_SLOTS-sized regions)
        slots = self.__dict__.setdefault(
            "_gslot_own" if int(kn.get("own", 0)) in (2, 4) else "_gslot", {}
        )
        # own=2's counters count arrivals of rs_wgs / helper workgroups: a slot per (nwg, rs_wgs)
        own_ = int(kn.get("own", 0))
        # (own 3 / 4 keep an epoch in SCNT instead of an arrival count: a slot of their own too)
        # counters advance by a fixed amount per call of the slot only if every call of it adds the same: rs_wgs
        # (reduce-scatter arrivals), nwg - rs_wgs (helpers), and for gs the per-chunk copier arrivals (chunks depend on
        # M and gs) and gsd's grab counter (items + rs_wgs per call); a slot that mixes them would wait forever
        gs_ = int(kn.get("gs", 0))
        rsd_ = int(kn.get("rsd", 0))
        # nwaves too: it sets the threads per source rank, hence the gs chunk count and the gsd / rsd item counts
        # (a 224x4 config sharing the slot of 224x8 computed a negative item from the 8-wave grab counter and wrote
        # out of bounds: runs/1130_050320_exact_crash52_d18)
        skey = (
            (
                f"own{own_}",
                int(nwg),
                int(nwaves),
                int(kn.get("rs_wgs", 0)) or int(nwg),
                gs_,
                int(M) if ((gs_ or rsd_) and not kn.get("pm")) else 0,
                int(kn.get("gsd", 0)),
                rsd_,
                int(kn.get("ovl", 0)),
                int(kn.get("pm", 0)),
            )
            if own_ >= 2
            else int(nwg)
        )
        if skey not in slots:
            assert len(slots) < (
                256 if int(kn.get("own", 0)) in (2, 4) else 64
            ), "grid-barrier slots exhausted"
            slots[skey] = len(slots)
        gb = slots[skey]
        key = (
            "fused",
            M,
            H,
            bank.shape[1],
            int(nwg),
            int(nwaves),
            tuple(sorted(kn.items())),
            int(wpe),
            int(sched),
            int(salt),
            float(eps),
            float(out_eps),
        )
        ws = out
        if kn.get("bpre"):
            # bpre workspace: [M, H] fp32 bank mix + [M, 2] fp32 (max, sum); grown, never shrunk
            need = M * H + 2 * M
            if kn.get("ws_uc"):
                # uncached device memory (local only, never exported): stores bypass L2
                if getattr(self, "_ws_uc", None) is None or self._ws_uc.numel() < need:
                    self._ws_uc = self.heap_flag.create_tensor((need,), torch.float32)
                ws = self._ws_uc
            else:
                if getattr(self, "_ws", None) is None or self._ws.numel() < need:
                    self._ws = torch.empty(need, dtype=torch.float32, device=inp.device)
                ws = self._ws
        args = (
            self.in_tab,
            self.tmp_tab,
            self.flag_tab,
            prefix,
            bank,
            cw,
            ow,
            out,
            pout,
            bank.stride(0),
            bank.stride(1),
            inp,
            ws,
            current_stream_arg(inp.device),
        )
        if (cf := self._launch.get(key)) is None:
            with compile_hints(wpe, sched):
                self._launch[key] = flyc.compile(
                    build(
                        M,
                        H,
                        bank.shape[1],
                        nwg,
                        nwaves,
                        self.rank,
                        eps,
                        out_eps,
                        self.world,
                        kn,
                        gb,
                        salt,
                    ),
                    *args,
                )
        else:
            cf(*args)
        return out, pout
