# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Soak test of the exact one-shot all-reduce (``OneShotAllReduce``) under a
production-like load, with a post-mortem of the inbox if it hangs.

Every visible GPU is used: ``n_gpu // tp`` TP groups run at the same time, as
the TP groups of a pipeline-parallel deployment do. Each rank drives its group's
engine with a random sequence of payloads (the same sequence on every rank of a
group), mixing eager calls and CUDA-graph replays, and checks every result bit
for bit against the fp32 rank-order sum. Around it run:

* GEMMs on a side stream, at a rate that differs per rank, so the ranks of a
  group reach each all-reduce at different times and with different numbers of
  free CUs;
* point-to-point traffic between paired groups (rank ``g*tp + l`` with rank
  ``(g^1)*tp + l``) on another stream, standing in for the PP send/recv.

``--link pcie`` builds the PCIe ladder and, at TP4/TP8, the ``finegrained``
inbox the PCIe policy picks, even on an xGMI host. ``--inbox`` pins the inbox
memory type, so ``--inbox finegrained uncached`` on a PCIe host compares the two
under the same load.

**Hangs.** The kernel spins on inbox slots that its peers write, so a push that
never lands hangs it for ever. Each rank keeps a bounded number of steps in
flight and polls them, so the host is never stuck inside a launch. When a step
does not complete within ``--hang-s``, the rank tells every other rank, and each
one copies its own inbox and per-block colours to the host twice, a second
apart, on a side stream. The parent then reads the dumps:

* a **lost write**: within one store instruction of a peer (one atom of one
  wave, 64 lanes x 16 B), some lanes landed and others still hold the
  sentinel, in a slot that did not change between the two snapshots. A wave
  issues all its pushes before it polls, so once any lane of the store has
  landed, the rest have been sent;
* which ranks the stuck slots are waiting on, when nothing landed from them;
* hung, yet every slot landed: the receiver does not see data that is in memory.

**Invariants.** Every ``--check-every`` steps all ranks drain and meet. Each
block's colour must then be equal on every rank of a group, and the two inbox
buffers the next rounds read must hold only the sentinel. A push that lands
after its slot was re-armed shows up here before it can cause a hang.

``--inject stall`` checks the post-mortem itself: one rank stops calling the
all-reduce halfway through, so its peers hang, and the run passes only if the
hang is caught and pinned on that rank.

    python3 op_tests/multigpu_tests/test_flydsl_one_shot_allreduce_soak.py \\
        --inbox finegrained uncached --steps 2000000 --hang-s 60
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
import time
import traceback

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch

import aiter
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark

SUPPORTED_GFX = ("gfx942", "gfx950")
# Links with a one-shot ladder, per arch. gfx942 has no PCIe-only device.
LINKS_FOR = {"gfx942": ("xgmi",), "gfx950": ("xgmi", "pcie")}

SENTINEL = 0xFFFF
# Lanes per wave, and bytes per lane per atom: one push is one 16 B store.
WAVE = 64
LANE_BYTES = 16

# Rows per graph-captured call, the decode buckets a server captures.
GRAPH_ROWS = (1, 2, 4, 8, 16, 24, 32)
# Calls captured in each graph.
GRAPH_INNER = 4
# Share of steps that replay a graph rather than make one eager call.
GRAPH_FRAC = 0.5
# Steps a rank may have in flight before it waits for the oldest.
MAX_INFLIGHT = 16
# Point-to-point exchange every this many steps, and its size.
P2P_EVERY = 8
P2P_BYTES = 1 << 20
# Side of the square bf16 GEMMs queued on the side stream.
GEMM_DIM = 2048
# Seconds to wait for a rank's JIT build and graph capture, on top of the soak.
SETUP_S = 900


# ---------------------------------------------------------------------------
# Inbox post-mortem (host only, numpy)
# ---------------------------------------------------------------------------


def _unit_states(inbox: np.ndarray, rung: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(full, empty)`` per 16 B unit, shaped
    ``[buffer, block, src, atom, wave, lane]``.

    The inbox is ``[3][grid][world][atoms][block][16 B]``. A unit is full when
    none of its half-words is the sentinel and empty when all are; a unit that
    is neither was torn.
    """
    half = inbox.view(np.uint16).reshape(
        3,
        rung["grid"],
        rung["world"],
        rung["atoms"],
        rung["block"] // WAVE,
        WAVE,
        LANE_BYTES // 2,
    )
    sent = half == SENTINEL
    return ~sent.any(-1), sent.all(-1)


def _chunk_anomalies(full, empty, rank: int) -> np.ndarray:
    """Indices ``(buffer, block, src, atom, wave)`` of every store instruction
    that landed only in part: some lanes full and some empty, or any lane torn.
    The rank's own slot is never written, so it is left out."""
    torn = ~(full | empty)
    mixed = (full.any(-1) & empty.any(-1)) | torn.any(-1)
    mixed[:, :, rank] = False
    return np.argwhere(mixed)


def analyze(dumps: list[dict], tp: int) -> tuple[str, list[str]]:
    """``(verdict, detail lines)`` for the dumps of a hung run.

    *dumps* holds one entry per rank that dumped: its metadata and, per rung,
    two snapshots of the colours and the inbox.
    """
    lines = []
    lost = []
    waits = collections.Counter()
    for d in sorted(dumps, key=lambda d: d["rank"]):
        r, lrank = d["rank"], d["lrank"]
        lines.append(
            f"rank {r} (group {d['group']} rank {lrank}): {d['reason']} at step "
            f"{d['step']}"
        )
        for i, rung in enumerate(d["rungs"]):
            s0, s1 = d["snaps"][0][i], d["snaps"][1][i]
            f0, e0 = _unit_states(s0["inbox"], rung)
            f1, e1 = _unit_states(s1["inbox"], rung)
            stable = (f0 == f1) & (e0 == e1)
            stable_chunk = stable.all(-1)
            for idx in _chunk_anomalies(f1, e1, lrank):
                if not stable_chunk[tuple(idx)]:
                    continue
                buf, blk, src, atom, wave = (int(x) for x in idx)
                n_full = int(f1[buf, blk, src, atom, wave].sum())
                lost.append(
                    f"rank {r} rung {rung['cfg']} buffer {buf} block {blk} "
                    f"from group rank {src} atom {atom} wave {wave}: "
                    f"{n_full}/{WAVE} lanes landed"
                )
            colours = s1["colors"]
            lines.append(f"  rung {rung['cfg']} colours {colours.tolist()}")
            # The buffer a stuck block polls: its colour, or the one before if
            # its first wave already finished and stored the next colour. A
            # source counts as awaited only where another source has landed in
            # the same buffer, i.e. a round is under way there: a block the
            # hung call did not launch has nothing from anyone.
            peers = [s for s in range(rung["world"]) if s != lrank]
            for blk in range(rung["grid"]):
                c = int(colours[blk])
                for buf in (c % 3, (c - 1) % 3):
                    gone = [
                        s
                        for s in peers
                        if e1[buf, blk, s].all() and stable[buf, blk, s].all()
                    ]
                    if gone and any(f1[buf, blk, s].all() for s in peers):
                        for s in gone:
                            waits[(d["group"], s)] += 1
    if lost:
        return (
            f"LOST WRITE: {len(lost)} store(s) landed in part; first: {lost[0]}",
            lines + lost[:20],
        )
    if waits:
        (group, src), _ = waits.most_common(1)[0]
        who = ", ".join(
            f"group {g} rank {s}: {n} slots" for (g, s), n in waits.most_common(4)
        )
        return (
            f"WAITING: nothing landed from group {group} rank {src} ({who})",
            lines,
        )
    return (
        "HUNG WITH EVERY SLOT LANDED: the receivers do not see data that is in "
        "memory",
        lines,
    )


def _analyze_self_check() -> None:
    """The post-mortem classifies a synthetic lost write and a missing peer."""
    rung = {"cfg": "synthetic", "grid": 2, "world": 4, "atoms": 1, "block": 128}
    nbytes = 3 * 2 * 4 * 1 * 128 * LANE_BYTES

    def dump(inbox, colours):
        snap = [{"colors": np.array(colours, np.int32), "inbox": inbox}]
        return {
            "rank": 0,
            "lrank": 0,
            "group": 0,
            "reason": "hang",
            "step": 0,
            "rungs": [rung],
            "snaps": [snap, snap],
        }

    base = np.full(nbytes, 0xFF, np.uint8)
    view = base.reshape(3, 2, 4, 1, 128, LANE_BYTES)
    # Block 0 polls buffer 1: ranks 1 and 2 landed, rank 3 landed in lanes 0-9
    # of wave 1 only.
    view[1, 0, 1:3] = 1
    view[1, 0, 3, 0, 64:74] = 1
    verdict, _ = analyze([dump(base.copy(), [1, 1])], 4)
    assert verdict.startswith("LOST WRITE"), verdict
    # Rank 3 sent nothing at all.
    view[1, 0, 3] = 0xFF
    verdict, _ = analyze([dump(base.copy(), [1, 1])], 4)
    assert verdict.startswith("WAITING") and "rank 3" in verdict, verdict


# ---------------------------------------------------------------------------
# Rank process
# ---------------------------------------------------------------------------


class _DevBytes:
    """A raw device allocation as a ``__cuda_array_interface__`` byte array."""

    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {
            "shape": (n,),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
            "stream": None,
        }


class _Rank:
    def __init__(self, rank, cfg, shared):
        self.rank = rank
        self.cfg = cfg
        self.tp = cfg["tp"]
        self.world = cfg["world"]
        self.group, self.lrank = divmod(rank, self.tp)
        self.dump_evt, self.arrived = shared
        self.out_dir = cfg["out_dir"]
        self.step = 0
        self.gen = 0

    # -- setup ---------------------------------------------------------------

    def setup(self):
        import torch.distributed as dist

        from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduce

        torch.cuda.set_device(self.rank)
        dev = self.dev = torch.device("cuda", self.rank)
        dist.init_process_group(
            "cpu:gloo,cuda:nccl",
            init_method=self.cfg["init_method"],
            world_size=self.world,
            rank=self.rank,
        )
        groups = [
            dist.new_group(list(range(g * self.tp, (g + 1) * self.tp)), backend="gloo")
            for g in range(self.world // self.tp)
        ]
        self.tp_group = groups[self.group]
        self.eng = OneShotAllReduce(
            group=self.tp_group,
            device=dev,
            rank=self.lrank,
            world_size=self.tp,
            link=self.cfg["link"],
            inbox_memory=self.cfg["inbox"],
            max_bytes=1 << 30,
        )
        self.eng.preload()
        self.rungs = []
        for cfg_key, (st, spec) in self.eng._by_cfg.items():
            colors = st.colors_ptr() if hasattr(st, "colors_ptr") else st._colors
            self.rungs.append(
                {
                    "cfg": str(cfg_key),
                    "grid": int(spec["grid"]),
                    "world": self.tp,
                    "atoms": int(spec["atoms"]),
                    "block": int(spec["block"]),
                    "inbox_ptr": int(st._buf_ptr),
                    "inbox_bytes": int(spec["data_bytes"]),
                    "colors_ptr": int(colors),
                }
            )
        # Pinned host copies and the stream that fills them, made up front: a
        # dump runs while the compute stream is wedged.
        self.dump_stream = torch.cuda.Stream(device=dev)
        self.host = [
            (
                torch.empty(r["grid"] * 4, dtype=torch.uint8, pin_memory=True),
                torch.empty(r["inbox_bytes"], dtype=torch.uint8, pin_memory=True),
            )
            for r in self.rungs
        ]

        hidden = self.cfg["hidden"]
        max_rows = max(1, self.cfg["max_kb"] * 1024 // (hidden * 2))
        self.rows = list(range(1, max_rows + 1))
        # Two inputs per row count, used alternately, so a call that writes
        # nothing leaves the other input's result behind and fails the check.
        self.data = {}
        for m in self.rows:
            for v in range(2):
                gen = torch.Generator().manual_seed(m * 7919 + v)
                parts = [
                    (torch.randn(m, hidden, generator=gen) * (r + 1)).to(torch.bfloat16)
                    for r in range(self.tp)
                ]
                acc = parts[0].float()
                for p in parts[1:]:
                    acc = acc + p.float()
                self.data[(m, v)] = (
                    parts[self.lrank].to(dev),
                    torch.empty(m, hidden, dtype=torch.bfloat16, device=dev),
                    acc.to(torch.bfloat16).to(dev).view(torch.int16),
                )
        self.bad = torch.zeros((), dtype=torch.int64, device=dev)

        self.graphs = {}
        for m in (m for m in GRAPH_ROWS if m in self.rows):
            self._call(m, 0)
            torch.cuda.synchronize()
            dist.barrier(group=self.tp_group)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for j in range(GRAPH_INNER):
                    self._call(m, j % 2)
            self.graphs[m] = g
        torch.cuda.synchronize()
        self.bad.zero_()
        dist.barrier()

        self.side = torch.cuda.Stream(device=dev)
        self.p2p = torch.cuda.Stream(device=dev)
        # Decode-sized: a 4096^3 GEMM holds every CU for long enough to throttle
        # the soak to a tenth of its call rate.
        self.gemm = torch.randn(GEMM_DIM, GEMM_DIM, dtype=torch.bfloat16, device=dev)
        self.p2p_buf = torch.zeros(P2P_BYTES // 2, dtype=torch.bfloat16, device=dev)
        n_groups = self.world // self.tp
        pg = self.group ^ 1
        self.partner = pg * self.tp + self.lrank if pg < n_groups else None
        # Unequal load: the GEMM rate runs from half to 1.5x --pressure across
        # the ranks of a group.
        spread = 0.5 + (self.lrank / max(1, self.tp - 1))
        self.pressure = self.cfg["pressure"] * spread

    def _call(self, m, v):
        inp, out, ref = self.data[(m, v)]
        out.fill_(float("nan"))
        self.eng.allreduce(inp, out)
        self.bad.add_((out.view(torch.int16) != ref).sum())

    # -- waiting and dumping ---------------------------------------------------

    def _wait(self, ev, what):
        deadline = time.monotonic() + self.cfg["hang_s"]
        while not ev.query():
            if self.dump_evt.is_set():
                self._dump(f"peer reported a hang (this rank waiting on {what})")
            if time.monotonic() > deadline:
                self.dump_evt.set()
                self._dump(f"hang: {what} did not complete in {self.cfg['hang_s']} s")
            time.sleep(1e-4)

    def _barrier(self, what):
        """All ranks meet, without a collective a hung peer could block."""
        self.gen += 1
        self.arrived[self.rank] = self.gen
        deadline = time.monotonic() + self.cfg["hang_s"]
        while min(self.arrived[:]) < self.gen:
            if self.dump_evt.is_set():
                self._dump(f"peer reported a hang (this rank in {what})")
            if time.monotonic() > deadline:
                self.dump_evt.set()
                self._dump(f"hang: a rank did not reach {what}")
            time.sleep(1e-4)

    def _snapshot(self, timeout_s=20.0):
        """Every rung's colours and inbox, copied on the dump stream."""
        with torch.cuda.stream(self.dump_stream):
            for r, (hc, hi) in zip(self.rungs, self.host):
                for host, ptr, n in (
                    (hc, r["colors_ptr"], r["grid"] * 4),
                    (hi, r["inbox_ptr"], r["inbox_bytes"]),
                ):
                    src = torch.as_tensor(_DevBytes(ptr, n), device=self.dev)
                    host.copy_(src, non_blocking=True)
        ev = self.dump_stream.record_event()
        deadline = time.monotonic() + timeout_s
        while not ev.query():
            if time.monotonic() > deadline:
                return None
            time.sleep(1e-3)
        return [
            {"colors": hc.numpy().view(np.int32).copy(), "inbox": hi.numpy().copy()}
            for hc, hi in self.host
        ]

    def _dump(self, reason):
        snaps = []
        for i in range(2):
            if i:
                time.sleep(1.0)
            snaps.append(self._snapshot())
        meta = {
            "rank": self.rank,
            "group": self.group,
            "lrank": self.lrank,
            "reason": reason,
            "step": self.step,
            "rungs": [
                {k: v for k, v in r.items() if not k.endswith("_ptr")}
                for r in self.rungs
            ],
            "snapshot_ok": [s is not None for s in snaps],
        }
        arrays = {}
        for s, snap in enumerate(snaps):
            for i, rung in enumerate(snap or []):
                arrays[f"s{s}_r{i}_colors"] = rung["colors"]
                arrays[f"s{s}_r{i}_inbox"] = rung["inbox"]
        np.savez_compressed(
            os.path.join(self.out_dir, f"dump_rank{self.rank}.npz"), **arrays
        )
        self._result({"hang": True, **meta})
        os._exit(0)

    def _result(self, res):
        path = os.path.join(self.out_dir, f"result_rank{self.rank}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(res, f)
        os.replace(path + ".tmp", path)

    # -- invariants --------------------------------------------------------------

    def _check_invariants(self):
        """Drain, meet, and check the inbox and the colours; returns the
        violations found on this rank."""
        import torch.distributed as dist

        self._wait(torch.cuda.current_stream().record_event(), "drain")
        self._wait(self.side.record_event(), "side-stream GEMMs")
        self._wait(self.p2p.record_event(), "point-to-point")
        self._barrier("the invariant check")
        snap = self._snapshot()
        # Meet again before anyone pushes the next round into an inbox that a
        # peer is still copying.
        self._barrier("the end of the invariant check")
        fails = []
        colours = []
        for rung, s in zip(self.rungs, snap):
            col = s["colors"]
            colours.append(col.tolist())
            inbox = s["inbox"].reshape(3, rung["grid"], -1)
            for blk in range(rung["grid"]):
                c = int(col[blk])
                for buf in (c % 3, (c + 1) % 3):
                    n = int((inbox[buf, blk] != 0xFF).sum())
                    if n:
                        fails.append(
                            f"rank {self.rank} rung {rung['cfg']} block {blk}: "
                            f"buffer {buf} holds {n} non-sentinel bytes at step "
                            f"{self.step}, colour {c} (a push landed after its "
                            "re-arm)"
                        )
        everyone = [None] * self.tp
        dist.all_gather_object(everyone, colours, group=self.tp_group)
        if self.lrank == 0 and any(c != everyone[0] for c in everyone):
            fails.append(
                f"group {self.group}: colours differ across ranks at step "
                f"{self.step}: {everyone}"
            )
        return fails

    # -- the soak ------------------------------------------------------------------

    def run(self):
        import torch.distributed as dist

        cfg = self.cfg
        rng = random.Random(1234 + self.group)  # same sequence in a group
        jitter = random.Random(self.rank)  # this rank's own noise
        graph_rows = sorted(self.graphs)
        stall_rank = (0, self.tp - 1) if cfg["inject"] == "stall" else None
        inflight = collections.deque()
        side_ev = p2p_ev = None
        calls = 0
        fails = []
        t0 = time.monotonic()
        for self.step in range(cfg["steps"]):
            if stall_rank == (self.group, self.lrank) and self.step == cfg["steps"] // 2:
                # Stop calling the all-reduce, but stay alive to dump.
                while True:
                    self._wait(torch.cuda.current_stream().record_event(), "stall")
                    if self.dump_evt.wait(timeout=1.0):
                        self._dump("injected stall: stopped calling the all-reduce")
            if self.pressure and jitter.random() < self.pressure:
                if side_ev is None or side_ev.query():
                    with torch.cuda.stream(self.side):
                        for _ in range(jitter.randint(1, 3)):
                            self.gemm = (self.gemm @ self.gemm) * 1e-3
                    side_ev = self.side.record_event()
            if self.partner is not None and self.step % P2P_EVERY == 0:
                if p2p_ev is not None:
                    self._wait(p2p_ev, "point-to-point")
                with torch.cuda.stream(self.p2p):
                    ops = [
                        dist.P2POp(dist.isend, self.p2p_buf, self.partner),
                        dist.P2POp(dist.irecv, self.p2p_buf, self.partner),
                    ]
                    for work in dist.batch_isend_irecv(ops):
                        work.wait()
                p2p_ev = self.p2p.record_event()
            if jitter.random() < 0.01:
                time.sleep(jitter.random() * 200e-6)
            if graph_rows and rng.random() < GRAPH_FRAC:
                self.graphs[graph_rows[rng.randrange(len(graph_rows))]].replay()
                calls += GRAPH_INNER
            else:
                self._call(self.rows[rng.randrange(len(self.rows))], self.step % 2)
                calls += 1
            inflight.append(torch.cuda.current_stream().record_event())
            if len(inflight) > MAX_INFLIGHT:
                self._wait(inflight.popleft(), "an all-reduce step")
            if self.step % cfg["check_every"] == cfg["check_every"] - 1:
                inflight.clear()
                fails += self._check_invariants()
        inflight.clear()
        fails += self._check_invariants()
        elapsed = time.monotonic() - t0
        self._result(
            {
                "hang": False,
                "rank": self.rank,
                "calls": calls,
                "seconds": elapsed,
                "mismatches": int(self.bad.item()),
                "invariant_failures": fails[:20],
                "n_invariant_failures": len(fails),
            }
        )
        dist.barrier()
        self.eng.close()
        dist.destroy_process_group()


def _rank_main(rank, cfg, shared):
    try:
        r = _Rank(rank, cfg, shared)
        r.setup()
        r.run()
    except BaseException:  # noqa: BLE001
        path = os.path.join(cfg["out_dir"], f"result_rank{rank}.json")
        with open(path, "w") as f:
            json.dump({"rank": rank, "error": traceback.format_exc()}, f)
        os._exit(1)


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def _load_dump(out_dir, res) -> dict:
    arrays = np.load(os.path.join(out_dir, f"dump_rank{res['rank']}.npz"))
    snaps = []
    for s in range(2):
        snap = []
        for i in range(len(res["rungs"])):
            snap.append(
                {
                    "colors": arrays[f"s{s}_r{i}_colors"],
                    "inbox": arrays[f"s{s}_r{i}_inbox"],
                }
            )
        snaps.append(snap)
    return {**res, "snaps": snaps}


def _spawn(cfg) -> list[dict]:
    """Every rank of one configuration; returns the per-rank results."""
    ctx = mp.get_context("spawn")
    shared = (ctx.Event(), ctx.Array("q", cfg["world"], lock=False))
    procs = [
        ctx.Process(target=_rank_main, args=(r, cfg, shared))
        for r in range(cfg["world"])
    ]
    for p in procs:
        p.start()
    deadline = time.monotonic() + cfg["timeout"]
    hang_seen = None
    while any(p.is_alive() for p in procs):
        now = time.monotonic()
        if shared[0].is_set() and hang_seen is None:
            hang_seen = now
        # After a hang every rank dumps (two snapshots, a second apart); give
        # them time, then stop whatever is left.
        if now > deadline or (hang_seen is not None and now - hang_seen > 120):
            break
        time.sleep(0.5)
    for p in procs:
        if p.is_alive():
            p.kill()
        p.join()
    results = []
    for r in range(cfg["world"]):
        path = os.path.join(cfg["out_dir"], f"result_rank{r}.json")
        if os.path.exists(path):
            with open(path) as f:
                results.append(json.load(f))
        else:
            results.append({"rank": r, "error": "no result (killed or timed out)"})
    return results


@benchmark()
def test_one_shot_allreduce_soak(link, inbox, tp, hidden, pressure, inject, steps):
    n_gpu = torch.cuda.device_count()
    world = n_gpu // tp * tp
    root = _ARGS.dump_dir or tempfile.mkdtemp(prefix="oneshot_soak_")
    out_dir = os.path.join(root, f"{link}_{inbox}_tp{tp}_h{hidden}_p{pressure}_{inject}")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    cfg = {
        "link": link,
        "inbox": inbox,
        "tp": tp,
        "world": world,
        "hidden": hidden,
        "pressure": pressure,
        "inject": inject,
        "steps": steps,
        "max_kb": _ARGS.max_kb,
        "hang_s": _ARGS.hang_s,
        "check_every": _ARGS.check_every,
        "timeout": SETUP_S + _ARGS.timeout,
        "out_dir": out_dir,
        "init_method": get_distributed_init_method(get_ip(), get_open_port()),
    }
    results = _spawn(cfg)
    errors = [r for r in results if "error" in r]
    hung = [r for r in results if r.get("hang")]
    done = [r for r in results if r.get("hang") is False]
    verdict, detail = "", []
    if hung:
        dumps = [_load_dump(out_dir, r) for r in hung if all(r["snapshot_ok"])]
        verdict, detail = analyze(dumps, tp) if dumps else ("no snapshot", [])
    fails = []
    if errors and not hung:
        fails += [f"rank {r['rank']}: {r['error']}" for r in errors]
    if inject == "stall":
        # The post-mortem must catch the hang and blame the stalled rank.
        if not verdict.startswith("WAITING: nothing landed from group 0 rank "
                                  f"{tp - 1}"):
            fails.append(f"injected stall not diagnosed: {verdict or 'no hang'}")
    else:
        if hung:
            fails.append(f"hang: {verdict}")
        for r in done:
            if r["mismatches"]:
                fails.append(f"rank {r['rank']}: {r['mismatches']} bf16 lanes wrong")
            fails += r["invariant_failures"]
    if detail and (fails or inject != "stall"):
        aiter.logger.info("post-mortem (%s):\n  %s", out_dir, "\n  ".join(detail))
    if fails:
        _FAILURES.append(f"{link}/{inbox}/tp{tp}/{inject}: " + "; ".join(fails[:5]))
        aiter.logger.error("dumps kept in %s", out_dir)
    elif not _ARGS.dump_dir:
        shutil.rmtree(root, ignore_errors=True)
    calls = sum(r["calls"] for r in done[: 1])
    secs = max((r["seconds"] for r in done), default=float("nan"))
    return {
        "gfx": get_gfx_runtime(),
        "groups": world // tp,
        "calls/group": calls,
        "us/call": secs / calls * 1e6 if calls else float("nan"),
        "mismatches": sum(r.get("mismatches", 0) for r in done),
        "invariant fails": sum(r.get("n_invariant_failures", 0) for r in done),
        "hang": bool(hung),
        "verdict": verdict,
        "pass": not fails,
    }


_ARGS = None
_FAILURES: list[str] = []


def main():
    global _ARGS
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning("OneShotAllReduce unsupported on %s; skipping", gfx)
        return
    n_gpu = torch.cuda.device_count()

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "--link",
        nargs="*",
        choices=("xgmi", "pcie"),
        default=list(LINKS_FOR[gfx]),
        help="Ladder (and auto inbox) to build, whatever the host's link.\n"
        "Default: every link this arch has a ladder for.",
    )
    parser.add_argument(
        "--inbox",
        nargs="*",
        choices=("auto", "finegrained", "uncached"),
        default=["auto"],
        help="Inbox memory type. auto is what the policy picks for the link.",
    )
    parser.add_argument("--tp", type=int, nargs="*", default=[4])
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="*",
        default=[8192],
        help="Row width in bf16; payloads are 1..max-kb of whole rows.",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        nargs="*",
        default=[0.2],
        help="Mean share of steps that queue side-stream GEMMs (per-rank\n"
        "rate from 0.5x to 1.5x of it).",
    )
    parser.add_argument(
        "--inject",
        nargs="*",
        choices=("none", "stall"),
        default=["none", "stall"],
        help="stall: one rank stops calling, to check the post-mortem.",
    )
    parser.add_argument("--steps", type=int, nargs="*", default=[20000])
    parser.add_argument("--max-kb", type=int, default=512)
    parser.add_argument("--hang-s", type=float, default=30.0)
    parser.add_argument("--check-every", type=int, default=5000)
    parser.add_argument(
        "--timeout", type=float, default=1800.0, help="Soak budget per row, seconds."
    )
    parser.add_argument(
        "--dump-dir", default=None, help="Keep every run's dumps under this dir."
    )
    _ARGS = parser.parse_args()

    _analyze_self_check()
    rows = []
    for link, inbox, tp, hidden, pressure, inject, steps in itertools.product(
        _ARGS.link,
        _ARGS.inbox,
        _ARGS.tp,
        _ARGS.hidden,
        _ARGS.pressure,
        _ARGS.inject,
        _ARGS.steps,
    ):
        if tp not in (2, 4, 8) or n_gpu < tp:
            aiter.logger.warning("tp=%d needs %d GPUs, %d visible; skipping", tp, tp, n_gpu)
            continue
        if inject == "stall" and inbox != _ARGS.inbox[0]:
            continue  # the self-check needs one inbox type, not every one
        rows.append(
            test_one_shot_allreduce_soak(
                link, inbox, tp, hidden, pressure, inject, steps
            )
        )
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "one-shot all-reduce soak summary (markdown):\n%s", df.to_markdown(index=False)
    )
    if _FAILURES:
        raise SystemExit(
            f"{len(_FAILURES)} soak check(s) failed:\n  " + "\n  ".join(_FAILURES)
        )


if __name__ == "__main__":
    main()
