"""Search-tune the prefill AttnRes mesh epilogue (SILOTIGER-1278), TP8 on one node.

The kernel is ``MeshAttnResEpilogue``: AttnRes in the epilogue of the FlyDSL INT4
mesh all-reduce (aiter/ops/flydsl/kernels/comm/quick_allreduce_attn_res.py), driven
through ``FlyQuickAllReduceAttnRes`` (attnres_mesh.py, copied unchanged from
~/work_1278/mesh, the facade the TP8 prefill harness pf_mini2.py ARM=fused uses).

Every compile, check and timing is a TP8 collective, so the backend is eight
persistent rank processes, spawned once. Rank 0 runs aiter.utility.tuning_search
and broadcasts each backend call (compile / check / measure) to the other seven
over gloo; all eight execute it in lockstep and rank 0 gathers the results.

Correctness gate (before any timing), per problem (the tuned M plus edge M):
  * outputs NaN-poisoned before the call, sentinel rows past M must survive,
    the bank (an input) must be unchanged;
  * all-reduce: the config's own all-reduce (a call with prefix_in = 0) against
    the exact fp32 sum of the eight partials, no worse than the baseline's
    codec error (x1.02 rel-L2, x1.5 max-abs), identical on every rank;
  * prefix_out bit-exact vs bf16(bf16(ar) + prefix_in);
  * out: bit-identical to the gated baseline's out (same ar), or else the
    1278 ensemble gate (refens.py: no worse than the worst of six legal fp32
    reassociations, slack 1.25; vault SILOTIGER-1278/gfx950.md section 2);
  * every rank's out identical.

Timing: CUDA graphs of ``inner`` back-to-back fused calls (one footprint is
~0.7 GB at M=4096, above L2 + MALL, so a call never finds the previous call's
data cached), one un-timed sync replay of a single call before each timed
replay so ranks enter the bracket aligned, slowest rank per sample, reps of
all configs of a batch interleaved in a fresh shuffled order per rep. Every
batch also carries two A/A arms: the baseline again (same graph) and a salted
recompiled copy of the baseline (own binary), logged to aa_log.jsonl.

Modes: tune (hill climbing round), ab (final paired A/B of named configs vs
the baseline with A/A arms), planted (planted-fault test of the gate).
"""

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))

WORLD = 8
H = 7168
NVB = 8
NB = NVB + 1
EPS = 1e-6
SEPS = 1e-6
SLACK = 1.25
SENT_ROWS = 16
SENT_VAL = 12345.0  # bf16-exact sentinel the kernel never writes

KNOBS = (
    "super_tile",
    "grid_cap",
    "block",
    "reread",
    "inbox_memory",
    "batch_publishes",
    "pf_rs",
    "pf_ag",
    "stash_rows",
    "lazy_ag",
    "fuse_norm",
    "early_prefix",
    "xpose_chunk",
    "stash_dma",
    "rs_ahead",
    "pipe_rows",
    "pre_ld",
    "late_pout",
    "late_out",
    "helpers",
    "pf_stash",
    "help_bal",
    "helper_pf",
    "park_ag",
    "help_pair",
    "touch_next",
    "touch_wait",
    "sched",
    "sbias",
    "mclause",
    "relax",
    "lopt",
    "ld_first",
)
# Round-4 epilogue knobs (default 0 = off) and the facade name they go to.
EPI_KNOBS = (
    "pf_rs",
    "pf_ag",
    "stash_rows",
    "lazy_ag",
    "fuse_norm",
    "early_prefix",
    "xpose_chunk",
    "stash_dma",
    "rs_ahead",
    "pipe_rows",
    "pre_ld",
    "late_pout",
    "late_out",
    "helpers",
    "pf_stash",
    "help_bal",
    "helper_pf",
    "park_ag",
    "help_pair",
    "touch_next",
    "touch_wait",
    "sched",
    "sbias",
    "mclause",
    "relax",
    "lopt",
    "ld_first",
)
GRIDS_R4 = (128, 160, 192, 224, 256)
PF_ROWS = tuple(range(9))
GRIDS = (32, 64, 96, 128, 160, 192, 224, 256)
# pf_mini2.py ARM=fused (the prefill e2e harness): super_tile pinned to 1,
# reread on, everything else the facade's default (block 896 = widest native
# row, grid = 1 WG/CU = 256, inbox "auto" = uncached on xGMI).
BASELINE = {
    "super_tile": 1,
    "grid_cap": 256,
    "block": 896,
    "reread": True,
    "inbox_memory": "uncached",
}
# The shipped policy with no pins: fused_mesh_st_ladder(gfx950, xgmi, 8, 7168)
# = ST 8 / grid cap 256; batch_publishes = has_release_fence("uncached") = False.
LADDER_DEFAULT = {
    "super_tile": 8,
    "grid_cap": 256,
    "block": 896,
    "reread": True,
    "inbox_memory": "uncached",
    "batch_publishes": False,
}
SRC_FILES = (
    "aiter/ops/flydsl/kernels/comm/quick_allreduce_attn_res.py",
    "aiter/ops/flydsl/kernels/comm/quick_allreduce_mesh.py",
    "aiter/ops/flydsl/kernels/comm/quick_allreduce_fusions.py",
    "aiter/ops/flydsl/kernels/comm/quick_allreduce_codec.py",
    "aiter/ops/flydsl/kernels/comm/one_shot_allreduce_attn_res.py",
    "aiter/ops/flydsl/kernels/comm/transport.py",
    "aiter/ops/flydsl/quick_allreduce.py",
    "aiter/ops/flydsl/allreduce_policy.py",
    "op_tests/tune_mesh_attn_res/attnres_mesh.py",
    "op_tests/tune_mesh_attn_res/tune_mesh_attn_res.py",
)


def src_id():
    h = hashlib.sha1()
    for f in SRC_FILES:
        with open(os.path.join(TREE, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read())
    return h.hexdigest()[:16]


def cfg_key(cfg):
    c = {k: cfg[k] for k in KNOBS if k in cfg}
    if c.get("super_tile", 1) == 1:
        c.pop("batch_publishes", None)
    for k in EPI_KNOBS:  # off = the round-1 build, same key
        if not int(c.get(k, 0)) or (k == "xpose_chunk" and int(c[k]) == 6):
            c.pop(k, None)
    tag = ",".join(f"{k}={c[k]}" for k in KNOBS if k in c)
    if cfg.get("_salt"):
        tag += f",salt={cfg['_salt']}"
    if cfg.get("_nvb"):
        tag += f",nvb={cfg['_nvb']}"
    if cfg.get("_nonorm"):
        tag += ",nonorm"
    return tag


# ----------------------------------------------------------------- worker side
class Worker:
    """State of one rank: problems, engines (one facade per config), graphs."""

    def __init__(self, rank, run_dir, max_engines):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.rank = rank
        self.run_dir = run_dir
        self.max_engines = max_engines
        self.dev = torch.device(f"cuda:{rank}")
        self.group = dist.group.WORLD
        self.problems = {}
        self.engines = {}  # key -> (facade, cfg)
        self.graphs = {}  # (key, M) -> (g1, gI, inner)
        self.lru = []
        self.base_out = {}  # rank 0: M -> (ar, out) of the gated baseline
        self.refs = {}  # rank 0: (M, ar hash) -> (ref64, member stats)
        self.isa_dir = os.environ.get("FLYDSL_DUMP_DIR", "")
        sys.path.insert(0, HERE)
        import refens

        self.refens = refens

    # -- problems ---------------------------------------------------------
    def setup(self, Ms):
        torch, dist = self.torch, self.dist
        out = {}
        for M in Ms:
            if M in self.problems:
                continue
            t0 = time.time()
            dev = self.dev
            g = torch.Generator(device=dev).manual_seed(1000 * M + H + self.rank)
            gb = torch.Generator(device=dev).manual_seed(999 * M + H)
            P = {}
            P["inp"] = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
            P["prefix_in"] = torch.randn(
                M, H, device=dev, dtype=torch.bfloat16, generator=gb
            )
            P["bank"] = torch.randn(
                M, NB, H, device=dev, dtype=torch.bfloat16, generator=gb
            )
            gw = torch.Generator(device=dev).manual_seed(7)
            P["ow"] = (
                torch.randn(H, device=dev, dtype=torch.bfloat16, generator=gw) * 0.1
                + 1.0
            )
            P["cw"] = (
                torch.randn(H, device=dev, dtype=torch.float32, generator=gw) * 0.05
            )
            P["zero"] = torch.zeros(M, H, device=dev, dtype=torch.bfloat16)
            for name in ("out", "pout", "out0", "pout0"):
                full = torch.empty(M + SENT_ROWS, H, device=dev, dtype=torch.bfloat16)
                full[M:].fill_(SENT_VAL)
                P[name + "_full"] = full
                P[name] = full[:M]
            P["in_hash"] = self._in_hash(P)
            # exact fp32 sum of the eight partials (gloo, CPU), kept on rank 0
            s = P["inp"].float().cpu()
            dist.all_reduce(s, op=dist.ReduceOp.SUM, group=self.group)
            if self.rank == 0:
                P["exact"] = s.to(dev)
            del s
            self.problems[M] = P
            out[M] = round(time.time() - t0, 2)
        torch.cuda.synchronize(self.dev)
        return out

    def _in_hash(self, P):
        return [
            self._hash(P[n]) for n in ("inp", "prefix_in", "bank", "zero", "cw", "ow")
        ]

    def _hash(self, t):
        torch = self.torch
        v = t.contiguous().view(-1).view(torch.int16).to(torch.int64)
        idx = torch.arange(v.numel(), device=v.device, dtype=torch.int64)
        return (int(v.sum()), int((v * (idx % 65521 + 1)).sum()))

    # -- engines ----------------------------------------------------------
    def _make(self, cfg):
        torch = self.torch
        from attnres_mesh import FlyQuickAllReduceAttnRes

        import aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh as qmesh
        from aiter.ops.flydsl.kernels.comm.quick_allreduce_attn_res import (
            MeshAttnResEpilogue,
        )

        kw = {
            "group": self.group,
            "device": self.dev,
            "rank": self.rank,
            "world_size": WORLD,
            "algorithm": "mesh",
            "nvb": int(cfg.get("_nvb") or NVB),
            "bank_nb": NB,
            "write_bank": False,
            "out_norm": not cfg.get("_nonorm"),
            "reread": bool(cfg["reread"]),
            "hiddens": (H,),
            "min_bytes": 0,
            "super_tile": int(cfg["super_tile"]),
            "grid_cap": int(cfg["grid_cap"]),
            "inbox_memory": cfg["inbox_memory"],
        }
        if int(cfg["block"]) != 896:
            kw["block"] = int(cfg["block"])
        if int(cfg["super_tile"]) != 1:
            kw["batch_publishes"] = bool(cfg.get("batch_publishes", False))
        epi_kw = {
            k: int(cfg[k])
            for k in EPI_KNOBS
            if int(cfg.get(k, 0)) and not (k == "xpose_chunk" and int(cfg[k]) == 6)
        }
        if epi_kw:
            kw["epi_kw"] = epi_kw
        salt = cfg.get("_salt")
        if salt:

            class Salted(MeshAttnResEpilogue):
                @property
                def tag(self):
                    return super().tag + f"_salt{salt}"

            orig = qmesh.MeshAttnResEpilogue
            qmesh.MeshAttnResEpilogue = Salted
            try:
                fac = FlyQuickAllReduceAttnRes(**kw)
            finally:
                qmesh.MeshAttnResEpilogue = orig
        else:
            fac = FlyQuickAllReduceAttnRes(**kw)
        torch.cuda.synchronize(self.dev)
        return fac

    def _call(self, fac, P, prefix, out, pout, nrows=None):
        M = P["inp"].shape[0] if nrows is None else nrows
        fac.allreduce_attn_res(
            P["inp"][:M],
            P[prefix][:M],
            P["bank"][:M],
            P["cw"],
            P["ow"],
            EPS,
            SEPS,
            out=P[out][:M],
            prefix_out=P[pout][:M],
        )

    def _isa_resources(self, since):
        """Resources of the kernel(s) compiled since ``since`` (time.time()).

        FlyDSL names the dump directory after the MLIR module
        (``quick_allreduce_mesh_0``) whatever the symbol, so every compile
        overwrites the same file; it is read right after the compile, and a
        JIT cache hit (no dump) leaves the resources empty."""
        res = {}
        if not self.isa_dir:
            return res
        for path in glob.glob(os.path.join(self.isa_dir, "*", "*final_isa.s")):
            if os.path.getmtime(path) < since:
                continue
            text = open(path).read()  # noqa: SIM115
            for key, out_key in (
                ("vgpr_count", "vgpr"),
                ("agpr_count", "agpr"),
                ("sgpr_count", "sgpr"),
                ("vgpr_spill_count", "vgpr_spill"),
                ("sgpr_spill_count", "sgpr_spill"),
                ("private_segment_fixed_size", "scratch_bytes_isa"),
                ("group_segment_fixed_size", "lds"),
            ):
                m = re.search(rf"\.{key}:\s+(\d+)", text)
                if m:
                    res[out_key] = max(res.get(out_key, 0), int(m.group(1)))
        return res

    def compile(self, key, cfg, M0):
        torch = self.torch
        t0 = time.time()
        if key in self.engines:
            return {"ok": True, "seconds": 0.0, "cached": True}
        try:
            fac = self._make(cfg)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:400]}
        try:
            P = self.problems[M0]
            self._call(fac, P, "zero", "out0", "pout0")  # first launch compiles
            torch.cuda.synchronize(self.dev)
        except Exception as e:  # noqa: BLE001
            with contextlib.suppress(Exception):
                fac.close()
            return {"ok": False, "detail": f"launch {type(e).__name__}: {e}"[:400]}
        self.engines[key] = (fac, cfg)
        self._touch(key)
        res = self._isa_resources(t0 - 1.0)
        if self.rank == 0 and self.isa_dir:
            # keep rank 0's ISA of every config (the dump file is overwritten
            # by the next compile), for knob-off identity diffs
            keep = os.path.join(self.isa_dir, "by_key")
            os.makedirs(keep, exist_ok=True)
            for path in glob.glob(os.path.join(self.isa_dir, "*", "*final_isa.s")):
                if os.path.getmtime(path) >= t0 - 1.0:
                    name = hashlib.sha1(key.encode()).hexdigest()[:12]
                    with open(path) as src, open(
                        os.path.join(keep, name + ".s"), "w"
                    ) as dst:
                        dst.write(f"; key {key}\n" + src.read())
        return {"ok": True, "seconds": round(time.time() - t0, 2), "resources": res}

    def _touch(self, key):
        if key in self.lru:
            self.lru.remove(key)
        self.lru.append(key)

    def evict(self, keep):
        """Close engines beyond max_engines, oldest first, never one in keep."""
        dropped = []
        while len(self.engines) > self.max_engines:
            victim = next((k for k in self.lru if k not in keep), None)
            if victim is None:
                break
            self.lru.remove(victim)
            fac, _ = self.engines.pop(victim)
            for gk in [g for g in self.graphs if g[0] == victim]:
                del self.graphs[gk]
            self.torch.cuda.synchronize(self.dev)
            fac.close()
            dropped.append(victim)
        return dropped

    # -- check ------------------------------------------------------------
    def check(self, key, Ms, is_baseline=False, fault=None):
        """Run the gate's kernel calls on every problem; rank 0 grades.

        ``fault`` plants a fault for the gate test (planted mode only)."""
        torch = self.torch
        fac, _cfg = self.engines[key]
        self._touch(key)
        rows = []
        for M in Ms:
            P = self.problems[M]
            nan = float("nan")
            for name in ("out", "pout", "out0", "pout0"):
                P[name].fill_(nan)
                P[name + "_full"][M:].fill_(SENT_VAL)
            # Every rank makes the same two collective calls, faults included.
            inp, eps, seps, n = P["inp"], EPS, SEPS, M
            if fault == "rank3_zero_input" and self.rank == 3:
                inp = P["zero"]
            if fault == "score_eps":
                seps = 1e-3
            if fault == "out_eps":
                eps = 1e-3
            if fault == "short_rows":
                n = max(1, M - 1)
            fac.allreduce_attn_res(
                inp,
                P["zero"],
                P["bank"],
                P["cw"],
                P["ow"],
                EPS,
                SEPS,
                out=P["out0"],
                prefix_out=P["pout0"],
            )
            fac.allreduce_attn_res(
                inp[:n],
                P["prefix_in"][:n],
                P["bank"][:n],
                P["cw"],
                P["ow"],
                eps,
                seps,
                out=P["out"][:n],
                prefix_out=P["pout"][:n],
            )
            torch.cuda.synchronize(self.dev)
            if fault:
                # the same deterministic tamper on every rank, so the numeric
                # part of the gate is what has to catch it
                self._plant(fault, P, M)
            local = {
                "nan_out": bool(torch.isnan(P["out"].float()).any()),
                "nan_pout": bool(torch.isnan(P["pout"].float()).any()),
                "nan_ar": bool(torch.isnan(P["pout0"].float()).any()),
                "sentinel_ok": all(
                    bool((P[n + "_full"][M:] == SENT_VAL).all())
                    for n in ("out", "pout", "out0", "pout0")
                ),
                "inputs_ok": self._in_hash(P) == P["in_hash"],
                "h_out": self._hash(P["out"]),
                "h_pout": self._hash(P["pout"]),
                "h_ar": self._hash(P["pout0"]),
            }
            gathered = [None] * WORLD
            self.dist.all_gather_object(gathered, local, group=self.group)
            if not all(x["inputs_ok"] for x in gathered):
                del self.problems[M]  # deterministic: regenerated bit-identical
                self.setup([M])
                P = self.problems[M]
            if self.rank == 0:
                rows.append(self._grade(M, P, gathered, is_baseline))
        return rows

    def _plant(self, fault, P, M):
        torch = self.torch
        if fault == "disp2_1elem":
            o = P["out"].view(-1)
            i = int(o.float().abs().argmax())
            o[i : i + 1] = (o[i : i + 1].view(torch.int16) + 2).view(torch.bfloat16)
        elif fault == "disp1_frac1e-2":
            gen = torch.Generator(device=self.dev).manual_seed(11)
            sel = torch.rand(P["out"].shape, device=self.dev, generator=gen) < 1e-2
            stepped = (P["out"].view(torch.int16) + 1).view(torch.bfloat16)
            P["out"].copy_(torch.where(sel, stepped, P["out"]))
        elif fault == "prefix_1step":
            p = P["pout"].view(-1)
            p[7:8] = (p[7:8].view(torch.int16) + 1).view(torch.bfloat16)
        elif fault == "oob_write":
            P["out_full"][M, 3] = 0.0

    def _grade(self, M, P, g, is_baseline):
        torch, refens = self.torch, self.refens
        r0 = g[0]
        row = {"M": M, "ok": False}
        why = []
        if any(x["nan_out"] or x["nan_pout"] or x["nan_ar"] for x in g):
            why.append("NaN left in an output (unwritten rows)")
        if not all(x["sentinel_ok"] for x in g):
            why.append("write past the last row (sentinel)")
        if not all(x["inputs_ok"] for x in g):
            why.append("an input (inp/prefix_in/bank/zero/cw/ow) was modified")
        agree = {k: all(x[k] == r0[k] for x in g) for k in ("h_out", "h_pout", "h_ar")}
        row["ranks_agree"] = agree
        if not all(agree.values()):
            why.append(f"ranks disagree {agree}")
        if why:
            row["why"] = "; ".join(why)
            return row
        ar = P["pout0"]
        exact = P["exact"]
        d = ar.float() - exact
        ar_rel = float(d.norm() / exact.norm())
        ar_max = float(d.abs().max())
        row["ar_rel_l2"], row["ar_max_abs"] = ar_rel, ar_max
        pref = (ar.float() + P["prefix_in"].float()).to(torch.bfloat16)
        row["prefix_exact"] = bool(torch.equal(P["pout"], pref))
        base = self.base_out.get(M)
        if not is_baseline and base is None:
            row["why"] = "no gated baseline for this M"
            return row
        if base is not None:
            row["ar_vs_base"] = (ar_rel / base["ar_rel"], ar_max / base["ar_max"])
            if ar_rel > 1.02 * base["ar_rel"] or ar_max > 1.5 * base["ar_max"]:
                why.append(
                    f"all-reduce error {ar_rel:.4g}/{ar_max:.4g} vs baseline {base['ar_rel']:.4g}/{base['ar_max']:.4g}"
                )
        elif ar_rel > 0.2:
            why.append(f"baseline all-reduce rel error {ar_rel:.3g} > 0.2")
        if not row["prefix_exact"]:
            why.append("prefix_out not bit-exact")
        same = (
            base is not None
            and torch.equal(ar, base["ar"])
            and torch.equal(P["out"], base["out"])
        )
        row["bitwise_eq_baseline"] = bool(same)
        if not same:
            hk = (M, r0["h_ar"])
            if hk not in self.refs:
                ref64, _pref, members = refens.ensemble(
                    ar, P["prefix_in"], P["bank"], P["cw"], P["ow"], EPS, SEPS, NVB
                )
                mstats = {k: refens.stats(v, ref64) for k, v in members.items()}
                self.refs = {
                    k: v for k, v in self.refs.items() if k[0] != M
                }  # one per M
                self.refs[hk] = (ref64, mstats)
                del members
            ref64, mstats = self.refs[hk]
            ks = refens.stats(P["out"], ref64)
            gate = refens.gate(ks, mstats, SLACK)
            row["gate"] = {
                "ok": gate["ok"],
                "tightest": gate["worst"],
                "margin": {k: round(v, 3) for k, v in gate["margin"].items()},
                "kernel": {
                    k: ks[k]
                    for k in ("max_err_rms", "max_ulp_big", "miss_frac", "max_abs")
                },
            }
            if not gate["ok"]:
                why.append(
                    f"ensemble gate fails (tightest {gate['worst']}, margin {gate['margin'][gate['worst']]:.3f})"
                )
        row["ok"] = not why
        if why:
            row["why"] = "; ".join(why)
        if row["ok"] and is_baseline:
            self.base_out[M] = {
                "ar": ar.clone(),
                "out": P["out"].clone(),
                "ar_rel": ar_rel,
                "ar_max": ar_max,
            }
        return row

    # -- measure ----------------------------------------------------------
    def _graphs(self, key, M, inner):
        torch = self.torch
        gk = (key, M)
        got = self.graphs.get(gk)
        if got is not None and got[2] == inner:
            return got
        fac, _ = self.engines[key]
        P = self.problems[M]
        self._call(fac, P, "prefix_in", "out", "pout")
        torch.cuda.synchronize(self.dev)
        st = torch.cuda.Stream(self.dev)
        st.wait_stream(torch.cuda.current_stream(self.dev))
        g1, gI = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=st):
            self._call(fac, P, "prefix_in", "out", "pout")
        with torch.cuda.graph(gI, stream=st):
            for _ in range(inner):
                self._call(fac, P, "prefix_in", "out", "pout")
        torch.cuda.current_stream(self.dev).wait_stream(st)
        torch.cuda.synchronize(self.dev)
        self.graphs[gk] = (g1, gI, inner)
        return self.graphs[gk]

    def measure(self, arms, M, reps, warmup, inner, orders):
        """arms: list of keys (a key may repeat: A/A arms share its graphs).
        Returns per-arm sample lists (ms per call) of this rank."""
        torch, dist = self.torch, self.dist
        for k in arms:
            self._touch(k)
        gr = [self._graphs(k, M, inner) for k in arms]
        for g1, gI, _ in gr:
            for _ in range(warmup):
                g1.replay()
                gI.replay()
        torch.cuda.synchronize(self.dev)
        out = [[] for _ in arms]
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        for r in range(reps):
            for i in orders[r]:
                g1, gI, _ = gr[i]
                dist.barrier(group=self.group)
                g1.replay()
                a.record()
                gI.replay()
                b.record()
                b.synchronize()
                out[i].append(a.elapsed_time(b) / inner)
        return out

    def drop(self, keys):
        for k in keys:
            if k in self.engines:
                if k in self.lru:
                    self.lru.remove(k)
                fac, _ = self.engines.pop(k)
                for gk in [g for g in self.graphs if g[0] == k]:
                    del self.graphs[gk]
                self.torch.cuda.synchronize(self.dev)
                fac.close()
        return True


def _execute(w, cmd):
    op = cmd["op"]
    try:
        if op == "setup":
            return {"ok": True, "times": w.setup(cmd["Ms"])}
        if op == "compile":
            res = w.compile(cmd["key"], cmd["cfg"], cmd["M0"])
            dropped = w.evict(set(cmd.get("keep", ())) | {cmd["key"]})
            res["dropped"] = dropped
            return res
        if op == "check":
            return {
                "ok": True,
                "rows": w.check(
                    cmd["key"],
                    cmd["Ms"],
                    cmd.get("is_baseline", False),
                    cmd.get("fault"),
                ),
            }
        if op == "measure":
            return {
                "ok": True,
                "samples": w.measure(
                    cmd["arms"],
                    cmd["M"],
                    cmd["reps"],
                    cmd["warmup"],
                    cmd["inner"],
                    cmd["orders"],
                ),
            }
        if op == "has":
            return {"ok": True, "has": [k in w.engines for k in cmd["keys"]]}
        if op == "drop":
            return {"ok": w.drop(cmd["keys"])}
        if op == "stop":
            return {"ok": True}
    except Exception as e:  # noqa: BLE001
        return {
            "ok": False,
            "detail": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc()[-3000:],
        }
    return {"ok": False, "detail": f"unknown op {op}"}


class Comm:
    """Rank 0's handle on the eight workers: broadcast, run locally, gather."""

    def __init__(self, w):
        self.w = w
        self.dist = w.dist

    def run(self, cmd):
        obj = [cmd]
        self.dist.broadcast_object_list(obj, src=0, group=self.w.group)
        mine = _execute(self.w, cmd)
        allres = [None] * WORLD
        self.dist.all_gather_object(allres, mine, group=self.w.group)
        return allres


def _follower(w):
    dist = w.dist
    while True:
        obj = [None]
        dist.broadcast_object_list(obj, src=0, group=w.group)
        cmd = obj[0]
        res = _execute(w, cmd)
        allres = [None] * WORLD
        dist.all_gather_object(allres, res, group=w.group)
        if cmd["op"] == "stop":
            return


# ------------------------------------------------------------- controller side
class Controller:
    def __init__(self, comm, args, log):
        self.comm, self.args, self.log = comm, args, log
        self.M0 = args.M
        self.Ms = [args.M] + [m for m in args.edge if m != args.M]
        self.base_key = cfg_key(BASELINE)
        self.salt_cfg = dict(BASELINE, _salt=1)
        self.salt_key = cfg_key(self.salt_cfg)
        self.checked = set()  # keys checked with their live engine
        self.cfgs = {}
        self.batch_no = 0
        self.aa_path = os.path.join(args.out_dir, "aa_log.jsonl")
        self.batches_path = os.path.join(args.out_dir, "batches.jsonl")
        self.events_path = os.path.join(args.out_dir, "events.jsonl")

    def event(self, **kw):
        kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.events_path, "a") as f:
            f.write(json.dumps(kw, default=repr) + "\n")

    def _all_ok(self, res, what):
        bad = [(i, r) for i, r in enumerate(res) if not r.get("ok")]
        if bad:
            i, r = bad[0]
            return False, f"{what} rank {i}: {r.get('detail')}"
        return True, ""

    def setup(self):
        res = self.comm.run({"op": "setup", "Ms": self.Ms})
        ok, why = self._all_ok(res, "setup")
        if not ok:
            raise RuntimeError(why + "\n" + str(res[0].get("tb", "")))
        self.log(f"setup problems {self.Ms}: {res[0]['times']}")

    def ensure(self, key, cfg, is_baseline=False):
        """Compile (if not live on every rank) and check; (ok, detail, resources)."""
        self.cfgs[key] = cfg
        has = self.comm.run({"op": "has", "keys": [key]})
        live = all(r["has"][0] for r in has)
        resources = {}
        seconds = 0.0
        if not live:
            self.checked.discard(key)
            keep = {self.base_key, self.salt_key} | set(self._batch_keys)
            res = self.comm.run(
                {
                    "op": "compile",
                    "key": key,
                    "cfg": cfg,
                    "M0": self.M0,
                    "keep": sorted(keep),
                }
            )
            for r in res:
                for d in r.get("dropped", ()):
                    self.checked.discard(d)
            ok, why = self._all_ok(res, "compile")
            if not ok:
                self.comm.run({"op": "drop", "keys": [key]})
                self.event(kind="compile_fail", key=key, detail=why)
                return False, why, {}
            for r in res:
                for k, v in (r.get("resources") or {}).items():
                    resources[k] = max(resources.get(k, 0), v)
            seconds = max(r.get("seconds", 0.0) for r in res)
        if key not in self.checked:
            res = self.comm.run(
                {"op": "check", "key": key, "Ms": self.Ms, "is_baseline": is_baseline}
            )
            ok, why = self._all_ok(res, "check")
            if not ok:
                self.event(kind="check_error", key=key, detail=why, tb=res[0].get("tb"))
                return False, why, resources
            rows = res[0]["rows"]
            self.event(
                kind="check", key=key, rows=rows, resources=resources, compile_s=seconds
            )
            bad = [r for r in rows if not r["ok"]]
            if bad:
                if key not in (self.base_key, self.salt_key):
                    self.comm.run({"op": "drop", "keys": [key]})
                return False, f"M={bad[0]['M']}: {bad[0].get('why')}", resources
            self.checked.add(key)
        return True, "", dict(resources, compile_s=seconds)

    _batch_keys = ()

    def measure_arms(self, arms, reps, warmup, inner):
        """Interleaved samples for ``arms`` (keys; repeats allowed), slowest rank."""
        for k in dict.fromkeys(arms):
            ok, why, _ = self.ensure(k, self.cfgs[k], is_baseline=(k == self.base_key))
            if not ok:
                raise RuntimeError(f"arm {k} not measurable: {why}")
        self.batch_no += 1
        rng = random.Random(self.args.seed * 1000003 + self.batch_no)
        orders = []
        for _ in range(reps):
            o = list(range(len(arms)))
            rng.shuffle(o)
            orders.append(o)
        res = self.comm.run(
            {
                "op": "measure",
                "arms": list(arms),
                "M": self.M0,
                "reps": reps,
                "warmup": warmup,
                "inner": inner,
                "orders": orders,
            }
        )
        ok, why = self._all_ok(res, "measure")
        if not ok:
            raise RuntimeError(why + "\n" + str(res[0].get("tb", "")))
        per_rank = [r["samples"] for r in res]
        samples = [
            [max(per_rank[rk][i][j] for rk in range(WORLD)) for j in range(reps)]
            for i in range(len(arms))
        ]
        return samples

    # -- the backend --------------------------------------------------------
    def backend(self):
        from aiter.utility.tuning_search import CallableBackend, CompileOutcome

        def compile_(config, key):
            # knobs a space leaves out keep the baseline's value (r4 fixes ST 1)
            cfg = dict(BASELINE, **{k: config[k] for k in KNOBS if k in config})
            k = cfg_key(cfg)
            ok, why, res = self.ensure(k, cfg)
            if not ok and why.startswith("compile"):
                return CompileOutcome(False, detail=why, resources=res)
            # check failures surface through check(); keep the verdict
            return CompileOutcome(
                True,
                artifact={"key": k, "ok": ok, "why": why},
                resources=res,
                seconds=float(res.get("compile_s", 0.0) if res else 0.0),
            )

        def check(config, key, artifact):
            if not artifact["ok"]:
                return False, artifact["why"]
            # a re-built engine (evicted earlier) is re-checked inside ensure()
            ok, why, _ = self.ensure(artifact["key"], self.cfgs[artifact["key"]])
            return ok, why

        def measure_batch(items, fidelity):
            keys = [a["key"] for (_c, _k, a) in items]
            self._batch_keys = tuple(keys)
            arms = keys + [self.base_key, self.salt_key]
            labels = list(range(len(keys))) + ["AA_base", "AA_salt"]
            s = self.measure_arms(
                arms, int(fidelity.reps), int(fidelity.warmup), self.args.inner
            )
            med = [sorted(x)[len(x) // 2] for x in s]
            rec = {
                "batch": self.batch_no,
                "n": len(keys),
                "reps": int(fidelity.reps),
                "arms": [
                    {"label": l, "key": a, "median_us": round(m * 1000, 2)}
                    for l, a, m in zip(labels, arms, med)
                ],
            }
            with open(self.batches_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            bi = [i for i, k in enumerate(keys) if k == self.base_key]
            base_s = s[bi[0]] if bi else None
            aa = {"batch": self.batch_no, "AA_salt_over_AA_base": med[-1] / med[-2]}
            if base_s is not None:
                aa["base_over_AA_base"] = med[bi[0]] / med[-2]
                aa["pair_ratio_mean_base_AA"] = sum(
                    x / y for x, y in zip(base_s, s[-2])
                ) / len(base_s)
            with open(self.aa_path, "a") as f:
                f.write(json.dumps(aa) + "\n")
            self.log(
                f"batch {self.batch_no}: "
                + ", ".join(f"{a}={m*1000:.1f}us" for a, m in zip(labels, med))
            )
            self._batch_keys = ()
            return s[: len(keys)]

        def measure(config, key, artifact, fidelity):
            return measure_batch([(config, key, artifact)], fidelity)[0]

        env = {
            "toolchain": {
                "src_id": src_id(),
                "M": self.M0,
                "edges": self.Ms[1:],
                "inner": self.args.inner,
            }
        }
        return CallableBackend(
            compile_, check, measure, measure_batch=measure_batch, environment=env
        )


def build_space(name="r1"):
    from aiter.utility.tuning_search import Param, SearchSpace

    if name == "r8":
        # Round 6 re-sweep for M >= 2048 on the LLVM-scheduler lever (iter003):
        # r6's knobs (grid 256 fixed) plus the scheduler strategy (0 default,
        # 2 max-memory-clause, 5 iterative-maxocc), up to two prefetched rows.
        params = (
            Param.categorical("sched", (0, 2, 5)),
            Param.ordinal("stash_rows", (0, 6, 7, 8)),
            Param.boolean("late_pout"),
            Param.boolean("pre_ld"),
            Param.ordinal("pf_rs", (0, 1, 2)),
            Param.ordinal("pf_ag", (0, 1)),
            Param.boolean("pf_stash"),
        )

        def ok8(c):
            return not c["pf_stash"] or (
                int(c["pf_rs"]) + int(c["pf_ag"]) == 1 and int(c["stash_rows"]) > 0
            )

        return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8_r8", is_valid=ok8)
    if name == "r9":
        # r7 (helper base, M <= 1792) plus the scheduler strategy.
        params = (
            Param.categorical("sched", (0, 5)),
            Param.ordinal("stash_rows", (0, 6, 7, 8)),
            Param.boolean("late_pout"),
            Param.categorical("helpers", (0, 1, 3, 7)),
            Param.categorical("help_bal", (0, 17, 23, 32, 41, 51, 61)),
            Param.boolean("helper_pf"),
        )

        def ok9(c):
            if int(c["helpers"]) and int(c["help_bal"]):
                return False
            return not c["helper_pf"] or bool(int(c["helpers"]) or int(c["help_bal"]))

        return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8_r9", is_valid=ok9)
    if name == "r7":
        # Round 5 re-sweep on the helper base for M <= 1792 (idle CUs): stash
        # depth, late_pout, equal helpers k, balanced helpers 10*G+S, helper_pf.
        params = (
            Param.ordinal("stash_rows", (0, 6, 7, 8)),
            Param.boolean("late_pout"),
            Param.categorical("helpers", (0, 1, 3, 7)),
            Param.categorical("help_bal", (0, 17, 23, 32, 41, 51, 61)),
            Param.boolean("helper_pf"),
        )

        def ok7(c):
            if int(c["helpers"]) and int(c["help_bal"]):
                return False
            return not c["helper_pf"] or bool(int(c["helpers"]) or int(c["help_bal"]))

        return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8_r7", is_valid=ok7)
    if name == "r6":
        # Round 5 re-sweep on the round-4b base for M >= 2048 (no idle CUs, so
        # no helpers): stash depth, the two VMEM-order knobs, one prefetched
        # reduce-scatter row with or without its stash. block 896 / reread fixed.
        params = (
            Param.ordinal("grid_cap", (224, 256)),
            Param.ordinal("stash_rows", (0, 6, 7, 8)),
            Param.boolean("late_pout"),
            Param.boolean("pre_ld"),
            Param.ordinal("pf_rs", (0, 1)),
            Param.boolean("pf_stash"),
        )

        def ok6(c):
            return not c["pf_stash"] or (
                int(c["pf_rs"]) == 1 and int(c["stash_rows"]) > 0
            )

        return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8_r6", is_valid=ok6)
    if name == "r5":
        # Round 5 lookback on the stash base: the round-4 winners' neighbourhood
        # (stash 5-8, one prefetched row per wait or none, grids that change the
        # launch at M <= 2048), block 896 / reread fixed. 80 configs, exhaustive.
        params = (
            Param.ordinal("grid_cap", (160, 192, 224, 256)),
            Param.ordinal("stash_rows", (0, 5, 6, 7, 8)),
            Param.ordinal("pf_rs", (0, 1)),
            Param.ordinal("pf_ag", (0, 1)),
        )
        return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8_r5")
    if name in ("r4", "r4b"):
        # Round 4: the bank-score prefetch base (pf_rs rows scored during the
        # reduce-scatter wait, pf_ag during the all-gather wait). ST 1 only
        # (the ST>1 schedule has no overlap hook) and uncached inbox (round 1:
        # finegrained >= 1.5x slower at every M).
        params = (
            Param.ordinal("grid_cap", GRIDS_R4),
            Param.categorical("block", (896, 1024)),
            Param.boolean("reread"),
            Param.ordinal("pf_rs", PF_ROWS),
            Param.ordinal("pf_ag", PF_ROWS),
            Param.ordinal("stash_rows", PF_ROWS),
        )
        if name == "r4b":  # + per-row all-gather reads, row pipeline
            params = params + (Param.boolean("lazy_ag"), Param.boolean("fuse_norm"))

        def ok(c):
            if int(c["pf_rs"]) + int(c["pf_ag"]) > 8:
                return False
            if c.get("fuse_norm") and int(c["pf_rs"]) + int(c["pf_ag"]):
                return False  # the row pipeline is built without pf_*
            # the stash re-reads whatever it does not stash: reread off is the
            # same build; block 1024 (padded) is over gfx950's 160 KB of LDS at 8
            if int(c["stash_rows"]) and not c["reread"]:
                return False
            return not (int(c["block"]) == 1024 and int(c["stash_rows"]) > 7)

        return SearchSpace(
            params, name=f"mesh_attn_res_tp8_h7168_nvb8_{name}", is_valid=ok
        )
    params = (
        Param.categorical("super_tile", (1, 8)),
        Param.ordinal("grid_cap", GRIDS),
        Param.categorical("block", (896, 1024)),
        Param.boolean("reread"),
        Param.categorical("inbox_memory", ("uncached", "finegrained")),
        # host-side only, read by the ST>1 rung selection and grid
        Param.boolean("batch_publishes", gate="super_tile"),
    )
    return SearchSpace(params, name="mesh_attn_res_tp8_h7168_nvb8")


def stats_pairs(a, b):
    """mean of per-rep ratios a/b, 95% CI (t), two-sided p of log ratios != 0."""
    from aiter.utility.tuning_search.stats import paired_t_greater

    r = [x / y for x, y in zip(a, b)]
    n = len(r)
    m = sum(r) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / max(1, n - 1))
    tcrit = 2.0 if n >= 30 else {5: 2.776, 10: 2.262, 20: 2.093}.get(n, 2.1)
    logs = [math.log(x) for x in r]
    p_gt = paired_t_greater(logs, 0.0)
    p_lt = paired_t_greater([-x for x in logs], 0.0)
    return {
        "mean_ratio": m,
        "ci95": [m - tcrit * sd / math.sqrt(n), m + tcrit * sd / math.sqrt(n)],
        "p_two_sided": min(1.0, 2 * min(p_gt, p_lt)),
        "n": n,
    }


def controller_main(comm, args):
    os.makedirs(args.out_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "controller.log"), "a")  # noqa: SIM115

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"args {vars(args)} src_id {src_id()}")
    ctl = Controller(comm, args, log)
    ctl.setup()
    ok, why, res = ctl.ensure(ctl.base_key, BASELINE, is_baseline=True)
    log(f"baseline {ctl.base_key}: ok={ok} {why} resources={res}")
    if not ok:
        raise RuntimeError("baseline fails its own gate: " + why)
    ctl.cfgs[ctl.salt_key] = ctl.salt_cfg
    ok, why, res = ctl.ensure(ctl.salt_key, ctl.salt_cfg)
    log(f"salted baseline {ctl.salt_key}: ok={ok} {why} resources={res}")
    if not ok:
        raise RuntimeError("salted baseline fails: " + why)

    if args.mode == "planted":
        planted(ctl, log)
    elif args.mode == "ab":
        ab(ctl, args, log)
    elif args.mode == "tune":
        tune_round(ctl, args, log)
    elif args.mode == "compile":
        # compile + gate only (knob-off ISA identity, gate of new knobs)
        for s in args.configs:
            cfg = parse_cfg(s)
            k = cfg_key(cfg)
            ctl.cfgs[k] = cfg
            ok, why, res = ctl.ensure(k, cfg)
            log(f"compile+gate {k}: ok={ok} {why} {res}")
    comm.run({"op": "stop"})


def planted(ctl, log):
    """Every planted fault must fail the gate; the clean baseline must pass."""
    out = {}
    faults = [
        "score_eps",
        "out_eps",
        "short_rows",
        "rank3_zero_input",
        "disp2_1elem",
        "disp1_frac1e-2",
        "prefix_1step",
        "oob_write",
    ]
    for fault in faults:
        res = ctl.comm.run(
            {"op": "check", "key": ctl.base_key, "Ms": ctl.Ms, "fault": fault}
        )
        rows = res[0].get("rows") or []
        caught = (not res[0].get("ok")) or any(not r["ok"] for r in rows)
        out[fault] = {"caught": caught, "rows": rows, "err": res[0].get("detail")}
        log(
            f"planted {fault}: caught={caught} "
            + "; ".join(f"M={r['M']} {r.get('why', 'ok')}" for r in rows)
        )
    # kernels built wrong: nvb=7 (one bank row dropped from the softmax) and
    # out_norm off (the output RMSNorm skipped)
    for name, cfgx in (
        ("kernel_nvb7", dict(BASELINE, _nvb=7)),
        ("kernel_nonorm", dict(BASELINE, _nonorm=True)),
    ):
        kx = cfg_key(cfgx)
        ctl.cfgs[kx] = cfgx
        ok, why, _ = ctl.ensure(kx, cfgx)
        out[name] = {"caught": not ok, "why": why}
        log(f"planted {name}: caught={not ok} {why}")
        ctl.comm.run({"op": "drop", "keys": [kx]})
    res = ctl.comm.run({"op": "check", "key": ctl.base_key, "Ms": ctl.Ms})
    clean = all(r["ok"] for r in res[0]["rows"])
    out["clean_baseline_passes"] = clean
    log(f"clean baseline re-check passes: {clean}")
    json.dump(
        out,
        open(os.path.join(ctl.args.out_dir, "planted.json"), "w"),  # noqa: SIM115
        indent=1,
        default=repr,
    )


def parse_val(v):
    return {"True": True, "False": False}.get(v, int(v) if v.isdigit() else v)


def parse_cfg(s):
    cfg = dict(BASELINE)
    for kv in s.split(","):
        k, v = kv.split("=")
        cfg[k] = parse_val(v)
    return cfg


def ab(ctl, args, log):
    """Final A/B: arms = baseline, baseline again (A/A), salted baseline, each
    named config and itself again; ``rounds`` batches of ``reps`` interleaved reps."""
    named = [("baseline", BASELINE), ("ladder_default", LADDER_DEFAULT)]
    for i, s in enumerate(args.configs):
        named.append((f"cand{i}", parse_cfg(s)))
    if args.from_tune:
        # the top-N distinct passing configs of a tune run, fastest first
        tr = json.load(
            open(os.path.join(args.from_tune, "tune_result.json"))  # noqa: SIM115
        )
        best = {}
        for o in tr["observations"]:
            if o["status"] == "ok":
                k = cfg_key(dict(BASELINE, **o["config"]))
                if k not in best or o["value_ms"] < best[k][0]:
                    best[k] = (o["value_ms"], o["config"])
        seen = {cfg_key(c) for _n, c in named}
        top = [
            c
            for k, (_v, c) in sorted(best.items(), key=lambda kv: kv[1][0])
            if k not in seen
        ]
        for i, c in enumerate(top[: args.top]):
            named.append(
                (f"top{i + 1}", dict(BASELINE, **{k: c[k] for k in KNOBS if k in c}))
            )
    keys = []
    for name, cfg in named:
        k = cfg_key(cfg)
        ctl.cfgs[k] = cfg
        ok, why, res = ctl.ensure(k, cfg, is_baseline=(k == ctl.base_key))
        log(f"{name} {k}: ok={ok} {why} {res}")
        if ok:
            keys.append((name, k))
    arms = (
        [k for _n, k in keys] + [ctl.base_key, ctl.salt_key] + [k for _n, k in keys[2:]]
    )
    labels = (
        [n for n, _k in keys]
        + ["AA_base", "AA_salt"]
        + [n + "_AA" for n, _k in keys[2:]]
    )
    allsamp = [[] for _ in arms]
    for r in range(args.rounds):
        s = ctl.measure_arms(arms, args.reps, 3, args.inner)
        for i in range(len(arms)):
            allsamp[i].extend(s[i])
        log(
            f"ab round {r}: "
            + ", ".join(
                f"{l}={sorted(x)[len(x)//2]*1000:.1f}" for l, x in zip(labels, s)
            )
        )
    bi = labels.index("baseline")
    res = {"labels": labels, "arms": arms, "samples_ms": allsamp, "vs_baseline": {}}
    for i, l in enumerate(labels):
        st = stats_pairs(allsamp[i], allsamp[bi]) if i != bi else None
        med = sorted(allsamp[i])[len(allsamp[i]) // 2]
        res["vs_baseline"][l] = {"median_us": med * 1000, "time_ratio_vs_baseline": st}
        log(
            f"{l:16s} median {med*1000:8.2f} us  "
            + (
                f"ratio {st['mean_ratio']:.4f} CI [{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}] p={st['p_two_sided']:.3g}"
                if st
                else "(reference)"
            )
        )
    json.dump(
        res, open(os.path.join(args.out_dir, "ab.json"), "w"), indent=1  # noqa: SIM115
    )


def tune_round(ctl, args, log):
    from aiter.utility.tuning_search import Budget, Fidelity, tune

    space = build_space(args.space)
    if args.space == "r8":
        base_g = space.encode(
            {
                "sched": 0,
                "stash_rows": 0,
                "late_pout": False,
                "pre_ld": False,
                "pf_rs": 0,
                "pf_ag": 0,
                "pf_stash": False,
            }
        )
    elif args.space == "r9":
        base_g = space.encode(
            {
                "sched": 0,
                "stash_rows": 0,
                "late_pout": False,
                "helpers": 0,
                "help_bal": 0,
                "helper_pf": False,
            }
        )
    elif args.space == "r7":
        base_g = space.encode(
            {
                "stash_rows": 0,
                "late_pout": False,
                "helpers": 0,
                "help_bal": 0,
                "helper_pf": False,
            }
        )
    elif args.space == "r6":
        base_g = space.encode(
            {
                "grid_cap": BASELINE["grid_cap"],
                "stash_rows": 0,
                "late_pout": False,
                "pre_ld": False,
                "pf_rs": 0,
                "pf_stash": False,
            }
        )
    elif args.space == "r5":
        base_g = space.encode(
            {"grid_cap": BASELINE["grid_cap"], "pf_rs": 0, "pf_ag": 0, "stash_rows": 0}
        )
    elif args.space in ("r4", "r4b"):
        base_g = space.encode(
            {k: BASELINE[k] for k in ("grid_cap", "block", "reread")}
            | {"pf_rs": 0, "pf_ag": 0, "stash_rows": 0}
            | ({"lazy_ag": False, "fuse_norm": False} if args.space == "r4b" else {})
        )
    else:
        base_g = space.encode(dict(BASELINE, batch_publishes=False))
        assert space.decode(base_g)["super_tile"] == 1
    start_g = (
        space.encode(
            dict(
                space.decode(base_g),
                **{k: parse_val(v) for k, v in (kv.split("=") for kv in args.start)},
            )
        )
        if args.start
        else base_g
    )
    fixes = dict(kv.split("=") for kv in args.fix) if args.fix else {}
    backend = ctl.backend()
    ladder = (Fidelity(name="full", reps=args.reps, warmup=2),)
    budget = Budget(evaluations=args.budget, seconds=args.seconds)
    t0 = time.time()
    res = tune(
        space,
        backend,
        strategy=args.strategy,
        budget=budget,
        seed=args.seed,
        ladder=ladder,
        # a climber stage (all single-knob moves, a combination re-sweep) is
        # asked as one batch, so its configs are timed interleaved
        batch=args.batch,
        trace=os.path.join(args.out_dir, "trace.jsonl"),
        checkpoint=os.path.join(args.out_dir, "checkpoint.json"),
        resume=args.resume,
        confirm=args.confirm,
        confirm_rounds=args.confirm_rounds,
        cache_path=os.path.join(args.out_dir, "eval_cache.json"),
        reject_spill=False,  # the shipping build spills by design (module doc), see README
        strategy_options={"start": start_g} if args.strategy == "hill" else None,
        baseline=base_g,
        environment={"src_id": src_id(), "fixes": fixes},
    )
    log(
        f"tune done in {time.time()-t0:.0f}s stopped={res.stopped} best={res.best_key} value={res.best_value}"
    )
    summary = {
        "best_key": res.best_key,
        "best_config": res.best_config,
        "best_value_ms": res.best_value,
        "stopped": res.stopped,
        "seconds": res.seconds,
        "confirmed": res.confirmed,
        "evaluations": res.meter.evaluations,
        "observations": [
            {
                "key": o.key,
                "status": o.status,
                "value_ms": o.value,
                "config": space.decode(o.trial.genome),
                "detail": o.detail,
                "resources": o.resources,
                "cached": o.cached,
            }
            for o in res.observations
        ],
    }
    json.dump(
        summary,
        open(os.path.join(args.out_dir, "tune_result.json"), "w"),  # noqa: SIM115
        indent=1,
        default=repr,
    )


# --------------------------------------------------------------------- entry
def rank_main(rank, args, init_method):
    os.environ.setdefault("FLYDSL_DEBUG_DUMP_ASM", "1")
    os.environ["FLYDSL_DUMP_DIR"] = os.path.join(args.out_dir, "isa", f"rank{rank}")
    os.environ.setdefault(
        "FLYDSL_RUNTIME_CACHE_DIR", os.path.join(args.out_dir, "flycache")
    )
    sys.path.insert(0, TREE)
    sys.path.insert(0, HERE)
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=init_method, world_size=WORLD, rank=rank
    )
    w = Worker(rank, args.out_dir, args.max_engines)
    try:
        if rank == 0:
            controller_main(Comm(w), args)
        else:
            _follower(w)
    finally:
        for fac, _ in list(w.engines.values()):
            with contextlib.suppress(Exception):
                fac.close()
        with contextlib.suppress(Exception):
            dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--mode", choices=("tune", "ab", "planted", "compile"), default="tune"
    )
    ap.add_argument("-M", "--M", type=int, default=4096)
    ap.add_argument(
        "--edge", type=lambda s: [int(x) for x in s.split(",") if x], default=[1003, 9]
    )
    ap.add_argument(
        "--strategy",
        default="hill",
        choices=("hill", "exhaustive", "de", "portfolio", "gp", "random"),
    )
    ap.add_argument(
        "--space",
        default="r1",
        choices=("r1", "r4", "r4b", "r5", "r6", "r7", "r8", "r9"),
    )
    ap.add_argument(
        "--start",
        nargs="*",
        default=[],
        help="hill start: k=v overrides of the baseline genome",
    )
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument(
        "--batch",
        type=int,
        default=16,
        help="trials per ask (one interleaved timing batch)",
    )
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument("--confirm", type=int, default=3)
    ap.add_argument("--confirm-rounds", type=int, default=6)
    ap.add_argument(
        "--rounds", type=int, default=6, help="ab mode: interleaved batches"
    )
    ap.add_argument(
        "--configs",
        nargs="*",
        default=[],
        help="ab mode: k=v,k=v overrides of the baseline",
    )
    ap.add_argument(
        "--from-tune",
        default="",
        help="ab mode: take the top configs of this tune run dir",
    )
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--fix", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-engines", type=int, default=24)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    import multiprocessing as mp

    sys.path.insert(0, TREE)
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init = get_distributed_init_method(get_ip(), get_open_port())
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=rank_main, args=(r, args, init)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    print("exit codes", codes, flush=True)
    sys.exit(0 if all(c == 0 for c in codes) else 1)


if __name__ == "__main__":
    main()
