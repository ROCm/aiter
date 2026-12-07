"""Search-tune the EXACT fused all-reduce + AttnRes read (Kimi-K3 prefill), TP4 or TP8 on one node.

Kernel: fused_ar_attnres_flydsl.py here (FlyDSL port of aiter's 2-stage custom all-reduce, bf16 on the wire, fp32
accumulation in rank order, with the AttnRes read fused behind a grid barrier). No quantization anywhere.
Production baseline (``prodca``): aiter CustomAllreduce.custom_all_reduce (eager copy-in path) + sglang
attn_res_hip(addend=ar, prefix_out=pout), the arm prodca of op_tests/tune_mesh_attn_res/pf_mini2_r4.py.

World size: --world 4|8 (or env EXACT_WORLD; default 4). TP4: four persistent rank processes (run with
HIP_VISIBLE_DEVICES=4,5,6,7, so cuda:0..3 are physical 4..7); TP8 (production's TP size): eight, on
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7. Rank 0 runs aiter.utility.tuning_search and broadcasts each backend call to the
other ranks over gloo. The kernel needs M % world == 0, so the default edge problems are 1004 / 12 at TP4 (251 / 3
rows per rank) and 1000 / 24 at TP8 (125 / 3 rows per rank).

Problem = (M, nvb): H 7168, bank [M, 9, H] bf16 (rows 0..nvb-1 read), prefix bf16, cw fp32, ow bf16 (the fused kernel
gets ow.float(), the same weights), score/out eps 1e-6.

Correctness gate (before any timing), per problem (the tuned one plus edge problems):
  * outputs NaN-poisoned before the call; sentinel rows past M must survive; inputs unchanged (hashes);
  * every rank's out and pout identical;
  * pout vs the exact prefix bf16(prefix + bf16(exact fp32 sum)): bit-exact match fraction no worse than prodca's
    (prodca's is 1.0 up to fp32 double rounding), max-abs no worse than prodca x1.5;
  * out vs the fp64 reference built from the exact prefix: rel-L2 <= 1.10 x prodca, max-abs <= 1.5 x prodca,
    not-correctly-rounded fraction <= 1.5 x prodca + 0.002, |bias| <= 2 x prodca's + 1e-4 (rel).
Timing: CUDA graphs of ``inner`` back-to-back calls (footprint at M=4096 nvb 8 ~0.8 GB, above L2 + MALL), an
un-timed one-call replay before each timed replay so ranks enter aligned, slowest rank per sample, all arms of a
batch interleaved in a fresh shuffled order per rep. Every batch carries the fused default again (AA_base), a salted
recompiled copy of it (AA_salt) and the production arm (prodca).

Modes: tune (one search round), ab (paired A/B of named configs vs prodca and the fused default, with A/A arms),
planted (planted-fault test of the gate), compile (compile + gate only).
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

# world size: read from the environment so the spawned rank processes (which re-import this module) agree with the
# controller; main() sets EXACT_WORLD from --world before spawning them
WORLD = int(os.environ.get("EXACT_WORLD", "4"))
assert WORLD in (4, 8), f"EXACT_WORLD={WORLD}: 4 or 8"
GPUS = {4: "4,5,6,7", 8: "0,1,2,3,4,5,6,7"}
H = 7168
NB = 9
SEPS = 1e-6  # score eps
OEPS = 1e-6  # out eps
SENT_ROWS = 16
SENT_VAL = 12345.0
PROD = "prodca"

GEOM = ("nwg", "nwaves", "wpe", "sched", "data_mem")
# data_mem: IPC data heap memory, 0 finegrained (default) / 1 uncached / 2 coarse-grained input + uncached tmp (production
# CA's layout: torch.empty input pool, tmp in the uncached meta buffer) / 3 coarse-grained input and tmp
KNOBS = GEOM + (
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
SRC_FILES = (
    "fused_ar_attnres_flydsl.py",
    "ar_2stage_flydsl.py",
    "tune_exact_attn_res.py",
)
CUS = 256


def default_cfg(M):
    """The current default: pf_mini2 fused2s's geometry (best cells of the TP8 sparse sweep) with ps_round on.
    Without ps_round (the kernel as copied) the read scores the unrounded fp32 prefix + S and fails the
    production-level gate: 11.8% of out not correctly rounded vs prodca's 0.02% at M=1024 nvb 8
    (runs/1130_002932_exact_compile_smoke4); with it 0.018%."""
    nwg, nw = (256, 2) if M <= 1024 else (128, 4)
    return {"nwg": nwg, "nwaves": nw, "ps_round": 1}


def eff_wpe(cfg):
    """waves_per_eu hint actually compiled: the knob, raised to what a resident grid needs (every workgroup must
    be resident for the grid barrier; W waves per SIMD = 4 W per CU). 0 = no hint (1 wave per SIMD always fits).
    """
    need = math.ceil(math.ceil(int(cfg["nwg"]) / CUS) * int(cfg["nwaves"]) / 4)
    w = max(int(cfg.get("wpe") or 0), need)
    return w if w > 1 else int(cfg.get("wpe") or 0)


def src_id():
    h = hashlib.sha1()
    for f in SRC_FILES:
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read())
    return h.hexdigest()[:16]


def cfg_key(cfg):
    if cfg.get("arm") == PROD:
        return PROD
    if cfg.get("arm") in ("ca_only", "ares_only", "copy_only"):
        return cfg["arm"]
    tag = ",".join(
        f"{k}={int(cfg[k])}"
        for k in KNOBS + ("diag",)
        if k in cfg and (k in ("nwg", "nwaves") or int(cfg[k]))
    )
    if cfg.get("arm") == "fly_ar2s":
        tag = "fly_ar2s," + tag
    if cfg.get("_salt"):
        tag += f",salt={cfg['_salt']}"
    if cfg.get("_nvb_minus"):
        tag += f",nvbm={cfg['_nvb_minus']}"
    return tag


def resident_ok(cfg):
    """Every workgroup must be resident (grid barrier): eff_wpe() raises the waves_per_eu hint as needed, up to 8
    waves per SIMD (64 VGPRs)."""
    waves_per_cu = math.ceil(int(cfg["nwg"]) / CUS) * int(cfg["nwaves"])
    return int(cfg["nwg"]) <= 1024 and int(cfg["nwaves"]) <= 16 and waves_per_cu <= 32


# ----------------------------------------------------------------- worker side
class Worker:
    def __init__(self, rank, run_dir, maxM):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.rank = rank
        self.run_dir = run_dir
        self.dev = torch.device(f"cuda:{rank}")
        self.group = dist.group.WORLD
        self.data = {}  # M -> tensors
        self.graphs = {}  # (key, prob) -> (g1, gI, inner)
        self.engines = {}  # key -> cfg (compiled kernels live in fz._launch)
        self.prod_ref = {}  # rank 0: prob -> prodca metrics
        self.def_ref = {}  # rank 0: prob -> (out hash, pout hash) of the fused default
        self.isa_dir = os.environ.get("FLYDSL_DUMP_DIR", "")
        sys.path.insert(0, HERE)
        from fused_ar_attnres_flydsl import FusedARAttnRes

        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        self.maxM = maxM
        self.fz = FusedARAttnRes(self.group, self.dev, rank, maxM * H, world=WORLD)
        self.fzs = {0: self.fz}  # data heap memory type -> engine (one IPC heap each)
        self.ca = CustomAllreduce(self.group, self.dev)
        # production's fallback when the custom all-reduce declines the size (M=8192: 117 MB > its 64 MB cap): RCCL
        self.nccl = dist.new_group(backend="nccl")
        torch.cuda.synchronize(self.dev)

    # -- problems ---------------------------------------------------------
    def setup(self, Ms):
        torch, dist = self.torch, self.dist
        out = {}
        for M in Ms:
            if M in self.data:
                continue
            t0 = time.time()
            dev = self.dev
            g = torch.Generator(device=dev).manual_seed(1000 * M + 17 + self.rank)
            gb = torch.Generator(device=dev).manual_seed(999 * M + 17)
            P = {}
            # per-rank partial sums: the all-reduce result is of the same size as the prefix, so its rounding and
            # summation order show in the scores
            P["inp"] = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
            P["prefix_in"] = (torch.randn(M, H, device=dev, generator=gb) * 2.0).to(
                torch.bfloat16
            )
            P["bank"] = (torch.randn(M, NB, H, device=dev, generator=gb) * 2.0).to(
                torch.bfloat16
            )
            gw = torch.Generator(device=dev).manual_seed(7)
            P["owb"] = (torch.randn(H, device=dev, generator=gw) * 0.1 + 1.0).to(
                torch.bfloat16
            )
            P["owf"] = P["owb"].float()
            P["cw"] = (
                torch.randn(H, device=dev, dtype=torch.float32, generator=gw) * 0.05
            )
            for name in ("out", "pout"):
                full = torch.empty(M + SENT_ROWS, H, device=dev, dtype=torch.bfloat16)
                full[M:].fill_(SENT_VAL)
                P[name + "_full"] = full
                P[name] = full[:M]
            P["in_hash"] = self._in_hash(P)
            s = P["inp"].float().cpu()
            dist.all_reduce(s, op=dist.ReduceOp.SUM, group=self.group)
            if self.rank == 0:
                P["exact_sum"] = s.to(dev)
            del s
            self.data[M] = P
            out[M] = round(time.time() - t0, 2)
        out["cus"] = torch.cuda.get_device_properties(self.dev).multi_processor_count
        assert (
            out["cus"] == CUS
        ), f"CU count {out['cus']} != {CUS}: the residency rule assumes {CUS}"
        torch.cuda.synchronize(self.dev)
        return out

    def _in_hash(self, P):
        return [self._hash(P[n]) for n in ("inp", "prefix_in", "bank", "cw", "owb")]

    def _hash(self, t):
        torch = self.torch
        v = t.contiguous().view(-1).view(torch.int16).to(torch.int64)
        idx = torch.arange(v.numel(), device=v.device, dtype=torch.int64)
        return (int(v.sum()), int((v * (idx % 65521 + 1)).sum()))

    # -- calls --------------------------------------------------------------
    def _call(self, cfg, M, nvb, faults=()):
        P = self.data[M]
        arm = cfg.get("arm")
        if arm == "ca_only":  # diagnostics: production's all-reduce alone
            self.ca.custom_all_reduce(P["inp"])
            return
        if (
            arm == "ares_only"
        ):  # diagnostics: production's read alone, on a precomputed all-reduce
            from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

            if "ar" not in P:
                P["ar"] = self.ca.custom_all_reduce(P["inp"]).clone()
            attn_res_hip(
                P["prefix_in"],
                P["bank"],
                P["cw"],
                P["owb"],
                P["out"],
                nvb,
                SEPS,
                OEPS,
                addend=P["ar"],
                prefix_out=P["pout"],
            )
            return
        if (
            arm == "copy_only"
        ):  # diagnostics: the fused path's eager copy-in of the input alone
            dm = int(cfg.get("data_mem", 1))
            self.fzs.get(dm, self.fz).inbuf[: P["inp"].numel()].copy_(P["inp"].view(-1))
            return
        if (
            arm == "fly_ar2s"
        ):  # diagnostics: the FlyDSL exact 2-stage all-reduce alone (full output)
            self.fz.all_reduce(P["inp"], P["out"], int(cfg["nwg"]), int(cfg["nwaves"]))
            return
        if arm == PROD:
            from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

            ar = self.ca.custom_all_reduce(P["inp"])
            if ar is None:  # what production does above the custom all-reduce cap
                ar = P["inp"].clone()
                self.dist.all_reduce(ar, group=self.nccl)
            attn_res_hip(
                P["prefix_in"],
                P["bank"],
                P["cw"],
                P["owb"],
                P["out"],
                nvb,
                SEPS,
                OEPS,
                addend=ar,
                prefix_out=P["pout"],
            )
            return
        knobs = {
            k: int(cfg[k])
            for k in KNOBS + ("diag",)
            if k not in GEOM and int(cfg.get(k, 0))
        }
        inp, seps, oeps, nv, n = (
            P["inp"],
            SEPS,
            OEPS,
            nvb - int(cfg.get("_nvb_minus", 0)),
            M,
        )
        if "rank3_zero_input" in faults and self.rank == 3:
            inp = self.torch.zeros_like(inp)
        if "score_eps" in faults:
            seps = 1e-2
        if "out_eps" in faults:
            oeps = 1e-2
        if "short_rows" in faults:
            n = M - WORLD
        dm = int(cfg.get("data_mem", 0))
        assert (
            not knobs.get("own") or dm == 1
        ), "own: light sync on the uncached data heap (data_mem=1)"
        if dm not in self.fzs:  # collective: every rank builds it on the same call
            from fused_ar_attnres_flydsl import FusedARAttnRes

            self.fzs[dm] = FusedARAttnRes(
                self.group,
                self.dev,
                self.rank,
                self.maxM * H,
                world=WORLD,
                data_mem={1: "uncached", 2: "coarse_in", 3: "coarse"}[dm],
            )
        self.fzs[dm].fused(
            inp[:n],
            P["prefix_in"][:n],
            P["bank"][:n, :nv],
            P["cw"],
            P["owf"],
            P["out"][:n],
            P["pout"][:n],
            int(cfg["nwg"]),
            int(cfg["nwaves"]),
            seps,
            oeps,
            knobs,
            eff_wpe(cfg),
            int(cfg.get("sched", 0)),
            int(cfg.get("_salt", 0)),
        )

    def _isa_resources(self, since):
        res = {}
        if not self.isa_dir:
            return res
        for path in glob.glob(
            os.path.join(self.isa_dir, "**", "*final_isa.s"), recursive=True
        ):
            if os.path.getmtime(path) < since:
                continue
            text = open(path).read()  # noqa: SIM115
            for key, out_key in (
                ("vgpr_count", "vgpr"),
                ("agpr_count", "agpr"),
                ("sgpr_count", "sgpr"),
                ("vgpr_spill_count", "vgpr_spill"),
                ("sgpr_spill_count", "sgpr_spill"),
                ("private_segment_fixed_size", "scratch_bytes"),
                ("group_segment_fixed_size", "lds"),
            ):
                m = re.search(rf"\.{key}:\s+(\d+)", text)
                if m:
                    res[out_key] = max(res.get(out_key, 0), int(m.group(1)))
        return res

    def compile(self, key, cfg, prob):
        torch = self.torch
        t0 = time.time()
        if key in self.engines:
            return {"ok": True, "seconds": 0.0, "cached": True}
        if cfg.get("arm") in (None, "fly_ar2s") and not resident_ok(cfg):
            return {
                "ok": False,
                "detail": "compile: not all workgroups resident (grid barrier would hang)",
            }
        M, nvb = prob
        try:
            self._call(cfg, M, nvb)  # first call compiles (and runs)
            torch.cuda.synchronize(self.dev)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": f"compile: {type(e).__name__}: {e}"[:600]}
        self.engines[key] = cfg
        res = self._isa_resources(t0 - 1.0)
        if self.rank == 0 and self.isa_dir and cfg.get("arm") != PROD:
            keep = os.path.join(self.isa_dir, "by_key")
            os.makedirs(keep, exist_ok=True)
            for path in glob.glob(
                os.path.join(self.isa_dir, "**", "*final_isa.s"), recursive=True
            ):
                if os.path.getmtime(path) >= t0 - 1.0 and "by_key" not in path:
                    name = hashlib.sha1(f"{key}|{prob}".encode()).hexdigest()[:12]
                    with open(path) as src, open(
                        os.path.join(keep, name + ".s"), "w"
                    ) as dst:
                        dst.write(f"; key {key} prob {prob}\n" + src.read())
        return {"ok": True, "seconds": round(time.time() - t0, 2), "resources": res}

    # -- check ------------------------------------------------------------
    def check(self, key, cfg, probs, faults=(), is_default=False):
        torch = self.torch
        rows = []
        for M, nvb in probs:
            P = self.data[M]
            # a call on other data first (negated partials, prefix and bank unchanged): a kernel that reads
            # anything stale from an earlier call (caches, flags, tmp) then fails the graded call below
            P["inp"].neg_()
            self._call(cfg, M, nvb)
            P["inp"].neg_()
            self.torch.cuda.synchronize(self.dev)
            for name in ("out", "pout"):
                P[name].fill_(float("nan"))
                P[name + "_full"][M:].fill_(SENT_VAL)
            self._call(cfg, M, nvb, faults)
            torch.cuda.synchronize(self.dev)
            if "disp2_1elem" in faults:
                o = P["out"].view(-1)
                i = int(o.float().abs().argmax())
                o[i : i + 1] = (o[i : i + 1].view(torch.int16) + 2).view(torch.bfloat16)
            if "prefix_1step" in faults:
                p = P["pout"].view(-1)
                p[7:8] = (p[7:8].view(torch.int16) + 1).view(torch.bfloat16)
            if "oob_write" in faults:
                P["out_full"][M, 3] = 0.0
            local = {
                "nan": bool(
                    torch.isnan(P["out"].float()).any()
                    or torch.isnan(P["pout"].float()).any()
                ),
                "sentinel_ok": all(
                    bool((P[n + "_full"][M:] == SENT_VAL).all())
                    for n in ("out", "pout")
                ),
                "inputs_ok": self._in_hash(P) == P["in_hash"],
                "h_out": self._hash(P["out"]),
                "h_pout": self._hash(P["pout"]),
            }
            g = [None] * WORLD
            self.dist.all_gather_object(g, local, group=self.group)
            if not all(x["inputs_ok"] for x in g):
                del self.data[M]
                self.setup([M])
                P = self.data[M]
            if self.rank == 0:
                rows.append(self._grade(key, (M, nvb), P, g, is_default and not faults))
        return rows

    def _ref(self, P, nvb):
        torch = self.torch
        pref = (P["prefix_in"].float() + P["exact_sum"].to(torch.bfloat16).float()).to(
            torch.bfloat16
        )
        cand = torch.cat([P["bank"][:, :nvb], pref[:, None]], 1).double()
        score = (cand * P["cw"].double()).sum(-1) / torch.sqrt(
            (cand * cand).sum(-1) / H + SEPS
        )
        w = torch.softmax(score, -1)
        mix = (w[..., None] * cand).sum(1)
        ref = (
            mix
            / torch.sqrt((mix * mix).sum(-1, keepdim=True) / H + OEPS)
            * P["owf"].double()
        )
        return pref, ref

    def _metrics(self, out, pout, pref, ref):
        torch = self.torch
        d = out.double() - ref
        rnd = ref.to(torch.bfloat16)
        return {
            "out_max_abs": float(d.abs().max()),
            "out_rel_l2": float(d.norm() / ref.norm()),
            "out_miss_frac": float((out != rnd).double().mean()),
            "out_bias": float((d * torch.sign(ref)).mean() / ref.abs().mean()),
            "pout_exact_frac": float((pout == pref).double().mean()),
            "pout_max_abs": float((pout.float() - pref.float()).abs().max()),
        }

    def _grade(self, key, prob, P, g, is_default=False):
        M, nvb = prob
        r0 = g[0]
        row = {"M": M, "nvb": nvb, "ok": False}
        why = []
        if any(x["nan"] for x in g):
            why.append("NaN left in an output")
        if not all(x["sentinel_ok"] for x in g):
            why.append("write past the last row")
        if not all(x["inputs_ok"] for x in g):
            why.append("an input was modified")
        if not all(
            x["h_out"] == r0["h_out"] and x["h_pout"] == r0["h_pout"] for x in g
        ):
            why.append("ranks disagree")
        if why:
            row["why"] = "; ".join(why)
            return row
        pref, ref = self._ref(P, nvb)
        m = self._metrics(P["out"], P["pout"], pref, ref)
        row.update(
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}
        )
        if key == PROD:
            self.prod_ref[prob] = dict(m, h_out=r0["h_out"], h_pout=r0["h_pout"])
            row["ok"] = True
            return row
        b = self.prod_ref.get(prob)
        if b is None:
            row["why"] = "no gated prodca reference for this problem"
            return row
        row["pout_bitwise_eq_prod"] = r0["h_pout"] == b["h_pout"]
        row["out_bitwise_eq_prod"] = r0["h_out"] == b["h_out"]
        if is_default:
            self.def_ref[prob] = (r0["h_out"], r0["h_pout"])
        elif prob in self.def_ref:
            row["bitwise_eq_default"] = (r0["h_out"], r0["h_pout"]) == self.def_ref[
                prob
            ]
        if (
            m["pout_exact_frac"] < b["pout_exact_frac"] - 1e-7
            or m["pout_max_abs"] > 1.5 * b["pout_max_abs"] + 1e-30
        ):
            why.append(
                f"prefix_out {m['pout_exact_frac']:.6f}/{m['pout_max_abs']:.4g} vs prod "
                f"{b['pout_exact_frac']:.6f}/{b['pout_max_abs']:.4g}"
            )
        if m["out_rel_l2"] > 1.10 * b["out_rel_l2"]:
            why.append(
                f"out rel-L2 {m['out_rel_l2']:.4g} > 1.10 x prod {b['out_rel_l2']:.4g}"
            )
        if m["out_max_abs"] > 1.5 * b["out_max_abs"]:
            why.append(
                f"out max-abs {m['out_max_abs']:.4g} > 1.5 x prod {b['out_max_abs']:.4g}"
            )
        if m["out_miss_frac"] > 1.5 * b["out_miss_frac"] + 0.002:
            why.append(
                f"out miss {m['out_miss_frac']:.4g} > 1.5 x prod {b['out_miss_frac']:.4g} + 0.002"
            )
        if abs(m["out_bias"]) > 2 * abs(b["out_bias"]) + 1e-4:
            why.append(f"out bias {m['out_bias']:.3g} vs prod {b['out_bias']:.3g}")
        row["ok"] = not why
        if why:
            row["why"] = "; ".join(why)
        return row

    # -- measure ----------------------------------------------------------
    def _graphs(self, key, prob, inner):
        torch = self.torch
        gk = (key, prob)
        got = self.graphs.get(gk)
        if got is not None and got[2] == inner:
            return got
        cfg = self.engines[key]
        M, nvb = prob
        self._call(cfg, M, nvb)
        torch.cuda.synchronize(self.dev)
        st = torch.cuda.Stream(self.dev)
        st.wait_stream(torch.cuda.current_stream(self.dev))
        g1, gI = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1, stream=st):
            self._call(cfg, M, nvb)
        with torch.cuda.graph(gI, stream=st):
            for _ in range(inner):
                self._call(cfg, M, nvb)
        torch.cuda.current_stream(self.dev).wait_stream(st)
        torch.cuda.synchronize(self.dev)
        self.graphs[gk] = (g1, gI, inner)
        return self.graphs[gk]

    def measure(self, arms, prob, reps, warmup, inner, orders):
        torch, dist = self.torch, self.dist
        prob = tuple(prob)
        gr = [self._graphs(k, prob, inner) for k in arms]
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

    def stress(self, keys, prob, iters, inner, probs=None):
        """Same-bits stress: per iteration new partials (random sign per row and rank) and new bank / prefix (random
        sign per bank row and per prefix row, the same on every rank: they are replicated), so the bpre workspace and
        S both change every call; every key's graph replayed (inner calls back to back), out / pout hashes after it.
        probs (mixm): iteration i runs problem probs[i % len(probs)], so a slot sees M change from call to call.
        Inputs restored at the end."""
        torch = self.torch
        plist = [tuple(p) for p in (probs or [prob])]
        saved = {}
        for pr in plist:
            Pq = self.data[pr[0]]
            if pr[0] not in saved:
                saved[pr[0]] = (
                    Pq["inp"].clone(),
                    Pq["bank"].clone(),
                    Pq["prefix_in"].clone(),
                )
        grs = {pr: [self._graphs(k, pr, max(inner, 1)) for k in keys] for pr in plist}
        g = torch.Generator(device=self.dev).manual_seed(4242 + self.rank)
        g2 = torch.Generator(device=self.dev).manual_seed(4343)
        hashes = []
        for it_ in range(iters):
            prob = plist[it_ % len(plist)]
            M, _nvb = prob
            P = self.data[M]
            inp0, bank0, pre0 = saved[M]
            gr = grs[prob]
            sgn = (
                torch.randint(0, 2, (M, 1), device=self.dev, generator=g) * 2 - 1
            ).to(torch.bfloat16)
            P["inp"].copy_(inp0 * sgn)
            bs = (
                torch.randint(
                    0, 2, (M, bank0.shape[1], 1), device=self.dev, generator=g2
                )
                * 2
                - 1
            ).to(bank0.dtype)
            P["bank"].copy_(bank0 * bs)
            ps = (
                torch.randint(0, 2, (M, 1), device=self.dev, generator=g2) * 2 - 1
            ).to(pre0.dtype)
            P["prefix_in"].copy_(pre0 * ps)
            hs = []
            for g1, gI, _n in gr:
                P["out"].fill_(float("nan"))
                P["pout"].fill_(float("nan"))
                torch.cuda.synchronize(self.dev)
                self.dist.barrier(group=self.group)
                (g1 if inner <= 1 else gI).replay()
                torch.cuda.synchronize(self.dev)
                hs.append([self._hash(P["out"]), self._hash(P["pout"])])
            hashes.append(hs)
        for Mq, (i0, b0, p0) in saved.items():
            self.data[Mq]["inp"].copy_(i0)
            self.data[Mq]["bank"].copy_(b0)
            self.data[Mq]["prefix_in"].copy_(p0)
        torch.cuda.synchronize(self.dev)
        return hashes

    def tsdump(self, key, prob, inner):
        """ts diagnostic: warm replays, then one call with the stamp region zeroed; returns [nwg][TS_EV] stamps"""
        torch = self.torch
        from ar_2stage_flydsl import TS_EV, TS_OFF

        _g1, gI, _n = self._graphs(key, tuple(prob), max(inner, 1))
        for _ in range(3):
            gI.replay()
        cfg = self.engines[key]
        fz = self.fzs[int(cfg.get("data_mem", 0))]
        nwg = int(cfg["nwg"])
        reg = fz.flags[TS_OFF : TS_OFF + nwg * TS_EV * 2]
        torch.cuda.synchronize(self.dev)
        reg.zero_()
        torch.cuda.synchronize(self.dev)
        self.dist.barrier(group=self.group)
        gI.replay()  # back-to-back calls: the stamps left are the last call's (steady state, ranks in step)
        torch.cuda.synchronize(self.dev)
        return reg.view(torch.int64).view(nwg, TS_EV).cpu().tolist()

    def drop_graphs(self, keep):
        for gk in [gk for gk in self.graphs if gk[0] not in keep]:
            del self.graphs[gk]
        self.torch.cuda.synchronize(self.dev)
        return True


def _execute(w, cmd):
    op = cmd["op"]
    try:
        if op == "setup":
            return {"ok": True, "times": w.setup(cmd["Ms"])}
        if op == "compile":
            return w.compile(cmd["key"], cmd["cfg"], tuple(cmd["prob"]))
        if op == "check":
            return {
                "ok": True,
                "rows": w.check(
                    cmd["key"],
                    cmd["cfg"],
                    [tuple(p) for p in cmd["probs"]],
                    tuple(cmd.get("faults", ())),
                    bool(cmd.get("is_default")),
                ),
            }
        if op == "measure":
            return {
                "ok": True,
                "samples": w.measure(
                    cmd["arms"],
                    cmd["prob"],
                    cmd["reps"],
                    cmd["warmup"],
                    cmd["inner"],
                    cmd["orders"],
                ),
            }
        if op == "stress":
            return {
                "ok": True,
                "hashes": w.stress(
                    cmd["keys"],
                    cmd["prob"],
                    cmd["iters"],
                    cmd["inner"],
                    cmd.get("probs"),
                ),
            }
        if op == "ts":
            return {"ok": True, "ts": w.tsdump(cmd["key"], cmd["prob"], cmd["inner"])}
        if op == "drop_graphs":
            return {"ok": w.drop_graphs(set(cmd["keep"]))}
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
    while True:
        obj = [None]
        w.dist.broadcast_object_list(obj, src=0, group=w.group)
        cmd = obj[0]
        res = _execute(w, cmd)
        allres = [None] * WORLD
        w.dist.all_gather_object(allres, res, group=w.group)
        if cmd["op"] == "stop":
            return


# ------------------------------------------------------------- controller side
class Controller:
    def __init__(self, comm, args, log):
        self.comm, self.args, self.log = comm, args, log
        self.prob = (args.M, args.nvb)
        self.probs = [self.prob] + [(m, args.nvb) for m in args.edge if m != args.M]
        self.base_cfg = default_cfg(args.M)
        self.base_key = cfg_key(self.base_cfg)
        self.salt_cfg = dict(self.base_cfg, _salt=1)
        self.salt_key = cfg_key(self.salt_cfg)
        self.checked = set()
        self.failed = {}
        self.cfgs = {PROD: {"arm": PROD}}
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
        Ms = sorted({p[0] for p in self.probs})
        res = self.comm.run({"op": "setup", "Ms": Ms})
        ok, why = self._all_ok(res, "setup")
        if not ok:
            raise RuntimeError(why + "\n" + str(res[0].get("tb", "")))
        self.log(f"setup problems {self.probs}: {res[0]['times']}")

    def ensure(self, key, cfg):
        """Compile (every problem of the gate) and check; (ok, detail, resources)."""
        self.cfgs[key] = cfg
        if key in self.failed:
            return False, self.failed[key], {}
        if key in self.checked:
            return True, "", {}
        resources = {}
        seconds = 0.0
        # the tuned problem's kernel (resources from its ISA); the edge problems' kernels compile in the check
        res = self.comm.run(
            {"op": "compile", "key": key, "cfg": cfg, "prob": list(self.prob)}
        )
        ok, why = self._all_ok(res, "compile")
        if not ok:
            self.failed[key] = why
            self.event(kind="compile_fail", key=key, detail=why)
            return False, why, {}
        for r in res:
            for k, v in (r.get("resources") or {}).items():
                resources[k] = max(resources.get(k, 0), v)
        seconds += max(r.get("seconds", 0.0) for r in res)
        res = self.comm.run(
            {
                "op": "check",
                "key": key,
                "cfg": cfg,
                "probs": [list(p) for p in self.probs],
                "is_default": key == self.base_key,
            }
        )
        ok, why = self._all_ok(res, "check")
        if not ok:
            self.event(kind="check_error", key=key, detail=why, tb=res[0].get("tb"))
            self.failed[key] = why
            return False, why, resources
        rows = res[0]["rows"]
        self.event(
            kind="check", key=key, rows=rows, resources=resources, compile_s=seconds
        )
        bad = [r for r in rows if not r["ok"]]
        if bad:
            why = f"M={bad[0]['M']} nvb={bad[0]['nvb']}: {bad[0].get('why')}"
            self.failed[key] = why
            return False, why, resources
        self.checked.add(key)
        return True, "", dict(resources, compile_s=seconds)

    def measure_arms(self, arms, reps, warmup, inner):
        for k in dict.fromkeys(arms):
            ok, why, _ = self.ensure(k, self.cfgs[k])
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
                "prob": list(self.prob),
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
        keep = {self.base_key, self.salt_key, PROD}
        if len(self.comm.w.graphs) > 64:
            self.comm.run({"op": "drop_graphs", "keep": sorted(keep)})
        return samples

    def backend(self):
        from aiter.utility.tuning_search import CallableBackend, CompileOutcome

        def compile_(config, key):
            cfg = derive_cfg(
                self.args.space,
                dict(self.base_cfg, **{k: config[k] for k in KNOBS if k in config}),
            )
            k = cfg_key(cfg)
            ok, why, res = self.ensure(k, cfg)
            if not ok and why.startswith("compile"):
                return CompileOutcome(False, detail=why, resources=res)
            return CompileOutcome(
                True,
                artifact={"key": k, "ok": ok, "why": why},
                resources=res,
                seconds=float(res.get("compile_s", 0.0) if res else 0.0),
            )

        def check(config, key, artifact):
            if not artifact["ok"]:
                return False, artifact["why"]
            return True, ""

        def measure_batch(items, fidelity):
            keys = [a["key"] for (_c, _k, a) in items]
            arms = keys + [self.base_key, self.salt_key, PROD]
            labels = list(range(len(keys))) + ["AA_base", "AA_salt", PROD]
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
            aa = {
                "batch": self.batch_no,
                "AA_salt_over_AA_base": med[-2] / med[-3],
                "prod_over_AA_base": med[-1] / med[-3],
            }
            with open(self.aa_path, "a") as f:
                f.write(json.dumps(aa) + "\n")
            self.log(
                f"batch {self.batch_no}: "
                + ", ".join(f"{a}={m*1000:.1f}us" for a, m in zip(labels, med))
            )
            return s[: len(keys)]

        def measure(config, key, artifact, fidelity):
            return measure_batch([(config, key, artifact)], fidelity)[0]

        env = {
            "toolchain": {
                "src_id": src_id(),
                "prob": self.prob,
                "edges": self.probs[1:],
                "inner": self.args.inner,
                "world": WORLD,
            }
        }
        return CallableBackend(
            compile_, check, measure, measure_batch=measure_batch, environment=env
        )


def build_space(name, M):
    from aiter.utility.tuning_search import Param, SearchSpace

    if name == "g1":
        # round 1: the existing geometry levers only (workgroups, waves, prefetch depth, waves-per-EU floor)
        params = (
            Param.ordinal("nwg", (64, 128, 192, 256, 384, 512, 768, 1024)),
            Param.ordinal("nwaves", (1, 2, 4, 7, 8, 14, 16)),
            Param.ordinal("pf", (0, 1, 2, 3, 4)),
            Param.ordinal("wpe", (0, 1, 2, 4)),
        )
        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=resident_ok
        )
    if name == "k1":
        # round 2: geometry x the new knobs
        params = (
            Param.ordinal("nwg", (128, 192, 256, 384, 512, 1024)),
            Param.ordinal("nwaves", (2, 4, 7, 8, 14)),
            Param.ordinal("wpe", (0, 1, 2, 4)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 1, 2)),
            Param.boolean("rs_direct"),
            Param.ordinal("rs_unroll", (0, 2, 4)),
            Param.boolean("ps_round"),
            Param.boolean("two_pass"),
            Param.boolean("pre_bank"),
            Param.categorical("sched", (0, 2, 5)),
        )

        def ok(c):
            if int(c["rs_unroll"]) and not c["rs_direct"]:
                return False
            return resident_ok(c)

        return SearchSpace(params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok)
    if name == "k2":
        # round 3: the row_map=2 base (the k1 knobs) plus the row-wise structural levers (split, pipe)
        params = (
            Param.ordinal("nwg", (128, 192, 256, 384, 512)),
            Param.ordinal("nwaves", (2, 4, 7, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.boolean("two_pass"),
            Param.boolean("pre_bank"),
            Param.boolean("rs_direct"),
            Param.ordinal("pipe", (0, 2, 3)),
            Param.ordinal("split", (0, 1, 2, 3)),
            Param.ordinal("split_g", (0, 2, 4)),
            Param.categorical("sched", (0, 5)),
        )

        def ok2(c):
            rowwise = int(c["pipe"]) or int(c["split"])
            if int(c["pipe"]) and int(c["split"]):
                return False
            if rowwise and (int(c["row_map"]) or c["pre_bank"] or c["rs_direct"]):
                return False
            if int(c["split_g"]) and not int(c["split"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok2
        )
    if name in ("k3", "k4"):
        # round 4: the row_map=2 base plus rs_wgs / pf_s (per-phase geometry, S lookahead) and the earlier knobs;
        # k4 = k3 + row_map=3 (owner rotated per turn)
        params = (
            Param.ordinal("nwg", (128, 192, 256, 320, 384, 448, 512)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2, 3) if name == "k4" else (0, 2)),
            Param.boolean("pf_s"),
            Param.ordinal("rs_wgs", (0, 64, 96, 128, 192)),
            Param.boolean("two_pass"),
            Param.boolean("pre_bank"),
            Param.ordinal("split", (0, 1)),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
        ) + ((Param.categorical("data_mem", (0, 1)),) if name == "k4" else ())

        def ok3(c):
            if int(c["row_map"]) == 3 and int(c["nwg"]) % WORLD:
                return False
            if int(c["rs_wgs"]) and int(c["rs_wgs"]) >= int(c["nwg"]):
                return False
            if c["pf_s"] and c["pre_bank"]:
                return False
            if int(c["split"]) and (
                int(c["row_map"]) or c["pre_bank"] or c["pf_s"] or int(c["rs_wgs"])
            ):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok3
        )
    if name == "k5":
        # round 6: the k4 winners' base (row_map=2, rs_wgs, data_mem=1) plus the phase-2 gather copiers (ag,
        # ag_sync, ag_rows), re-sweeping geometry and the per-phase workgroup counts with them
        params = (
            Param.ordinal("nwg", (256, 320, 384, 448, 512)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 64, 96, 128, 192)),
            Param.ordinal("ag", (0, 32, 48, 64, 96, 128)),
            Param.categorical("ag_sync", (0, 1)),
            Param.ordinal("ag_rows", (0, 2)),
            Param.categorical("pf_s", (0, 2)),
            Param.ordinal("cpin", (0, 4, 8, 16)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok5(c):
            if int(c["rs_wgs"]) and int(c["rs_wgs"]) >= int(c["nwg"]):
                return False
            if int(c["ag"]) and int(c["ag"]) >= int(c["nwg"]) // 2:
                return False
            if not int(c["ag"]) and (int(c["ag_sync"]) or int(c["ag_rows"])):
                return False
            if int(c["ag"]) and int(c["pf_s"]):
                return False
            if int(c["cpin"]) and not int(c["rs_wgs"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok5
        )
    if name == "k6":
        # round 7: the stagger lever (stag) re-swept with geometry, per-phase workgroups and the read-loop knobs
        # (nwg must contain the fused default's 128: the baseline genome is encoded in the same space)
        params = (
            Param.ordinal("nwg", (128, 256, 320, 384, 448, 512)),
            Param.ordinal("nwaves", (2, 4)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 64, 96, 128, 192)),
            Param.ordinal("stag", (0, 2, 4, 7, 10, 14)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok6(c):
            if int(c["rs_wgs"]) and int(c["rs_wgs"]) >= int(c["nwg"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok6
        )
    if name == "k7":
        # round 8: bank partials in the reduce-scatter's idle workgroups (bpre), the phase-2 workgroup count (p2_wgs)
        # and the own-rows copy-in skip (cpown), re-swept with geometry, per-phase workgroups and stag
        params = (
            Param.ordinal("nwg", (128, 256, 320, 384, 448, 512)),
            Param.ordinal("nwaves", (2, 4)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 64, 96, 128, 192)),
            Param.boolean("bpre"),
            Param.ordinal("p2_wgs", (0, 96, 128, 192, 256, 320)),
            Param.boolean("cpown"),
            Param.ordinal("stag", (0, 2, 4, 7, 10)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok7(c):
            if int(c["rs_wgs"]) and int(c["rs_wgs"]) >= int(c["nwg"]):
                return False
            if int(c["p2_wgs"]) and int(c["p2_wgs"]) >= int(c["nwg"]):
                return False
            if c["bpre"] and (not int(c["rs_wgs"]) or c["two_pass"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok7
        )
    if name == "k8":
        # round 9: k7 without p2_wgs (lost) plus rs_off (which bids run the reduce-scatter, so it does not share CUs
        # with the bpre helpers) and 8-wave workgroups
        params = (
            Param.ordinal("nwg", (128, 192, 256, 320, 384, 448, 512)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 48, 64, 96, 128)),
            Param.ordinal("rs_off", (0, 64, 128, 160, 192, 256)),
            Param.boolean("bpre"),
            Param.boolean("cpown"),
            Param.ordinal("stag", (0, 2, 4, 7)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok8(c):
            rw, ro, nwg = int(c["rs_wgs"]), int(c["rs_off"]), int(c["nwg"])
            if rw and rw >= nwg:
                return False
            if ro and (not rw or ro + rw > nwg):
                return False
            if c["bpre"] and (not rw or c["two_pass"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok8
        )
    if name == "k9":
        # round 10: k8 plus the in-kernel chunked copy-in with light sync (cpq, cpq_l)
        params = (
            Param.ordinal("nwg", (128, 192, 256, 320, 384, 448)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 32, 40, 48, 64, 96, 128)),
            Param.ordinal("rs_off", (0, 64, 128, 160, 192)),
            Param.boolean("bpre"),
            Param.boolean("cpown"),
            Param.ordinal("cpq", (0, 2, 4, 8)),
            Param.boolean("cpq_l"),
            Param.ordinal("stag", (0, 2, 4, 7)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok9(c):
            rw, ro, nwg = int(c["rs_wgs"]), int(c["rs_off"]), int(c["nwg"])
            if rw and rw >= nwg:
                return False
            if ro and (not rw or ro + rw > nwg):
                return False
            if c["bpre"] and (not rw or c["two_pass"]):
                return False
            if int(c["cpq"]) and not rw:
                return False
            if c["cpq_l"] and (not int(c["cpq"]) or int(c["data_mem"]) != 1):
                return False
            if c["cpown"] and int(c["cpq"]):
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok9
        )
    if name == "k10":
        # round 11 (iter_003): k9 without cpown (cpq_l wins everywhere) plus the light end sync / grid barrier (lsync
        # 2 with the uncached workspace ws_uc, or 3 with the cached one and the helpers' agent release), p2_wgs (fewer read-phase workgroups: the xGMI pull rate
        # falls once more bytes are in flight than ~98 KB per link) and nwg 160 / 224
        params = (
            Param.ordinal("nwg", (128, 160, 192, 224, 256, 320, 384)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2, 3)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 32, 40, 48, 64, 96, 128)),
            Param.ordinal("rs_off", (0, 64, 128, 160, 192)),
            Param.boolean("bpre"),
            Param.ordinal("cpq", (0, 2, 4, 8)),
            Param.boolean("cpq_l"),
            Param.categorical("lsync", (0, 2, 3)),
            Param.boolean("ws_uc"),
            Param.ordinal("p2_wgs", (0, 96, 128, 160, 192)),
            Param.ordinal("stag", (0, 2, 4, 7)),
            Param.boolean("two_pass"),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
            Param.categorical("data_mem", (0, 1)),
        )

        def ok10(c):
            rw, ro, nwg = int(c["rs_wgs"]), int(c["rs_off"]), int(c["nwg"])
            if rw and rw >= nwg:
                return False
            if ro and (not rw or ro + rw > nwg):
                return False
            if c["bpre"] and (not rw or c["two_pass"]):
                return False
            if int(c["cpq"]) and not rw:
                return False
            if c["cpq_l"] and (not int(c["cpq"]) or int(c["data_mem"]) != 1):
                return False
            if int(c["lsync"]) and int(c["data_mem"]) != 1:
                return False
            if c["ws_uc"] and not c["bpre"]:
                return False
            if int(c["lsync"]) == 2 and c["bpre"] and not c["ws_uc"]:
                return False
            if int(c["lsync"]) == 3 and c["ws_uc"]:
                return False
            p2 = int(c["p2_wgs"])
            if p2 and p2 >= nwg:
                return False
            return resident_ok(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok10
        )
    if name == "k11":
        # round 12 (iter_004): k10 plus own (per-owner readiness instead of the end sync + grid barrier, light sync
        # as lsync; needs data_mem=1, row_map=2 with nwg / p2_wgs multiples of 4, so no stag, no lsync)
        k10 = build_space("k10", M)
        params = tuple(k10.params) + (Param.boolean("own"),)

        def ok11(c):
            if c["own"]:
                if (
                    int(c["data_mem"]) != 1
                    or int(c["row_map"]) != 2
                    or int(c["lsync"])
                    or int(c["stag"])
                ):
                    return False
                if int(c["nwg"]) % WORLD or int(c["p2_wgs"]) % WORLD:
                    return False
                c = dict(
                    c, lsync=3 if (c["bpre"] and not c["ws_uc"]) else 2
                )  # own's sync needs what lsync needs
            return k10._is_valid(c)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok11
        )
    if name == "k12":
        # round 13 (iter_004): the own=4 + gs + gsd + rsd family (per-owner readiness with counters, S streamed into
        # the local registered buffer by the reduce-scatter workgroups, dynamic copier / reduce-scatter items) with
        # the geometry around it; lsync configs stay reachable (own=0)
        k10 = build_space("k10", M)
        params = (
            Param.ordinal("nwg", (128, 160, 192, 224, 256, 320)),
            Param.ordinal("nwaves", (2, 4, 8)),  # 2: the M=1024 default is 256x2
            Param.ordinal("pf", (0, 1, 2)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 32, 40, 48, 56, 64)),
            Param.ordinal("rs_off", (0, 64, 128)),
            Param.boolean("bpre"),
            Param.ordinal("cpq", (0, 4, 8, 16)),
            Param.boolean("cpq_l"),
            Param.categorical("data_mem", (0, 1)),
            Param.boolean("ws_uc"),
            Param.categorical("lsync", (0, 2, 3)),
            Param.categorical("own", (0, 4)),
            Param.ordinal("gs", (0, 2, 4, 8)),
            Param.boolean("gsd"),
            Param.ordinal("rsd", (0, 2, 4, 8)),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2)),
        )

        def ok12(c):
            if int(c["own"]):
                if (
                    int(c["data_mem"]) != 1
                    or int(c["row_map"]) != 2
                    or int(c["lsync"])
                    or int(c["nwg"]) % WORLD
                ):
                    return False
                if not (c["bpre"] and int(c["rs_wgs"]) and int(c["cpq"])):
                    return False
                if int(c["rs_wgs"]) > int(c["nwaves"]) * 64:
                    return False
            if int(c["gs"]) and not int(c["own"]):
                return False
            if c["gsd"] and not int(c["gs"]):
                return False
            if int(c["rsd"]) and not int(c["own"]):
                return False
            k = dict(c, p2_wgs=0, stag=0, two_pass=False)
            for n in ("own", "gs", "gsd", "rsd"):
                k.pop(n)
            if int(c["own"]):
                k["lsync"] = 3 if (c["bpre"] and not c["ws_uc"]) else 2
            return k10._is_valid(k)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok12
        )
    if name == "k13":
        # round 14 (iter_005): k12 + ovl (threshold overlap of the copy start with the reduce-scatter tail) and finer
        # workgroup counts around the 160x8 best
        k12 = build_space("k12", M)
        params = tuple(
            (
                Param.ordinal("nwg", (128, 144, 160, 176, 192, 224, 256, 320))
                if p.name == "nwg"
                else p
            )
            for p in k12.params
        ) + (
            Param.ordinal("ovl", (0, 1, 2, 4)),
        )

        def ok13(c):
            if int(c["ovl"]) and not (
                int(c["own"]) and int(c["gs"]) and c["gsd"] and int(c["rsd"])
            ):
                return False
            k = dict(c)
            k.pop("ovl")
            return k12._is_valid(k)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok13
        )
    if name == "k14":
        # round 15 (iter_005): k13 + gpf (readers' loads before the chunk wait) + pm (M-independent counters)
        k13 = build_space("k13", M)
        params = tuple(k13.params) + (Param.boolean("gpf"), Param.boolean("pm"))

        def ok14(c):
            if c["gpf"] and not (int(c["gs"]) and c["bpre"]):
                return False
            if c["pm"] and not (
                int(c["own"]) and (int(c["gs"]) or int(c["rsd"])) and c["bpre"]
            ):
                return False
            k = dict(c)
            k.pop("gpf")
            k.pop("pm")
            return k13._is_valid(k)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=ok14
        )
    if name == "t8":
        # TP8 round 1 (2026-11-30): at TP8 the TP4 iteration-001 config 384x4 row_map2 rs_wgs96 data_mem1 stag7 sched5
        # wpe2 is the best measured (mini-e2e 0.874x production) and the late TP4 levers (own / gs / ovl) lost (0.98x),
        # so geometry (nwg multiples of 8 plus the default's 128, nwaves, rs_wgs, rs_off, stag) and the cheap knobs
        # (bpre, cpown, cpq, cpq_l, lsync, ws_uc, sched, wpe, pf) are re-searched around it, own / gs / gsd / rsd / ovl /
        # gpf kept reachable
        params = (
            Param.ordinal("nwg", (128, 192, 256, 320, 384, 448, 512, 640, 768)),
            Param.ordinal("nwaves", (2, 4, 8)),
            Param.ordinal("pf", (0, 1, 2)),
            Param.categorical("row_map", (0, 2)),
            Param.ordinal("rs_wgs", (0, 48, 64, 80, 96, 112, 128, 160, 192, 256)),
            Param.ordinal("rs_off", (0, 64, 128, 192, 256)),
            Param.ordinal("stag", (0, 2, 4, 7, 10, 14)),
            Param.categorical("sched", (0, 5)),
            Param.ordinal("wpe", (0, 2, 4)),
            Param.categorical("data_mem", (0, 1)),
            Param.boolean("bpre"),
            Param.boolean("cpown"),
            Param.ordinal("cpq", (0, 4, 8, 16)),
            Param.boolean("cpq_l"),
            Param.categorical("lsync", (0, 2, 3)),
            Param.boolean("ws_uc"),
            Param.categorical("own", (0, 4)),
            Param.ordinal("gs", (0, 4, 8)),
            Param.boolean("gsd"),
            Param.ordinal("rsd", (0, 4, 8)),
            Param.ordinal("ovl", (0, 2)),
            Param.boolean("gpf"),
        )
        k10 = build_space("k10", M)

        def okt8(c):
            rw, nwg = int(c["rs_wgs"]), int(c["nwg"])
            if c["cpown"] and int(c["cpq"]):
                return False
            if int(c["own"]):
                if (
                    int(c["data_mem"]) != 1
                    or int(c["row_map"]) != 2
                    or int(c["lsync"])
                    or nwg % WORLD
                ):
                    return False
                if int(c["stag"]) or c["cpown"]:
                    return False
                if not (c["bpre"] and rw and int(c["cpq"])):
                    return False
                if rw > int(c["nwaves"]) * 64:
                    return False
            if int(c["gs"]) and not int(c["own"]):
                return False
            if c["gsd"] and not int(c["gs"]):
                return False
            if int(c["rsd"]) and not int(c["own"]):
                return False
            if int(c["ovl"]) and not (
                int(c["own"]) and int(c["gs"]) and c["gsd"] and int(c["rsd"])
            ):
                return False
            if c["gpf"] and not (int(c["gs"]) and c["bpre"]):
                return False
            k = {
                n: c[n]
                for n in (
                    "nwg",
                    "nwaves",
                    "pf",
                    "row_map",
                    "rs_wgs",
                    "rs_off",
                    "bpre",
                    "cpq",
                    "cpq_l",
                    "lsync",
                    "ws_uc",
                    "stag",
                    "sched",
                    "wpe",
                    "data_mem",
                )
            }
            k.update(p2_wgs=0, two_pass=False)
            if int(c["own"]):
                k["lsync"] = 3 if (c["bpre"] and not c["ws_uc"]) else 2
                k["stag"] = 0
            return k10._is_valid(k)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=okt8
        )
    if name == "t8b":
        # TP8 round 2 (iter_000): t8 without the light-sync sub-knobs as separate genes: cpq_l is on whenever cpq is
        # (data_mem=1) and ws_uc whenever bpre runs with lsync 1/2 (derive_cfg), because a hill step could not reach
        # cpq + cpq_l (cpq_l alone is invalid) and the hand-made cpq8 cpq_l variant of the t8 optimum won 12 us
        # (runs/1130_065929_exact8_ab2_variants_M4096_v8); finer nwg / rs_wgs / stag around 512x4 rs160 stag4
        t8 = build_space("t8", M)
        finer = {
            "nwg": (128, 192, 256, 320, 384, 448, 480, 512, 544, 576, 640, 768),
            "rs_wgs": (0, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
            "stag": (0, 1, 2, 3, 4, 5, 7, 10),
            "cpq": (0, 2, 4, 8, 16),
        }
        params = tuple(
            Param.ordinal(p.name, finer[p.name]) if p.name in finer else p
            for p in t8.params
            if p.name not in ("cpq_l", "ws_uc")
        )

        def okt8b(c):
            return t8._is_valid(derive_cfg("t8b", dict(c, cpq_l=False, ws_uc=False)))

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=okt8b
        )
    if name == "t8c":
        # TP8 iter_001: t8b plus the read-phase knobs the t8 / t8b searches could not reach: p2d (dynamic read-phase
        # rows, 0.6349x vs 0.6491x without it in a gated A/B, runs/1130_075036_exact8_ab8_p2d_M4096_v8), two_pass,
        # ps_last and stag_g (0 = the kernel's default of 4 start groups)
        t8b = build_space("t8b", M)
        params = tuple(t8b.params) + (
            Param.boolean("p2d"),
            Param.boolean("two_pass"),
            Param.boolean("ps_last"),
            Param.categorical("stag_g", (0, 2, 8, 16)),
        )

        def okt8c(c):
            if c["p2d"] and int(c["own"]):
                return False
            if c["two_pass"] and (c["ps_last"] or c["bpre"]):
                return False
            if c["ps_last"] and c["bpre"]:
                return False
            if int(c["stag_g"]) and not int(c["stag"]):
                return False
            if (c["two_pass"] or c["ps_last"] or int(c["stag_g"])) and int(c["own"]):
                return False
            k = {
                n: c[n] for n in c if n not in ("p2d", "two_pass", "ps_last", "stag_g")
            }
            return t8b._is_valid(k)

        return SearchSpace(
            params, name=f"exact_attn_res_tp{WORLD}_{name}", is_valid=okt8c
        )
    raise ValueError(name)


def derive_cfg(space, c):
    """Knobs set from others in a space (t8b: cpq_l with cpq on the uncached heap, ws_uc with bpre + lsync 1/2)."""
    if space not in ("t8b", "t8c"):
        return c
    c = dict(c)
    if int(c.get("cpq", 0)) and int(c.get("data_mem", 0)) == 1:
        c["cpq_l"] = True if isinstance(c.get("cpq_l", False), bool) else 1
    if c.get("bpre") and int(c.get("lsync", 0)) in (1, 2):
        c["ws_uc"] = True if isinstance(c.get("ws_uc", False), bool) else 1
    return c


def stats_pairs(a, b):
    from aiter.utility.tuning_search.stats import paired_t_greater

    r = [x / y for x, y in zip(a, b)]
    n = len(r)
    m = sum(r) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / max(1, n - 1))
    tcrit = 2.0 if n >= 30 else 2.1
    logs = [math.log(x) for x in r]
    p_gt = paired_t_greater(logs, 0.0)
    p_lt = paired_t_greater([-x for x in logs], 0.0)
    rs = sorted(r)
    return {
        "mean_ratio": m,
        "ci95": [m - tcrit * sd / math.sqrt(n), m + tcrit * sd / math.sqrt(n)],
        "median_ratio": rs[n // 2],
        "p5": rs[int(0.05 * n)],
        "p95": rs[min(n - 1, int(0.95 * n))],
        "p_two_sided": min(1.0, 2 * min(p_gt, p_lt)),
        "n": n,
    }


def parse_val(v):
    return {"True": 1, "False": 0}.get(v, int(v) if v.lstrip("-").isdigit() else v)


def parse_cfg(s, M):
    if s in (PROD, "ca_only", "ares_only", "copy_only"):
        return {"arm": s}
    cfg = dict(default_cfg(M))
    if s.startswith("fly_ar2s,"):
        cfg = {"arm": "fly_ar2s"}
        s = s[len("fly_ar2s,") :]
    for kv in s.split(","):
        if kv:
            k, v = kv.split("=")
            cfg[k] = parse_val(v)
    return cfg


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
    ok, why, res = ctl.ensure(PROD, {"arm": PROD})
    log(f"prodca: ok={ok} {why}")
    for e in open(ctl.events_path):  # noqa: SIM115
        pass
    log(f"prodca gate rows: {json.loads(e).get('rows')}")
    if not ok:
        raise RuntimeError("prodca fails: " + why)
    for name, k, c in (
        ("default", ctl.base_key, ctl.base_cfg),
        ("salted default", ctl.salt_key, ctl.salt_cfg),
    ):
        ok, why, res = ctl.ensure(k, c)
        log(f"{name} {k}: ok={ok} {why} resources={res}")
        for e in open(ctl.events_path):  # noqa: SIM115
            pass
        log(f"   rows: {json.loads(e).get('rows')}")
        if not ok and args.mode not in ("planted", "compile"):
            raise RuntimeError(f"{name} fails its gate: {why}")
    if args.mode == "planted":
        planted(ctl, log)
    elif args.mode == "ab":
        ab(ctl, args, log)
    elif args.mode == "tune":
        tune_round(ctl, args, log)
    elif args.mode == "diag":
        diag(ctl, args, log)
    elif args.mode == "stress":
        stress(ctl, args, log)
    elif args.mode == "ts":
        tsmode(ctl, args, log)
    elif args.mode == "compile":
        for s in args.configs:
            cfg = parse_cfg(s, args.M)
            k = cfg_key(cfg)
            ok, why, res = ctl.ensure(k, cfg)
            log(f"compile+gate {k}: ok={ok} {why} {res}")
            for e in open(ctl.events_path):  # noqa: SIM115
                pass
            log(f"   rows: {json.loads(e).get('rows')}")


def planted(ctl, log):
    out = {}
    base = ctl.base_cfg
    for fault in (
        "score_eps",
        "out_eps",
        "short_rows",
        "rank3_zero_input",
        "disp2_1elem",
        "prefix_1step",
        "oob_write",
    ):
        res = ctl.comm.run(
            {
                "op": "check",
                "key": ctl.base_key,
                "cfg": base,
                "probs": [list(p) for p in ctl.probs],
                "faults": [fault],
            }
        )
        rows = res[0].get("rows") or []
        caught = (not res[0].get("ok")) or any(not r["ok"] for r in rows)
        out[fault] = {"caught": caught, "rows": rows, "err": res[0].get("detail")}
        log(
            f"planted {fault}: caught={caught} "
            + "; ".join(f"M={r['M']} {r.get('why', 'ok')}" for r in rows)
        )
    cfgx = dict(base, _nvb_minus=1)
    kx = cfg_key(cfgx)
    ok, why, _ = ctl.ensure(kx, cfgx)
    out["kernel_nvb_minus_1"] = {"caught": not ok, "why": why}
    log(f"planted kernel_nvb_minus_1: caught={not ok} {why}")
    res = ctl.comm.run(
        {
            "op": "check",
            "key": ctl.base_key,
            "cfg": base,
            "probs": [list(p) for p in ctl.probs],
        }
    )
    clean = all(r["ok"] for r in res[0]["rows"])
    out["clean_default_passes"] = clean
    log(f"clean default re-check passes: {clean}")
    json.dump(
        out,
        open(os.path.join(ctl.args.out_dir, "planted.json"), "w"),  # noqa: SIM115
        indent=1,
        default=repr,
    )


def ab(ctl, args, log):
    """Arms: prodca, fused default, each named config; A/A: prodca again, default again, salted default, each
    candidate again. ``rounds`` batches of ``reps`` interleaved reps."""
    named = [(PROD, {"arm": PROD}), ("default", ctl.base_cfg)]
    for i, s in enumerate(args.configs):
        named.append((f"cand{i}", parse_cfg(s, args.M)))
    if args.from_tune:
        tr = json.load(
            open(os.path.join(args.from_tune, "tune_result.json"))  # noqa: SIM115
        )
        best = {}
        for o in tr["observations"]:
            if o["status"] == "ok":
                c = derive_cfg(
                    tr.get("space", ""),
                    dict(
                        ctl.base_cfg,
                        **{k: o["config"][k] for k in KNOBS if k in o["config"]},
                    ),
                )
                k = cfg_key(c)
                if k not in best or o["value_ms"] < best[k][0]:
                    best[k] = (o["value_ms"], c)
        seen = {cfg_key(c) for _n, c in named}
        top = [
            c
            for k, (_v, c) in sorted(best.items(), key=lambda kv: kv[1][0])
            if k not in seen
        ]
        for i, c in enumerate(top[: args.top]):
            named.append((f"top{i + 1}", c))
    keys = []
    for name, cfg in named:
        k = cfg_key(cfg)
        ok, why, res = ctl.ensure(k, cfg)
        log(f"{name} {k}: ok={ok} {why} {res}")
        if ok:
            keys.append((name, k))
    arms = (
        [k for _n, k in keys]
        + [PROD, ctl.base_key, ctl.salt_key]
        + [k for _n, k in keys[2:]]
    )
    labels = (
        [n for n, _k in keys]
        + ["AA_prod", "AA_default", "AA_salt"]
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
    res = {
        "labels": labels,
        "arms": arms,
        "samples_ms": allsamp,
        "prob": list(ctl.prob),
        "vs_prod": {},
        "vs_default": {},
    }
    pi, di = labels.index(PROD), labels.index("default")
    for i, l in enumerate(labels):
        med = sorted(allsamp[i])[len(allsamp[i]) // 2]
        sp = stats_pairs(allsamp[i], allsamp[pi]) if i != pi else None
        sd = stats_pairs(allsamp[i], allsamp[di]) if i != di else None
        res["vs_prod"][l] = {"median_us": med * 1000, "ratio": sp}
        res["vs_default"][l] = {"median_us": med * 1000, "ratio": sd}
        log(
            f"{l:14s} {arms[i]:60s} median {med*1000:8.2f} us  "
            + (
                f"vs prod median {sp['median_ratio']:.4f} (p5 {sp['p5']:.4f} p95 {sp['p95']:.4f}) mean {sp['mean_ratio']:.4f} p={sp['p_two_sided']:.2g}  "
                if sp
                else "(prod)  "
            )
            + (f"vs default {sd['median_ratio']:.4f}" if sd else "(default)")
        )
    json.dump(
        res, open(os.path.join(args.out_dir, "ab.json"), "w"), indent=1  # noqa: SIM115
    )


def stress(ctl, args, log):
    """Same-bits stress of configs against the first one (all gated first): ``rounds`` x 25 iterations of new
    partials, one call per check (inner 1) and ``inner`` back-to-back calls per check; every rank and every config
    must give the first config's out / pout bits on every iteration."""
    named = [parse_cfg(s, args.M) for s in args.configs]
    keys = []
    for cfg in named:
        k = cfg_key(cfg)
        ok, why, _ = ctl.ensure(k, cfg)
        log(f"stress gate {k}: ok={ok} {why}")
        if not ok:
            raise RuntimeError(f"{k} fails its gate: {why}")
        keys.append(k)
    out = {"keys": keys, "runs": []}
    for inner in (1, args.inner):
        tot = {k: 0 for k in keys}
        for r in range(args.rounds):
            res = ctl.comm.run(
                {
                    "op": "stress",
                    "keys": keys,
                    "prob": list(ctl.prob),
                    "iters": 25,
                    "inner": inner,
                    "probs": [list(p) for p in ctl.probs] if args.mixm else None,
                }
            )
            ok, why = ctl._all_ok(res, "stress")
            if not ok:
                raise RuntimeError(why + "\n" + str(res[0].get("tb", "")))
            for it in range(25):
                ref = res[0]["hashes"][it][0]
                for j, k in enumerate(keys):
                    if any(res[rk]["hashes"][it][j] != ref for rk in range(WORLD)):
                        tot[k] += 1
        n = 25 * args.rounds
        out["runs"].append({"inner": inner, "iters": n, "mismatches": tot})
        log(
            f"stress inner={inner}: {n} iterations; mismatching iterations per config: "
            + ", ".join(f"{k}: {v}" for k, v in tot.items())
        )
    json.dump(
        out,
        open(os.path.join(args.out_dir, "stress.json"), "w"),  # noqa: SIM115
        indent=1,
    )


def diag(ctl, args, log):
    """Time composition: arms timed interleaved WITHOUT the gate (diagnostic kernels that skip work cannot pass
    it). prodca and the fused default are always arms. Never report these as results."""
    named = [(PROD, {"arm": PROD}), ("default", ctl.base_cfg)] + [
        (s, parse_cfg(s, args.M)) for s in args.configs
    ]
    arms, labels = [], []
    for name, cfg in named:
        k = cfg_key(cfg)
        ctl.cfgs[k] = cfg
        if k not in ctl.checked:
            res = ctl.comm.run(
                {"op": "compile", "key": k, "cfg": cfg, "prob": list(ctl.prob)}
            )
            ok, why = ctl._all_ok(res, "compile")
            log(f"diag compile {k}: {ok} {why} {res[0].get('resources')}")
            if not ok:
                continue
            ctl.checked.add(k)  # diag only: skips the gate on purpose
        arms.append(k)
        labels.append(name)
    allsamp = [[] for _ in arms]
    for r in range(args.rounds):
        s = ctl.measure_arms(arms, args.reps, 3, args.inner)
        for i in range(len(arms)):
            allsamp[i].extend(s[i])
    res = {
        "labels": labels,
        "arms": arms,
        "samples_ms": allsamp,
        "prob": list(ctl.prob),
    }
    for i, l in enumerate(labels):
        med = sorted(allsamp[i])[len(allsamp[i]) // 2]
        log(f"DIAG {l:50s} median {med*1000:8.2f} us")
    json.dump(
        res,
        open(os.path.join(args.out_dir, "diag.json"), "w"),  # noqa: SIM115
        indent=1,
    )


def tsmode(ctl, args, log):
    """ts diagnostic (kernel knob ts=1 added to every config): per-workgroup stamps of one call after warm replays,
    per rank relative to its earliest kernel start; groups: reduce-scatter workgroups and the others. Never a result.
    """
    out = []
    names = {
        0: "start",
        1: "startsync",
        2: "rs/bpre done",
        3: "phase2 start",
        4: "end",
        5: "copy done",
        6: "last row start",
        7: "last row ps scored",
    }
    for s_ in args.configs:
        cfg = dict(parse_cfg(s_, args.M), ts=1)
        k = cfg_key(cfg)
        ok, why, _r = ctl.ensure(k, cfg)
        log(f"ts {k}: gate ok={ok} {why}")
        if not ok:
            continue
        for rep in range(max(1, args.rounds)):
            res = ctl.comm.run(
                {"op": "ts", "key": k, "prob": list(ctl.prob), "inner": args.inner}
            )
            if not all(r.get("ok") for r in res):
                log(f"ts failed {[r.get('detail') for r in res]}")
                break
            nwg, rsw, rso = (
                int(cfg["nwg"]),
                int(cfg.get("rs_wgs", 0)) or int(cfg["nwg"]),
                int(cfg.get("rs_off", 0)),
            )
            for rk, r in enumerate(res):
                ts = r["ts"]
                t0 = min(t[0] for t in ts)
                span = (max(t[4] for t in ts) - t0) / 100.0
                line = [f"ts {k} rep{rep} rank{rk} span {span:7.1f}us"]
                for gname, sel in (
                    ("rs", lambda b: rso <= b < rso + rsw),  # noqa: B023
                    ("oth", lambda b: not (rso <= b < rso + rsw)),  # noqa: B023
                ):
                    rows = [ts[b] for b in range(nwg) if sel(b)]
                    if not rows:
                        continue
                    parts = []
                    for ev in (5, 1, 2, 3, 6, 7, 4):
                        v = sorted((t[ev] - t0) / 100.0 for t in rows if t[ev])
                        if v:
                            parts.append(
                                f"{names[ev]} {v[0]:.1f}/{v[len(v) // 2]:.1f}/{v[-1]:.1f}"
                            )
                    line.append(f"  [{gname} n={len(rows)}] " + "; ".join(parts))
                log("\n".join(line))
                out.append({"key": k, "rep": rep, "rank": rk, "ts": ts})
    json.dump(out, open(os.path.join(args.out_dir, "ts.json"), "w"))  # noqa: SIM115


def tune_round(ctl, args, log):
    from aiter.utility.tuning_search import Budget, Fidelity, tune

    space = build_space(args.space, args.M)
    names = [p.name for p in space.params]
    base_vals = {n: ctl.base_cfg.get(n, 0) for n in names}
    for n in names:  # booleans must be real bools for encode()
        if space.params[names.index(n)].kind == "bool":
            base_vals[n] = bool(base_vals[n])
    base_g = space.encode(base_vals)
    assert all(int(space.decode(base_g)[n]) == int(base_vals[n]) for n in names), (
        space.decode(base_g),
        base_vals,
    )
    start_vals = dict(base_vals)
    for kv in args.start:
        k, v = kv.split("=")
        p = space.params[names.index(k)]
        start_vals[k] = bool(int(v)) if p.kind == "bool" else parse_val(v)
    start_g = space.encode(start_vals)
    backend = ctl.backend()
    ladder = (Fidelity(name="full", reps=args.reps, warmup=2),)
    t0 = time.time()
    res = tune(
        space,
        backend,
        strategy=args.strategy,
        budget=Budget(evaluations=args.budget, seconds=args.seconds),
        seed=args.seed,
        ladder=ladder,
        batch=args.batch,
        trace=os.path.join(args.out_dir, "trace.jsonl"),
        checkpoint=os.path.join(args.out_dir, "checkpoint.json"),
        resume=args.resume,
        confirm=args.confirm,
        confirm_rounds=args.confirm_rounds,
        cache_path=os.path.join(args.out_dir, "eval_cache.json"),
        reject_spill=False,  # AGPR-backed spills are common at low wave counts; scratch shows up in the timing
        strategy_options={"start": start_g} if args.strategy == "hill" else None,
        baseline=base_g,
        environment={"src_id": src_id(), "prob": list(ctl.prob), "world": WORLD},
    )
    log(
        f"tune done in {time.time()-t0:.0f}s stopped={res.stopped} best={res.best_key} value={res.best_value} "
        f"confirmed={res.confirmed}"
    )
    summary = {
        "space": args.space,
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


def rank_main(rank, args, init_method):
    os.environ.setdefault("FLYDSL_DEBUG_DUMP_ASM", "1")
    os.environ["FLYDSL_DUMP_DIR"] = os.path.join(args.out_dir, "isa", f"rank{rank}")
    os.environ.setdefault(
        "FLYDSL_RUNTIME_CACHE_DIR", os.path.join(args.out_dir, "flycache")
    )
    sys.path.insert(0, TREE)
    sys.path.insert(0, HERE)
    # the production baseline imports sglang's attn_res_hip: point SGLANG_PYTHON at an
    # sglang checkout's python/ directory when sglang is not installed
    if os.environ.get("SGLANG_PYTHON"):
        sys.path.insert(0, os.environ["SGLANG_PYTHON"])
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=init_method, world_size=WORLD, rank=rank
    )
    maxM = max([args.M] + list(args.edge))
    w = Worker(rank, args.out_dir, maxM)
    try:
        if rank == 0:
            comm = Comm(w)
            try:
                controller_main(comm, args)
            except BaseException:
                traceback.print_exc()  # os._exit below would otherwise swallow it
                sys.stdout.flush()
                sys.stderr.flush()
                raise
            finally:
                comm.run(
                    {"op": "stop"}
                )  # the followers leave their loop also when the controller raised
        else:
            _follower(w)
    finally:
        for fz in w.fzs.values():
            with contextlib.suppress(Exception):
                fz.close()
        # no destroy_process_group: with the RCCL subgroup alive it hung at exit after the M=8192 A/B had written
        # its results (runs/1130_012038_exact_ab5b_M8192_v8); results and logs are closed by now
        sys.stdout.flush()
        os._exit(0)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--mode",
        choices=("tune", "ab", "planted", "compile", "diag", "stress", "ts"),
        default="tune",
    )
    ap.add_argument("-M", "--M", type=int, default=4096)
    ap.add_argument("--nvb", type=int, default=8)
    ap.add_argument(
        "--world",
        type=int,
        choices=(4, 8),
        default=None,
        help="TP size (default: env EXACT_WORLD or 4)",
    )
    ap.add_argument(
        "--edge",
        type=lambda s: [int(x) for x in s.split(",") if x],
        default=None,
        help="edge problems' M (default 1004,12 at TP4, 1000,24 at TP8: M %% world == 0)",
    )
    ap.add_argument(
        "--strategy",
        default="hill",
        choices=("hill", "exhaustive", "de", "portfolio", "gp", "random"),
    )
    ap.add_argument("--space", default="g1")
    ap.add_argument("--start", nargs="*", default=[])
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument("--confirm", type=int, default=3)
    ap.add_argument("--confirm-rounds", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument(
        "--mixm",
        action="store_true",
        help="stress: cycle the tuned and edge problems call by call",
    )
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--from-tune", default="")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    global WORLD
    if args.world is not None:
        WORLD = args.world
    os.environ["EXACT_WORLD"] = str(WORLD)  # inherited by the spawned ranks
    args.world = WORLD
    if args.edge is None:
        args.edge = [1004, 12] if WORLD == 4 else [1000, 24]
    assert all(
        m % WORLD == 0 for m in [args.M] + args.edge
    ), f"every M must be a multiple of the world size {WORLD}"
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    assert (
        os.environ.get("HIP_VISIBLE_DEVICES") == GPUS[WORLD]
    ), f"TP{WORLD}: run with HIP_VISIBLE_DEVICES={GPUS[WORLD]}"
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
