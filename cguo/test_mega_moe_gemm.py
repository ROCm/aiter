# SPDX-License-Identifier: MIT
"""Single MI355X, BALANCE routing, the two actual MegaMoE GEMM loops.

    python3 cguo/test_mega_moe_gemm.py
    python3 cguo/test_mega_moe_gemm.py --impl naive
    python3 cguo/test_mega_moe_gemm.py --impl small_m
    python3 cguo/test_mega_moe_gemm.py --impl small_m_overlap

One GPU runs rank 0 of an EP8 layer with pre-dispatched rows and local scatter.
The default comparison uses a grid barrier. small_m_overlap uses the production
per-tile handoff. G2 starts at the first tile past its ready wait.
The table reports the median of the last five launches of a six-call graph.
Unit times are means over work units including the epilogue. Phase times
span all CTAs. CUDA events time the full traced kernel including the local
plan and counter cleanup, averaged across five graph replays.
"""

import argparse
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# The standalone benchmark traces the JIT kernels. ktrace cannot be exported to C.
if __name__ == "__main__":
    os.environ["AITER_FLYDSL_AOT_CACHE"] = "0"

import flydsl.compiler as flyc
import flydsl.expr as fx
import pandas as pd
import torch
import torch.nn.functional as F
from flydsl.expr.ktrace_common import name_table
from flydsl.expr.rocdl import ktrace_emit

import aiter
from aiter.aot.flydsl.common import override_env
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_small_m as small_m
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import select_fused_config
from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import e8m0_to_f32

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "op_tests" / "multigpu_tests"))
import test_mega_moe_v2 as repo
from analyze_small_m_ktrace import TICK_US, cta_view
from naive_mega_moe import G1_COLS, G2_COLS, STATE_WORDS, TILE_M, build_naive_mega_moe

WORLD, MTPR, TOKENS = 8, 256, 224
D, I, EXPERTS, TOPK = 5120, 2304, 384, 6
LIMIT = 10.0
EPR = EXPERTS // WORLD
CAP = WORLD * MTPR
ROWS_PER_EXPERT = TOKENS * TOPK // EPR
COMPUTE_M = TILE_M // 2 if ROWS_PER_EXPERT <= TILE_M // 2 else TILE_M
G1_UNITS = EPR * (I // G1_COLS)
G2_UNITS = EPR * (D // G2_COLS)
GRID = 512
CALLS = 6


def balanced_routes(device):
    # test_moe_2stage.py BALANCE assigns TOPK consecutive equal scores per token.
    # Round-robin over the EP-wide batch. Source row numbers include MTPR padding.
    token = torch.arange(WORLD * TOKENS, device=device)[:, None]
    slot = torch.arange(TOPK, device=device)
    expert = (token * TOPK + slot) % EXPERTS
    src = token // TOKENS
    row = src * MTPR + token % TOKENS
    packed = (row | (slot << 24)).to(torch.int32)
    local = expert < EPR
    order = expert[local].argsort(stable=True)
    assert 0 < ROWS_PER_EXPERT <= TILE_M
    assert torch.all(torch.bincount(expert[local], minlength=EPR) == ROWS_PER_EXPERT)
    return packed[local][order].view(EPR, ROWS_PER_EXPERT)


def run_torch(x, routes, weights):
    """Reference at the valid output rows of each expert, in route order."""
    w1, s1, w2, s2 = weights
    x = repo._mx_round(x, "fp8")
    hidden, result = [], []
    for e in range(EPR):
        inp = x[routes[e] & 0xFFFFFF]
        gate, up = (inp @ repo._dequant_expert(w1[e], s1[e], 2 * I, D).T).chunk(2, -1)
        act = F.silu(gate.clamp(max=LIMIT)) * up.clamp(-LIMIT, LIMIT)
        mid = repo._mx_round(act, "fp8")
        hidden.append(mid)
        result.append((mid @ repo._dequant_expert(w2[e], s2[e], D, I).T) / TOPK)
    return torch.stack(hidden), torch.stack(result)


class LocalGEMMs:
    def __init__(self, impl, x, scales, routes, weights):
        device = x.device
        self.impl = impl
        self.x, self.scales = x, scales
        self.w1, self.s1, self.w2, self.s2 = [w.view(torch.uint8) for w in weights]
        self.srcmap = torch.full((EPR, CAP), -1, dtype=torch.int32, device=device)
        self.route_w = torch.zeros((EPR, CAP), device=device, dtype=torch.float32)
        self.a2 = torch.empty((EPR, TILE_M, I), dtype=torch.uint8, device=device)
        self.a2s = torch.empty((EPR, TILE_M, I // 32), dtype=torch.uint8, device=device)
        self.scatter = torch.empty((CAP, TOPK, D), dtype=torch.bfloat16, device=device)
        self.peers = torch.tensor(
            [row.data_ptr() for row in self.scatter.view(WORLD, MTPR, TOPK, D)],
            dtype=torch.int64, device=device,
        )
        self.state = torch.zeros(STATE_WORDS, dtype=torch.int32, device=device)
        if impl == "naive":
            # Fixed subrange per (expert, source rank).
            source = (routes & 0xFFFFFF) // MTPR
            self.counts = torch.stack([(source == s).sum(1) for s in range(WORLD)], 1).int()
            before = self.counts.cumsum(1) - self.counts
            pos = source * MTPR + torch.arange(routes.size(1), device=device) - before.gather(1, source.long())
            self.srcmap.scatter_(1, pos, routes)
            self.route_w.scatter_(1, pos, 1.0 / TOPK)
            self.delta = self.peers - self.scatter.data_ptr()
            self.launch = build_naive_mega_moe(
                npes=WORLD, epr=EPR, topk=TOPK, model_dim=D, inter_dim=I, mtpr=MTPR,
                grid=GRID, producers=224, reducers=256, swiglu_limit=LIMIT, local_gemms=True,
            )
        else:
            # The production 256-token bucket packs each expert's slots contiguously.
            self.srcmap[:, :routes.size(1)] = routes
            self.route_w[:, :routes.size(1)] = 1.0 / TOPK
            self.counts = torch.full((EPR,), routes.size(1), dtype=torch.int32, device=device)
            self._init_small_m()

    def _init_small_m(self):
        device = self.x.device
        config = select_fused_config(
            TOKENS, MTPR, world_size=WORLD, experts_per_rank=EPR, model_dim=D, inter_dim=I, quant="a8w4",
        )
        s1, s2 = config.stage1, config.stage2
        knobs = small_m._kernel_knobs(config)
        assert not knobs["local_counts"] and s1.sort_block_m == TILE_M
        knobs.update(tok_counters=False, tok_done=False, g2_early=(0, 0))
        self.launch = small_m.compile_mega_moe_stage1(
            model_dim=D, inter_dim=I, experts_per_rank=EPR, fuse_npes=WORLD, fuse_topk=TOPK,
            fuse_cap=CAP, fuse_mtpr=MTPR, fuse_scale_dim=D // 32,
            fused=(s2.block_n, s2.block_k, CAP, 256), num_cu=GRID // 2, sort_block_m=TILE_M,
            tile_n=s1.tile_n, num_waves=s1.num_waves, grid_mult=2, num_dispatch_cu=s1.num_dispatch_cu,
            waves_per_eu_hint=s1.waves_per_eu_hint, b_nt=s1.b_nt, swiglu_limit=LIMIT,
            local_gemms=True, local_overlap=self.impl == "small_m_overlap", **knobs,
        )
        # Keep every allocation referenced by the device dispatch table alive.
        self.workspace = {
            "LAUNCH_EPOCH": torch.zeros(11, dtype=torch.int32, device=device),
            "WORK_HEAD": torch.zeros(8 * 16, dtype=torch.int32, device=device),
            "GROUP_DONE": torch.zeros(1, dtype=torch.int32, device=device),
            "FC_CNT": torch.zeros(1, dtype=torch.int32, device=device),
            "G2_CNT": torch.zeros(EPR, dtype=torch.int32, device=device),
            "G2_READY": torch.zeros(EPR, dtype=torch.int32, device=device),
            "RUNNING": self.counts, "G2_STIDS": self.srcmap, "G2_SWEIGHTS": self.route_w,
            "G2_AQ": self.a2, "G2_ASCALE": self.a2s, "G2_BQ": self.w2, "G2_BSCALE": self.s2,
            "G2_P2P_COMB_INP": self.peers,
        }
        table = [0] * small_m.DISPATCH_TABLE_SIZE
        for key, value in self.workspace.items():
            table[small_m.DispatchSlot[key]] = value.data_ptr()
        self.table = torch.tensor(table, device=device, dtype=torch.int64)

    def __call__(self):
        stream = current_stream_arg()
        if self.impl == "naive":
            # Dispatch and combine are compiled out. Their unused pointers are null.
            null = flyc.from_c_void_p(fx.Uint8, 0)
            _run_compiled(
                self.launch, null, null, null, TOKENS, 0,
                ptr_arg(self.w1), ptr_arg(self.s1), ptr_arg(self.w2), ptr_arg(self.s2),
                ptr_arg(self.x), ptr_arg(self.scales), ptr_arg(self.srcmap), ptr_arg(self.route_w),
                ptr_arg(self.counts), null, ptr_arg(self.scatter), null,
                ptr_arg(self.state), null, ptr_arg(self.a2), ptr_arg(self.a2s), null,
                ptr_arg(self.delta), stream,
            )
        else:
            _run_compiled(
                self.launch, self.a2.view(-1, I).view(torch.float8_e4m3fn), self.x, self.w1,
                self.scales.view(torch.int32), self.s1, self.a2s.flatten(),
                fx.Int64(self.table.data_ptr()), fx.Int32(TOKENS),
                fx.Int64(0), fx.Int64(0), fx.Int64(0),
                fx.Int64(self.state.data_ptr()), fx.Int64(self.state[1:].data_ptr()), fx.Int32(0), stream,
            )

    def outputs(self, routes):
        a, s = self.a2, self.a2s
        if self.impl != "naive":
            # Undo the production ring's [16 rows, 128 K] fragment order.
            a = a.view(-1, I // 128, 8, 16, 16).permute(0, 3, 1, 2, 4).reshape_as(a)
            s = s.view(-1, I // 128, 16, 4).transpose(1, 2).reshape_as(s)
        cols = routes.size(1)
        hidden = a[:, :cols].view(torch.float8_e4m3fn).float()
        hidden *= e8m0_to_f32(s[:, :cols]).repeat_interleave(32, -1)
        return hidden, self.scatter[routes & 0xFFFFFF, routes >> 24].float()


def trace_times(*, impl):
    buf = ktrace_emit.current_buffer()
    launches = defaultdict(lambda: defaultdict(list))
    names = {v: k for k, v in name_table().items()}
    for r in buf.read_records():
        if r["wave_id"] == 0:
            launches[r["dispatch_id"]][r["block"][0], 0].append(
                (r["ts"], r["kind"], names.get(r["event_id"]), r["payload"])
            )
    assert len(launches) == CALLS, f"Expected {CALLS} timed launches, got {len(launches)}"
    samples = defaultdict(list)
    ordered = sorted(launches.values(), key=lambda w: min(t[0] for wave in w.values() for t in wave))
    for waves in ordered[1:]:
        ctas = cta_view(waves)
        assert len(ctas) == GRID
        marks = [cta["m"] for cta in ctas.values()]
        g1_start = min(m["p2_plan"] for m in marks)
        g1_end = max(m["p3_g1_done"] for m in marks)
        g2_start = min(go for cta in ctas.values() for _, go, _ in cta["g2"])
        g2_end = max(m["p5_g2_done"] for m in marks)
        assert g1_start < g1_end and g2_start < g2_end
        if impl != "small_m_overlap":
            assert g1_end <= min(m["p4_plan_nv"] for m in marks)
        if impl == "naive":
            heights = [payload for wave in waves.values() for _, _, name, payload in wave if name == "compute_m"]
            assert len(heights) == G1_UNITS + G2_UNITS
            assert set(heights) == {COMPUTE_M}, f"Expected BM{COMPUTE_M}, got {set(heights)}"
        samples["G1 us"].append((g1_end - g1_start) * TICK_US)
        samples["G2 us"].append((g2_end - g2_start) * TICK_US)
        samples["overlap us"].append(max(0, min(g1_end, g2_end) - g2_start) * TICK_US)
        samples["G1+G2 span us"].append((max(g1_end, g2_end) - g1_start) * TICK_US)
        for key, count in (("g1", G1_UNITS), ("g2", G2_UNITS)):
            units = [unit for cta in ctas.values() for unit in cta[key]]
            assert len(units) == count, (key, len(units), count)
            samples[key.upper() + " unit us"].append(statistics.mean(u[-1] - u[-2] for u in units) * TICK_US)
    return {k: statistics.median(v) for k, v in samples.items()}


def measure(op):
    op()
    torch.cuda.synchronize()
    buf = ktrace_emit.current_buffer()
    if buf is None:
        raise RuntimeError("Expected FlyDSL ktrace instrumentation for the single-GPU benchmark")
    buf.reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(CALLS):
            op()
    _, elapsed = run_perftest(graph.replay, num_iters=5, num_warmup=2, num_rotate_args=1, use_cuda_event=True)
    buf.reset()
    # Poison the outputs after warmup so a missing write cannot pass on stale data.
    op.a2.fill_(128)
    op.a2s.fill_(255)
    op.scatter.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    return trace_times(impl=op.impl), elapsed / CALLS


def check_rows(name, ref, got):
    # FP8 rounding boundaries can differ. Check every valid route, including
    # low-norm rows that have little influence on the aggregate relative L2.
    delta = got - ref
    row_errors = delta.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-10)
    failed = checkAllclose(
        torch.zeros_like(row_errors), row_errors, atol=0.05, rtol=0, tol_err_ratio=0,
        msg=f"{name} per-route relative L2",
    )
    assert failed == 0, f"{name}: {failed:.2%} of routes failed"
    return (delta.norm() / ref.norm()).item()


@benchmark()
def bench_gemms(impl):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(7)
    x = torch.randn((CAP, D), dtype=torch.bfloat16, device=device, generator=generator)
    routes = balanced_routes(device)
    xq, scales = per_1x32_mx_quant(x, quant_mode="fp8")
    weights = repo._quantize_weights(D, I, EPR, 0, 7, device)
    reference = run_torch(x, routes, weights[4:])
    # Both kernels consume the same preshuffled W1, W2 and E8M0 scales.
    layout = weights[:4]
    results = {}
    for name in (("naive", "small_m") if impl == "both" else (impl,)):
        op = LocalGEMMs(name, xq, scales, routes, layout)
        with override_env("FLYDSL_KTRACE_ENABLE", "1"), override_env("FLYDSL_KTRACE_BUFFER_BYTES", str(1 << 30)):
            times, kernel_us = measure(op)
        a2, scatter = op.outputs(routes)
        flops = 2 * EPR * COMPUTE_M * D * (2 * I + I)
        # Useful bytes: weights and scales once, plus the live activations,
        # intermediate write/read and BF16 scatter. Excludes padding and metadata.
        nbytes = sum(t.nbytes for t in layout) + routes.numel() * ((D + 2 * I) * 33 // 32 + 2 * D)
        results[name] = {
            "compute M": COMPUTE_M,
            **times,
            "kernel us": kernel_us,
            "TFLOPS": flops / kernel_us / 1e6,
            "TB/s": nbytes / kernel_us / 1e6,
            "g1 relL2": check_rows(name + " G1", reference[0], a2),
            "g2 relL2": check_rows(name + " G2", reference[1], scatter),
        }
    return results


def test_gemms(impl="both"):
    if get_gfx_runtime() != "gfx950" or not small_m.small_m_cu_supported(
        torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    ):
        aiter.logger.warning("Requires a 256-CU gfx950")
        return
    print(
        f"BALANCE  EP{WORLD}  tokens/rank={TOKENS}  experts/rank={EPR}  topk={TOPK}  "
        f"D={D}  I={I}  rows/expert={ROWS_PER_EXPERT}  WG={GRID}  "
        f"G1 units={G1_UNITS}  G2 units={G2_UNITS}  local BF16 scatter  calls/graph={CALLS}",
        flush=True,
    )
    rows = bench_gemms(impl)
    rows.pop("impl")
    print(pd.DataFrame.from_dict(rows, orient="index").to_markdown(floatfmt=".5g"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("both", "naive", "small_m", "small_m_overlap"), default="both")
    test_gemms(parser.parse_args().impl)


if __name__ == "__main__":
    main()
