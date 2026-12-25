# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Latency benchmark for the two-stage HC Gated-Residual operator.

Times fused two-stage ``combine_and_mix`` with a pre-folded weight
(``fold_w=True``) and with the plain merged weight (``fold_w=False``) across a
token sweep, and validates each against the float32 oracle. Each sample replays a
CUDA graph of ``--graph-calls`` calls (fewer above 64 tokens, to bound graph
memory), so decode sizes report device time rather than host launch time.
``--graph N`` instead replays a graph of N calls over N distinct weight sets, as
consecutive layers read them, rather than one weight set reused by every call. On
gfx1201 (RDNA4), instead compares the single-launch persistent kernel against the
two-kernel chain on the Qwen4-35B-A3B shape, toggling the same
``AITER_GR_SKINNY_FUSED`` routing switch (via ``k1._SKINNY_FUSED`` directly).

    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py
    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 512 4096 8192
    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 8 16 64 --graph 40

``--eager N`` instead launches each case N times without graphs or timing, for a
per-kernel split under a profiler:

    HIP_VISIBLE_DEVICES=2 rocprofv3 --kernel-trace --stats -d prof -o run --output-format csv -- \
        python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 1 2 3 4 --eager 300
"""

import argparse
import statistics
import sys

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import (
    flydsl_gr_two_stage_combine_and_mix,
    fold_norm_weight,
    gr_combine_and_mix,
    merge_gr_two_stage_weight,
)

RDNA_ARCHES = ("gfx1201",)
HC, HS, LOWRANK = 4, 2560, 320
HIDDEN = HC * HS
EPS = 1e-6
# Qwen4-35B-A3B HC shape: the one the RDNA4 single-launch kernel serves (see
# fused.py / fused_supported's geometry); HS/LOWRANK above don't route to it.
RDNA_HC, RDNA_HS, RDNA_LOWRANK = 4, 2048, 256
RDNA_HIDDEN = RDNA_HC * RDNA_HS


def make_inputs(tokens, seed=0):
    torch.manual_seed(seed)

    def _rand(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda") * scale).bfloat16()

    inp = {
        "residual": _rand(tokens, HIDDEN),
        "block_output": _rand(tokens, HS),
        "injection": _rand(tokens, HC),
        "norm_weight": _rand(HS, scale=0.1),
        "w_down": _rand(LOWRANK, HIDDEN, scale=HIDDEN**-0.5),
        "w_up": _rand(HIDDEN, LOWRANK, scale=LOWRANK**-0.5),
        "w_inject": _rand(HC, HIDDEN, scale=HIDDEN**-0.5),
    }
    inp["_w_merged"] = merge_gr_two_stage_weight(inp["w_down"], inp["w_inject"], HC)
    inp["_w_folded"] = fold_norm_weight(inp["_w_merged"], inp["norm_weight"], HC)
    return inp


def _run(inp, fold_w):
    return flydsl_gr_two_stage_combine_and_mix(
        inp["residual"],
        inp["block_output"],
        inp["injection"],
        inp["norm_weight"],
        inp["w_down"],
        inp["w_up"],
        inp["w_inject"],
        HC,
        EPS,
        w_down_merged=inp["_w_folded"] if fold_w else inp["_w_merged"],
        fold_w=fold_w,
    )


def _validate(inp, tokens, fold_w):
    _r2, x, _inj = _run(inp, fold_w)
    torch.cuda.synchronize()
    _r2o, xo, _injo = gr_combine_and_mix(
        inp["residual"],
        inp["block_output"],
        inp["injection"],
        inp["norm_weight"],
        inp["w_down"],
        inp["w_up"],
        inp["w_inject"],
        HC,
        EPS,
        round_bf16=True,
    )
    ex = (x.float() - xo).abs().max().item()
    if x.isnan().any() or ex > 0.2:
        print(
            f"  [WARN] M={tokens} fold_w={fold_w}: x max-abs-err {ex:.3f} (nan={x.isnan().any().item()})"
        )


def _time_us(inp, fold_w, iters, graph_calls):
    _run(inp, fold_w)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_calls):
            _run(inp, fold_w)
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1.0e3 / graph_calls)
    return statistics.median(samples)


def _time_graph_us(tokens, fold_w, calls, iters):
    """Per-call time of a CUDA graph of ``calls`` calls over distinct weights."""
    inps = [make_inputs(tokens, seed=s) for s in range(calls)]

    def run_all():
        for inp in inps:
            _run(inp, fold_w)

    run_all()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1.0e3 / calls)
    return statistics.median(samples)


def _make_rdna_inputs(tokens, seed=0):
    """The Qwen4-35B-A3B shape the RDNA4 single-launch kernel serves."""
    torch.manual_seed(seed)

    def _rand(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda") * scale).bfloat16()

    inp = {
        "residual": _rand(tokens, RDNA_HIDDEN),
        "block_output": _rand(tokens, RDNA_HS),
        "injection": _rand(tokens, RDNA_HC),
        "norm_weight": _rand(RDNA_HS, scale=0.1),
        "w_down": _rand(RDNA_LOWRANK, RDNA_HIDDEN, scale=RDNA_HIDDEN**-0.5),
        "w_up": _rand(RDNA_HIDDEN, RDNA_LOWRANK, scale=RDNA_LOWRANK**-0.5),
        "w_inject": _rand(RDNA_HC, RDNA_HIDDEN, scale=RDNA_HIDDEN**-0.5),
    }
    merged = merge_gr_two_stage_weight(inp["w_down"], inp["w_inject"], RDNA_HC)
    inp["_w_folded"] = fold_norm_weight(merged, inp["norm_weight"], RDNA_HC)
    return inp


def _run_rdna(inp):
    return flydsl_gr_two_stage_combine_and_mix(
        inp["residual"],
        inp["block_output"],
        inp["injection"],
        inp["norm_weight"],
        inp["w_down"],
        inp["w_up"],
        inp["w_inject"],
        RDNA_HC,
        EPS,
        w_down_merged=inp["_w_folded"],
        fold_w=True,
    )


def _validate_rdna(inp, tokens):
    _r2, x, _inj = _run_rdna(inp)
    torch.cuda.synchronize()
    _r2o, xo, _injo = gr_combine_and_mix(
        inp["residual"],
        inp["block_output"],
        inp["injection"],
        inp["norm_weight"],
        inp["w_down"],
        inp["w_up"],
        inp["w_inject"],
        RDNA_HC,
        EPS,
        round_bf16=True,
    )
    ex = (x.float() - xo).abs().max().item()
    if x.isnan().any() or ex > 0.2:
        print(
            f"  [WARN] M={tokens}: x max-abs-err {ex:.3f} (nan={x.isnan().any().item()})"
        )


def _time_us_rdna(inp, iters, warmup_s):
    import time

    torch.cuda.synchronize()
    deadline = time.perf_counter() + warmup_s
    while time.perf_counter() < deadline:
        _run_rdna(inp)
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        _run_rdna(inp)
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1.0e3)
    return statistics.median(samples)


def _bench_rdna(args, arch):
    from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import k1
    from aiter.ops.flydsl.kernels.hyper_connection_gated_residual.fused import (
        FUSED_MAX_M,
    )

    if args.tokens_is_default:
        # The default --tokens sweep starts at 8, already past FUSED_MAX_M; use
        # the decode range the single-launch kernel actually serves instead.
        args.tokens = list(range(1, FUSED_MAX_M + 1))
    print(
        f"device={torch.cuda.get_device_name(0)} ({arch})  "
        f"HIDDEN={RDNA_HIDDEN} LOWRANK={RDNA_LOWRANK} HC={RDNA_HC}  "
        f"iters={args.iters} warmup={args.warmup_s}s  "
        "single-launch (fused) vs two-kernel chain"
    )
    print(f"  {'tokens':>7} {'fused':>10} {'chain':>10} {'ratio':>8}")
    print("  " + "-" * 40)
    for tokens in args.tokens:
        inp = _make_rdna_inputs(tokens)
        _validate_rdna(inp, tokens)
        k1._SKINNY_FUSED = True
        fused_us = _time_us_rdna(inp, args.iters, args.warmup_s)
        k1._SKINNY_FUSED = False
        try:
            chain_us = _time_us_rdna(inp, args.iters, args.warmup_s)
        finally:
            k1._SKINNY_FUSED = True
        ratio = chain_us / fused_us if fused_us else float("nan")
        print(f"  {tokens:7d} {fused_us:9.1f}u {chain_us:9.1f}u {ratio:7.2f}x")


def main():
    global HS, LOWRANK, HIDDEN
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 8, 32, 128, 512, 2048, 4096, 8192, 16384, 32768],
    )
    ap.add_argument(
        "--iters",
        type=int,
        default=None,
        help="graph replays timed (default 20); calls timed on RDNA4 (default 60)",
    )
    ap.add_argument("--warmup-s", type=float, default=1.0, help="RDNA4 only")
    ap.add_argument("--graph-calls", type=int, default=100, help="calls per graph")
    ap.add_argument(
        "--graph",
        type=int,
        default=0,
        metavar="CALLS",
        help="time a graph of CALLS calls over CALLS distinct weight sets instead",
    )
    ap.add_argument(
        "--eager",
        type=int,
        default=0,
        metavar="N",
        help="launch each case N times eagerly, untimed (for a profiler)",
    )
    ap.add_argument("--stream-dim", type=int, default=HS)
    ap.add_argument("--lowrank", type=int, default=LOWRANK)
    args = ap.parse_args()
    HS, LOWRANK = args.stream_dim, args.lowrank
    HIDDEN = HC * HS
    args.tokens_is_default = args.tokens == ap.get_default("tokens")

    arch = get_gfx_runtime()
    if arch in RDNA_ARCHES:
        args.iters = args.iters or 60
        _bench_rdna(args, arch)
        return
    if arch not in ("gfx950", "gfx942"):
        print(f"[skip] requires gfx950/gfx942 FlyDSL or {RDNA_ARCHES}, got {arch}")
        sys.exit(0)
    args.iters = args.iters or 20

    if args.eager:
        for tokens in args.tokens:
            inp = make_inputs(tokens)
            for fold_w in (True, False):
                _validate(inp, tokens, fold_w)
                for _ in range(args.eager):
                    _run(inp, fold_w)
        torch.cuda.synchronize()
        return

    if args.graph:
        mode = f"graph of {args.graph} calls over distinct weights"
    else:
        mode = f"graph_calls={args.graph_calls}"
    print(
        f"device={torch.cuda.get_device_name(0)} ({arch})  "
        f"HIDDEN={HIDDEN} LOWRANK={LOWRANK} HC={HC}  "
        f"iters={args.iters} {mode}  fused two-stage"
    )
    print(f"  {'tokens':>7} {'fold':>10} {'nofold':>10}")
    print("  " + "-" * 31)
    for tokens in args.tokens:
        inp = make_inputs(tokens)
        us = []
        for fold_w in (True, False):
            _validate(inp, tokens, fold_w)
            if args.graph:
                us.append(_time_graph_us(tokens, fold_w, args.graph, args.iters))
            else:
                calls = max(1, min(args.graph_calls, args.graph_calls * 64 // tokens))
                us.append(_time_us(inp, fold_w, args.iters, calls))
        print(f"  {tokens:7d} {us[0]:9.2f}u {us[1]:9.2f}u")


if __name__ == "__main__":
    main()
