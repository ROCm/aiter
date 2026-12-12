# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Latency benchmark for the two-stage HC Gated-Residual operator.

Times fused two-stage ``combine_and_mix`` with a pre-folded weight
(``fold_w=True``) and with the plain merged weight (``fold_w=False``) across a
token sweep, and validates each against the float32 oracle. Each sample replays a
CUDA graph of ``--graph-calls`` calls (fewer above 64 tokens, to bound graph
memory), so decode sizes report device time rather than host launch time.

    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py
    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 512 4096 8192

``--eager N`` instead launches each case N times without graphs or timing, for a
per-kernel split under a profiler:

    HIP_VISIBLE_DEVICES=2 rocprofv3 --kernel-trace --stats -d prof -o run --output-format csv -- \
        python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 1 2 3 4 --eager 300
"""

import argparse
import statistics
import sys

import torch

from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual import (
    flydsl_gr_two_stage_combine_and_mix,
    fold_norm_weight,
    gr_combine_and_mix,
    merge_gr_two_stage_weight,
)

HC, HS, LOWRANK = 4, 2560, 320
HIDDEN = HC * HS
EPS = 1e-6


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 8, 32, 128, 512, 2048, 4096, 8192, 16384, 32768],
    )
    ap.add_argument("--iters", type=int, default=20, help="graph replays timed")
    ap.add_argument("--graph-calls", type=int, default=100, help="calls per graph")
    ap.add_argument(
        "--eager",
        type=int,
        default=0,
        metavar="N",
        help="launch each case N times eagerly, untimed (for a profiler)",
    )
    args = ap.parse_args()

    arch = get_gfx()
    if arch not in ("gfx950", "gfx942"):
        print(f"[skip] requires gfx950/gfx942 FlyDSL, got {arch}")
        sys.exit(0)

    if args.eager:
        for tokens in args.tokens:
            inp = make_inputs(tokens)
            for fold_w in (True, False):
                _validate(inp, tokens, fold_w)
                for _ in range(args.eager):
                    _run(inp, fold_w)
        torch.cuda.synchronize()
        return

    print(
        f"device={torch.cuda.get_device_name(0)} ({arch})  "
        f"HIDDEN={HIDDEN} LOWRANK={LOWRANK} HC={HC}  "
        f"iters={args.iters} graph_calls={args.graph_calls}  fused two-stage"
    )
    print(f"  {'tokens':>7} {'fold':>10} {'nofold':>10}")
    print("  " + "-" * 31)
    for tokens in args.tokens:
        inp = make_inputs(tokens)
        us = []
        for fold_w in (True, False):
            _validate(inp, tokens, fold_w)
            calls = max(1, min(args.graph_calls, args.graph_calls * 64 // tokens))
            us.append(_time_us(inp, fold_w, args.iters, calls))
        print(f"  {tokens:7d} {us[0]:9.2f}u {us[1]:9.2f}u")


if __name__ == "__main__":
    main()
