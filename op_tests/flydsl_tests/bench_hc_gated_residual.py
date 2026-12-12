# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Latency benchmark for the two-stage HC Gated-Residual operator.

Times fused two-stage ``combine_and_mix`` with a pre-folded weight across a token
sweep and validates each shape against the float32 oracle. ``--packed`` also
passes :func:`pack_gr_decode_weights` copies (read by the gfx942 decode path).
``--graph N`` times a CUDA graph of N calls over N weight sets instead of eager
calls, so decode sizes measure the kernels rather than host launches.

    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py
    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 512 4096 8192
    HIP_VISIBLE_DEVICES=2 python op_tests/flydsl_tests/bench_hc_gated_residual.py --tokens 1 8 32 --packed --graph 40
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
    pack_gr_decode_weights,
)

HC, HS, LOWRANK = 4, 2560, 320
HIDDEN = HC * HS
EPS = 1e-6


def make_inputs(tokens, seed=0, packed=False):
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
    merged = merge_gr_two_stage_weight(inp["w_down"], inp["w_inject"], HC)
    inp["_w_folded"] = fold_norm_weight(merged, inp["norm_weight"], HC)
    inp["_packed"] = (
        pack_gr_decode_weights(inp["_w_folded"], inp["w_up"], HC) if packed else None
    )
    return inp


def _run(inp):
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
        w_down_merged=inp["_w_folded"],
        fold_w=True,
        packed_weights=inp["_packed"],
    )


def _validate(inp, tokens):
    _r2, x, _inj = _run(inp)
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
            f"  [WARN] M={tokens}: x max-abs-err {ex:.3f} (nan={x.isnan().any().item()})"
        )


def _time_us(inp, iters, warmup_s):
    import time

    torch.cuda.synchronize()
    deadline = time.perf_counter() + warmup_s
    while time.perf_counter() < deadline:
        _run(inp)
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        _run(inp)
        e.record()
        e.synchronize()
        samples.append(s.elapsed_time(e) * 1.0e3)
    return statistics.median(samples)


def _time_graph_us(tokens, calls, iters, packed):
    """Per-call time of a CUDA graph of ``calls`` calls over distinct weights."""
    inps = [make_inputs(tokens, seed=s, packed=packed) for s in range(calls)]

    def run_all():
        for inp in inps:
            _run(inp)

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


def main():
    global HS, LOWRANK, HIDDEN
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 8, 32, 128, 512, 2048, 4096, 8192, 16384, 32768],
    )
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--warmup-s", type=float, default=1.0)
    ap.add_argument("--packed", action="store_true", help="pass packed_weights")
    ap.add_argument(
        "--graph",
        type=int,
        default=0,
        metavar="CALLS",
        help="time a CUDA graph of CALLS calls over CALLS weight sets",
    )
    ap.add_argument("--stream-dim", type=int, default=HS)
    ap.add_argument("--lowrank", type=int, default=LOWRANK)
    args = ap.parse_args()
    HS, LOWRANK = args.stream_dim, args.lowrank
    HIDDEN = HC * HS

    arch = get_gfx()
    if arch not in ("gfx950", "gfx942"):
        print(f"[skip] requires gfx950/gfx942 FlyDSL, got {arch}")
        sys.exit(0)

    mode = f"graph of {args.graph} calls" if args.graph else "eager"
    print(
        f"device={torch.cuda.get_device_name(0)} ({arch})  "
        f"HIDDEN={HIDDEN} LOWRANK={LOWRANK} HC={HC}  "
        f"iters={args.iters} warmup={args.warmup_s}s  fused two-stage (fold_w=True)  "
        f"packed={args.packed}  {mode}"
    )
    print(f"  {'tokens':>7} {'fk2+fold':>10}")
    print("  " + "-" * 20)
    for tokens in args.tokens:
        inp = make_inputs(tokens, packed=args.packed)
        _validate(inp, tokens)
        if args.graph:
            us = _time_graph_us(tokens, args.graph, args.iters, args.packed)
        else:
            us = _time_us(inp, args.iters, args.warmup_s)
        print(f"  {tokens:7d} {us:9.1f}u")


if __name__ == "__main__":
    main()
