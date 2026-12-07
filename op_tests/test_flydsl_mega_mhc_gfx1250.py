# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 FlyDSL Mega-MHC (AITER_FLYDSL_MEGA_MHC=1) against the torch reference.

Covers DeepSeek-V4.1 EP4 shapes (H=5120, Sinkhorn 20): decode T=1..512 and
prefill T=1024..16384 plus ragged tails, every (post, pre) mode, BF16 and
row-major MXFP8 output. Also checks that rows past T are never written and
that a call through mega_mhc really takes the FlyDSL kernel.
Timing against asm / HIP: op_tests/test_mega_mhc.py --backends asm hip flydsl
--scale-row-major.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mega_mhc import ARGS, MODES, _env, case, check, reference_for

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mega_mhc import (
    mega_mhc,
    mega_mhc_shuffle_fn,
    prepare_mega_mhc,
)

TOKENS = (1, 8, 17, 64, 256, 257, 512, 1024, 1280, 2048, 4096, 4097, 16384)


def run_mega_mhc(args, kw, out_dtype, prepacked=True):
    with _env({"AITER_FLYDSL_MEGA_MHC": "1"}):
        return mega_mhc(
            args[0],
            mega_mhc_shuffle_fn(args[1]) if prepacked else args[1],
            *args[2:],
            **kw,
            w_preshuffle_bf16=prepacked,
            out_dtype=out_dtype,
            scale_row_major=True,
        )


def check_sinkhorn_repeats():
    """Other Sinkhorn repeat counts (1: no loop body) and the raw FP32 weight."""
    for repeat in (1, 7):
        for mode in ("post", "no_post_identity"):
            args, kw, _ = case(64, 5120, mode)
            args = (*args[:8], repeat)
            check(run_mega_mhc(args, kw, "mxfp8"), reference_for(args, kw), True)
    args, kw, reference = case(40, 5120, "no_post")
    check(run_mega_mhc(args, kw, "mxfp8", prepacked=False), reference, True)


def check_dispatch():
    """mega_mhc must reach the FlyDSL launcher under the switch."""
    from aiter.ops.flydsl import mega_mhc_gfx1250 as flydsl_gfx1250

    calls = []
    real = flydsl_gfx1250.launch

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    flydsl_gfx1250.launch = spy
    try:
        args, kw, reference = case(16, 5120, "post")
        check(run_mega_mhc(args, kw, "mxfp8"), reference, True)
    finally:
        flydsl_gfx1250.launch = real
    assert calls, "AITER_FLYDSL_MEGA_MHC=1 did not select the FlyDSL kernel"


def check_graph(t=300):
    """prepare_mega_mhc under the switch sizes the FlyDSL partials, so a call
    captured without warmup replays correctly on new inputs."""
    args, kw, _ = case(t, 5120, "post", seed=1)
    fn = mega_mhc_shuffle_fn(args[1])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), _env({"AITER_FLYDSL_MEGA_MHC": "1"}):
        workspace = prepare_mega_mhc(args[0].device, t, 5120)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = mega_mhc(
                args[0],
                fn,
                *args[2:],
                **kw,
                workspace=workspace,
                w_preshuffle_bf16=True,
                out_dtype="mxfp8",
                scale_row_major=True,
            )
    new_args, new_kw, reference = case(t, 5120, "post", seed=2)
    for name, tensor in (("residual", 0), ("hc_scale", 2), ("hc_base", 3)):
        args[tensor].copy_(new_args[tensor])
    args[1].copy_(new_args[1])
    fn.copy_(mega_mhc_shuffle_fn(new_args[1]))
    for key in (
        "pre_mix",
        "sublayer_out",
        "post_layer_mix",
        "comb_res_mix",
        "norm_weight",
    ):
        kw[key].copy_(new_kw[key])
    graph.replay()
    torch.cuda.synchronize()
    check(out, reference, True)


def check_tail_rows(t, mode):
    """Outputs as views at the start of larger zeroed buffers: rows past T stay 0."""
    from aiter.ops.flydsl import mega_mhc_gfx1250 as flydsl_gfx1250

    args, kw, reference = case(t, 5120, mode)
    bigs = []

    def out(shape, dtype):
        big = torch.zeros((shape[0] + 40, *shape[1:]), device="cuda", dtype=dtype)
        bigs.append((big, shape[0]))
        return big[: shape[0]]

    has_post = "sublayer_out" in kw
    r = args[0]
    residual_out = out(r.shape, torch.bfloat16) if has_post else r
    post = out((t, 4, 1), torch.float32)
    comb = out((t, 4, 4), torch.float32)
    pre = out((t, 4), torch.float32)
    norm = out((t, 5120), torch.bfloat16)
    q = out((t, 5120), torch.uint8).view(torch.float8_e4m3fn)
    scale = out((t, 160), torch.uint8)
    flydsl_gfx1250.launch(
        residual_out,
        post,
        comb,
        norm,
        q,
        scale,
        pre,
        r,
        mega_mhc_shuffle_fn(args[1]),
        args[2],
        args[3],
        kw["pre_mix"],
        kw.get("sublayer_out"),
        kw.get("post_layer_mix"),
        kw.get("comb_res_mix"),
        kw["norm_weight"],
        *ARGS[:4],
        1e-6,
        ARGS[4],
    )
    check((residual_out, post, comb, (norm, q, scale), pre), reference, True)
    for big, rows in bigs:
        assert (
            not big[rows:].view(torch.uint8).count_nonzero().item()
        ), f"T={t} {mode}: rows past T were written"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-t", "--tokens", type=int, nargs="+", default=TOKENS)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    parser.add_argument(
        "--out-dtype", choices=("bf16", "mxfp8"), nargs="+", default=("bf16", "mxfp8")
    )
    args = parser.parse_args()
    if get_gfx_runtime() != "gfx1250":
        print("FlyDSL gfx1250 Mega-MHC: not a gfx1250 device, skipped")
        return
    check_dispatch()
    check_sinkhorn_repeats()
    check_graph()
    for t in (1, 17, 300):
        for mode in ("post", "no_post"):
            check_tail_rows(t, mode)
    print("dispatch, Sinkhorn-repeat, graph and tail-row checks: PASS")
    rows = []
    for out_dtype in args.out_dtype:
        for mode in args.mode:
            for t in args.tokens:
                margs, kw, reference = case(t, 5120, mode)
                out = run_mega_mhc(margs, kw, out_dtype)
                check(out, reference, True)
                norm = out[3][0] if isinstance(out[3], tuple) else out[3]
                rows.append(
                    (
                        t,
                        mode,
                        out_dtype,
                        (out[0].float() - reference[0].float()).abs().max().item(),
                        (norm.float() - reference[3].float()).abs().max().item(),
                        max(
                            (out[i].float() - reference[i].float()).abs().max().item()
                            for i in (1, 2, 4)
                        ),
                    )
                )
    print(
        f"{'T':>6} {'mode':>16} {'out':>6} {'max|dR|':>9} {'max|dnorm|':>10} {'max|dgate|':>10}"
    )
    for t, mode, out_dtype, dr, dn, dg in rows:
        print(f"{t:>6} {mode:>16} {out_dtype:>6} {dr:9.3g} {dn:10.3g} {dg:10.3g}")
    print(f"\nPassed: {len(rows)} cases (vs torch reference)")


if __name__ == "__main__":
    main()
