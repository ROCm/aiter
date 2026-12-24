# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused SwiGLU epilogue of the gfx1250 TDM GEMM against GEMM + separate SwiGLU.

Both arms compute the same thing for A[M, K] and a weight [N, K] whose rows from
``swiglu_col`` on are (gate, up) pairs: the plain projection [M, swiglu_col] and
``silu(gate) * up`` [M, (N - swiglu_col) / 2].

- ``unfused``: ``gemm_a16w16_tdm`` writes all N columns, then a separate kernel
  reduces the gate/up block. One row per separate kernel: ``sglang`` is SGLang's
  packed Triton SwiGLU (what FLUX.2 ran before the epilogue; BF16 only, skipped
  when ``sglang`` is not importable) and ``torch`` is ``silu(gate) * up``.
- ``fused``: ``gemm_a16w16_tdm(..., swiglu_col=C, out2=T)``.

The launch mirrors the consumer (sgl-project/sglang#51476): 256x256x128 tiles,
2x2 waves, ``group_m=8``, interleave; a remainder of up to 16 rows goes to a
second launch on 64-row tiles with 1x4 waves. ``out2`` is a column-offset view.

Each round times ``--calls`` back-to-back launches of one arm, synchronizing
after the loop, and the arms alternate. The table reports the median round.
``--devices 0,1`` runs one process per device at the same time and reports the
mean, for the two halves of one package under the shared power cap.

Run:
    python op_tests/op_benchmarks/flydsl/bench_gemm_a16w16_tdm_swiglu.py
    python op_tests/op_benchmarks/flydsl/bench_gemm_a16w16_tdm_swiglu.py --devices 0,1
    python op_tests/op_benchmarks/flydsl/bench_gemm_a16w16_tdm_swiglu.py \\
        -s 4112,6144,55296,18432 --rounds 8
"""

import argparse
import json
import statistics
import subprocess
import sys
import time

import pandas as pd
import torch

# (M, K, N, swiglu_col): FLUX.2 double-block feed-forward at two sequence
# lengths, then the single block's packed qkv + gate/up projection.
_DEFAULT_SHAPES = [
    (3584, 6144, 36864, 0),
    (512, 6144, 36864, 0),
    (4112, 6144, 55296, 18432),
]
_MAIN_CFG = {
    "block_m": 256,
    "block_n": 256,
    "block_k": 128,
    "m_waves": 2,
    "n_waves": 2,
    "group_m": 8,
}
_TAIL_CFG = {
    "block_m": 64,
    "block_n": 256,
    "block_k": 128,
    "m_waves": 1,
    "n_waves": 4,
    "group_m": 1,
}
_TAIL_MAX_ROWS = 16
_OUT_PREFIX = 64


def _torch_swiglu(x, out):
    half = x.shape[1] // 2
    out.copy_(torch.nn.functional.silu(x[:, :half]) * x[:, half:])


def _separate_swiglu(name, dtype):
    """fn(x[M, 2H] halves, out[M, H]) for the unfused arm, or None if unavailable."""
    if name == "torch":
        return _torch_swiglu
    if dtype is not torch.bfloat16:
        return None
    try:
        from sglang.kernels.ops.diffusion.activation.silu_mul_bitexact import (
            fused_packed_silu_mul_bitexact,
        )
    except ImportError:
        return None
    return lambda x, out: fused_packed_silu_mul_bitexact(
        x.unsqueeze(0), out.unsqueeze(0)
    )


def _row_splits(m):
    tail = m % _MAIN_CFG["block_m"]
    if not (m > _MAIN_CFG["block_m"] and 0 < tail <= _TAIL_MAX_ROWS):
        tail = 0
    return [(slice(0, m - tail), _MAIN_CFG)] + (
        [(slice(m - tail, m), _TAIL_CFG)] if tail else []
    )


def _time_us(fn, calls):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / calls * 1e6


def bench_shape(m, k, n, swiglu_col, dtype, swiglu_name, swiglu_fn, rounds, calls):
    from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm as gemm

    pairs = (n - swiglu_col) // 2
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=dtype) / k**0.5
    # Halves layout [plain | gates | ups] for the unfused arm, pairs for the fused.
    w = torch.randn(n, k, device="cuda", dtype=dtype) / k**0.5
    w_pairs = w.clone()
    w_pairs[swiglu_col:] = torch.stack(
        (w[swiglu_col : swiglu_col + pairs], w[swiglu_col + pairs :]), dim=1
    ).flatten(0, 1)
    splits = _row_splits(m)

    full = torch.empty(m, n, device="cuda", dtype=dtype)
    unfused_act = torch.empty(m, _OUT_PREFIX + pairs, device="cuda", dtype=dtype)
    plain = torch.empty(m, swiglu_col, device="cuda", dtype=dtype)
    fused_act = torch.empty(m, _OUT_PREFIX + pairs, device="cuda", dtype=dtype)

    def unfused():
        for rows, cfg in splits:
            gemm(a[rows], w.t(), full[rows], interleave=True, **cfg)
        swiglu_fn(full[:, swiglu_col:], unfused_act[:, _OUT_PREFIX:])

    def fused():
        for rows, cfg in splits:
            gemm(
                a[rows],
                w_pairs.t(),
                plain[rows] if swiglu_col else None,
                swiglu_col=swiglu_col,
                out2=fused_act[rows, _OUT_PREFIX:],
                interleave=True,
                **cfg,
            )

    unfused()
    fused()
    torch.cuda.synchronize()
    assert torch.equal(plain, full[:, :swiglu_col]), "plain columns differ"
    want = unfused_act[:, _OUT_PREFIX:].float()
    got = fused_act[:, _OUT_PREFIX:].float()
    delta = (want - got).abs()
    assert bool((delta <= 1e-6 + 2**-7 * want.abs()).all()), "activated block differs"

    times = {"unfused": [], "fused": []}
    for _ in range(2):
        _time_us(unfused, calls)
        _time_us(fused, calls)
    for _ in range(rounds):
        times["unfused"].append(_time_us(unfused, calls))
        times["fused"].append(_time_us(fused, calls))
    before = statistics.median(times["unfused"])
    after = statistics.median(times["fused"])
    return {
        "dtype": str(dtype).removeprefix("torch."),
        "M": m,
        "K": k,
        "N": n,
        "swiglu_col": swiglu_col,
        "launches": len(splits),
        "separate swiglu": swiglu_name,
        "unfused us": before,
        "fused us": after,
        "change %": (after / before - 1) * 100,
        "bit-identical %": float((want == got).float().mean()) * 100,
        "max abs delta": float(delta.max()),
    }


def _run_device(args):
    from aiter.jit.utils.chip_info import get_gfx_runtime

    torch.cuda.set_device(args.device)
    if get_gfx_runtime() != "gfx1250":
        raise SystemExit(f"TDM GEMM requires gfx1250, got {get_gfx_runtime()}")
    rows = []
    for dtype in args.dtype:
        for name in args.swiglu:
            fn = _separate_swiglu(name, dtype)
            if fn is None:
                print(f"skipping separate swiglu {name!r} for {dtype}", file=sys.stderr)
                continue
            rows += [
                bench_shape(*shape, dtype, name, fn, args.rounds, args.calls)
                for shape in args.shapes
            ]
    return rows


def _run_devices(args):
    """One child per device, all running at once; rows averaged across devices."""
    base = [a for a in sys.argv[1:] if not a.startswith("--devices")]
    if "--devices" in sys.argv[1:]:
        base.pop(sys.argv[1:].index("--devices"))
    children = [
        subprocess.Popen(
            [sys.executable, __file__, *base, "--device", str(dev), "--json"],
            stdout=subprocess.PIPE,
            text=True,
        )
        for dev in args.devices
    ]
    per_device = []
    for dev, child in zip(args.devices, children):
        out, _ = child.communicate()
        if child.returncode:
            raise SystemExit(f"device {dev} failed")
        per_device.append(json.loads(out.strip().splitlines()[-1]))
    rows = []
    for group in zip(*per_device):
        row = dict(group[0])
        for key in ("unfused us", "fused us"):
            row[key] = statistics.mean(r[key] for r in group)
        row["change %"] = (row["fused us"] / row["unfused us"] - 1) * 100
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=lambda s: tuple(int(v) for v in s.split(",")),
        nargs="*",
        default=_DEFAULT_SHAPES,
        help="M,K,N,swiglu_col",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=lambda s: {"bf16": torch.bfloat16, "fp16": torch.float16}[s],
        nargs="*",
        default=[torch.bfloat16],
        metavar="{bf16,fp16}",
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--calls", type=int, default=50)
    parser.add_argument(
        "--swiglu",
        nargs="*",
        choices=["sglang", "torch"],
        default=["sglang", "torch"],
        help="separate SwiGLU kernel(s) of the unfused arm",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--devices",
        type=lambda s: [int(v) for v in s.split(",")],
        help="e.g. 0,1: one concurrent process per device, mean reported",
    )
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    rows = _run_devices(args) if args.devices else _run_device(args)
    if args.json:
        print(json.dumps(rows))
        return
    where = (
        f"devices {args.devices}, concurrent"
        if args.devices
        else f"device {args.device}"
    )
    print(f"gfx1250 TDM GEMM SwiGLU epilogue, {where}, median of {args.rounds} rounds")
    print(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4g"))


if __name__ == "__main__":
    main()
