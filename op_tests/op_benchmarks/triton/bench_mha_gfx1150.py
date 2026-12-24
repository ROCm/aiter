# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sweep FlashAttention on gfx1150 (Radeon 890M, 16 CUs, RDNA 3.5, Wave32).

This driver calls the existing ``bench_mha.py`` engine. It does not add a
second timer. Use it on real gfx1150 hardware to measure the Dao-AI backward
starting tiles and the default Triton MHA path, then retune.

Target box used for the comments: Minisforum AI X1 Pro, Ryzen AI 9 HX 370,
Radeon 890M gfx1150, 16 CUs, 48 GB UMA.

Run from the repo root on the gfx1150 machine::

    FLASH_ATTENTION_TRITON_AMD_AUTOTUNE=0 \\
    python op_tests/op_benchmarks/triton/bench_mha_gfx1150.py -o ./gfx1150_mha_sweep

Optional flags::

    --impl dao_ai          # Dao-AI FlashAttention only (default: both impls)
    --impl default         # default Triton MHA JSON path only
    --fn bwd               # backward only (fwd, bwd, or both)
    --dtype bf16,fp16
    --quick                # PR #4242 anchor shapes only

Each shape runs dense attention (window -1,-1). Compare TFLOPS across runs.
Do not treat a number from another GPU as a gfx1150 result.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# PR #4242 anchors, plus a few 16-CU shapes for local fine-tune.
# (batch, hq, seqlen, head_dim, causal, dtype)
_FULL_SHAPES = (
    (1, 16, 4096, 64, False, "fp16"),
    (1, 16, 4096, 64, True, "bf16"),
    (1, 32, 8192, 128, False, "bf16"),
    (1, 16, 16384, 64, False, "fp16"),
    (1, 16, 2048, 128, False, "bf16"),
    (1, 16, 2048, 128, True, "bf16"),
    (1, 32, 4096, 128, False, "fp16"),
    (1, 32, 4096, 128, True, "fp16"),
    (2, 16, 1024, 64, False, "bf16"),
    (1, 8, 512, 64, True, "fp16"),
)
_QUICK_SHAPES = _FULL_SHAPES[:4]


def _device_summary() -> str:
    try:
        import torch
    except ImportError:
        return "torch is not installed"
    if not torch.cuda.is_available():
        return "no CUDA/HIP device"
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "unknown")
    cus = getattr(props, "multi_processor_count", "?")
    mem_gb = getattr(props, "total_memory", 0) / (1024**3)
    return f"{props.name} arch={arch} CUs={cus} mem={mem_gb:.1f} GiB"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="gfx1150 FlashAttention sweep via bench_mha.py",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-o",
        type=str,
        default="./gfx1150_mha_sweep",
        help="Directory for bench_mha CSV output",
    )
    parser.add_argument(
        "--impl",
        choices=("both", "default", "dao_ai"),
        default="both",
        help="MHA implementation to sweep",
    )
    parser.add_argument(
        "--fn",
        choices=("both", "fwd", "bwd"),
        default="both",
        help="Forward, backward, or both",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Override dtype list (comma-separated). Default uses each shape dtype.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the four PR #4242 anchor shapes",
    )
    parser.add_argument(
        "--metric",
        default="throughput",
        choices=("throughput", "time", "bandwidth"),
        help="bench_mha metric",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir = Path(args.o)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {_device_summary()}", flush=True)
    print(
        "gfx1150 Dao-AI bwd tiles are a starting point from unmerged "
        "ROCm/aiter#4242 (measured on gfx1151). Retune on this GPU.",
        flush=True,
    )

    # Import after argparse so --help works without a GPU stack.
    from op_tests.op_benchmarks.triton.bench_mha import main as bench_mha_main

    impls = ("default", "dao_ai") if args.impl == "both" else (args.impl,)
    fns = ("fwd", "bwd") if args.fn == "both" else (args.fn,)
    shapes = _QUICK_SHAPES if args.quick else _FULL_SHAPES

    # Fixed tiles unless the caller already enabled Dao-AI autotune.
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_AUTOTUNE", "0")

    failures = 0
    for impl in impls:
        for fn in fns:
            for batch, hq, seqlen, head_dim, causal, dtype in shapes:
                dtype_flag = args.dtype or dtype
                shape_dir = (
                    out_dir
                    / impl
                    / fn
                    / f"B{batch}_H{hq}_S{seqlen}_D{head_dim}_{dtype_flag}_causal{int(causal)}"
                )
                shape_dir.mkdir(parents=True, exist_ok=True)
                bench_args = [
                    "-fn",
                    fn,
                    "-b",
                    str(batch),
                    "-hq",
                    str(hq),
                    "-hk",
                    str(hq),
                    "-sq",
                    str(seqlen),
                    "-sk",
                    str(seqlen),
                    "-d",
                    str(head_dim),
                    "-causal",
                    "true" if causal else "false",
                    "--dtype",
                    dtype_flag,
                    "-impl",
                    impl,
                    "--metric",
                    args.metric,
                    "--window-size-left",
                    "-1",
                    "--window-size-right",
                    "-1",
                    "-o",
                    str(shape_dir),
                ]
                print("run:", " ".join(bench_args), flush=True)
                try:
                    bench_mha_main(bench_args)
                except Exception as exc:  # noqa: BLE001 -- keep the sweep going
                    failures += 1
                    print(f"FAILED {impl} {fn} {shape_dir.name}: {exc}", flush=True)

    print(f"sweep done, failures={failures}, csv root={out_dir}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
