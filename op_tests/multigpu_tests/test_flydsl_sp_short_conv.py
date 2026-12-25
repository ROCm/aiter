# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Multi-GPU CI runner for the canonical FlyDSL fused SP short-convolution suite."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime

SUPPORTED_GFX = ("gfx950",)


def main() -> None:
    try:
        import flydsl  # noqa: F401
    except ImportError:
        aiter.logger.warning(
            "FlyDSL is not available; skipping multi-GPU sp_short_conv test"
        )
        return

    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "sp_short_conv unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    n_gpus = torch.cuda.device_count()
    if n_gpus < 2:
        aiter.logger.warning("Need >= 2 GPUs for SP short_conv test, got %d", n_gpus)
        return

    world = 4 if n_gpus >= 4 else 2
    canonical = Path(__file__).resolve().parents[1] / "test_flydsl_sp_short_conv.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            str(canonical),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
