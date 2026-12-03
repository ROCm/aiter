#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL H32 FP8 sparse MLA forward.

``flydsl_sparse_mla_h32_fwd`` has no tuning CSV and eight kernels: the pool-size
class (up to 4 GiB less one row, or larger) times the index dtype (int32, int64)
times the top-k class (up to 2048, or above). Query count, top-k, row stride and
pool size are launch arguments. This module replays the public entry on
FakeTensors inside :func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``),
one job per kernel, so the wrapper's own host code picks it.

Usage:
    python -m aiter.aot.flydsl.sparse_mla_h32
    python -m aiter.aot.flydsl.sparse_mla_h32 --check
"""

from __future__ import annotations

import argparse

from aiter.aot.flydsl import replay as _replay

LABEL = "SPARSE_MLA_H32"
# No tuned table: the jobs are the wrapper's eight kernels.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
_CU_NUM = 256
_ROW_BYTES = 576
# The longest index row of the `short` kernels, and of the others.
_SHORT_TOPK, _MAX_TOPK = 2048, 2304


def collect_jobs(_csv_paths: list[str], _args: argparse.Namespace | None) -> list:
    return [
        {
            # The name the kernel compiles under.
            "kernel_name": f"sparse_mla_h32_fp8_{path}_i{idx_bits}{suffix}",
            "gfx": AOT_ARCH_DEFAULT,
            "cu_num": _CU_NUM,
            "pool_gib": pool_gib,
            "idx_dtype": f"int{idx_bits}",
            "topk": topk,
        }
        for path, pool_gib in (("buf", 1), ("wide", 5))
        for idx_bits in (32, 64)
        for suffix, topk in (("_s", _SHORT_TOPK), ("", _MAX_TOPK))
    ]


def replay(job: dict) -> None:
    import torch

    from aiter.ops.flydsl.sparse_mla_h32 import (
        DIM,
        HEADS,
        flydsl_sparse_mla_h32_fwd,
        kernel_name,
    )

    def empty(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cuda")

    num_slots = (job["pool_gib"] << 30) // _ROW_BYTES
    kv = empty(num_slots, 1, _ROW_BYTES, dtype=torch.float8_e4m3fn)
    indices = empty(1, job["topk"], dtype=getattr(torch, job["idx_dtype"]))
    # The job list above names the kernels by hand: the wrapper must agree.
    if kernel_name(kv, indices) != job["kernel_name"]:
        raise RuntimeError(
            f"{job['kernel_name']}: the wrapper picks {kernel_name(kv, indices)}"
        )
    flydsl_sparse_mla_h32_fwd(
        empty(1, HEADS, DIM, dtype=torch.float8_e4m3fn), kv, indices, DIM**-0.5
    )


def describe(job: dict) -> str:
    return job["kernel_name"]


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.sparse_mla_h32",
        "AOT pre-compile the gfx950 FlyDSL H32 FP8 sparse MLA forward",
    )


if __name__ == "__main__":
    main()
